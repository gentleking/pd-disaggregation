# SPDX-License-Identifier: Apache-2.0
# 自定义 HCCL P2P KV 传输引擎（Ascend PD 分离用）
#
# 背景: 本容器 Ascend 驱动缺少 RDMA(device RoCE / llm_datadist) 组件，
# 官方 LMCache-Ascend hccl channel 与 mooncake-NPU 均不可用。
# 但标准 HCCL(HcclGetRootInfo + HcclCommInitRootInfo) 走 HCCS 双卡互通已实测可用。
# 本引擎用该标准 HCCL 建立 prefill(rank0)/decode(rank1) 通信，传输 KV cache。
#
# 控制面: ZMQ ROUTER/DEALER。每侧 bind 自己的 kv_ip:kv_port, 并 DEALER connect 对端。
# 数据面: HcclSend/HcclRecv (HCCS)。
import ctypes
from multiprocessing import shared_memory
import queue
import threading
import time

import msgpack
import torch
import torch_npu
import zmq

from vllm.logger import init_logger
from vllm.utils.network_utils import get_ip

logger = init_logger(__name__)
logger.setLevel("INFO")  # 非 vllm 模块默认被 root(WARNING) 过滤

ROOT_INFO_BYTES = 4108
DT_FP16 = 3
DT_FP32 = 4
DT_BF16 = 11
DT_INT8 = 0
DT_UINT8 = 7
DT_INT32 = 2


def hccl_dtype_from_torch(dtype: torch.dtype) -> int:
    if dtype == torch.int8:
        return DT_INT8
    if dtype == torch.uint8:
        return DT_UINT8
    if dtype == torch.int32:
        return DT_INT32
    if dtype == torch.float16:
        return DT_FP16
    if dtype == torch.float32:
        return DT_FP32
    if dtype == torch.bfloat16:
        return DT_BF16
    raise ValueError(f"Unsupported dtype for HCCL P2P: {dtype}")


class HcclComm:
    """libhccl 极简封装 (仅本 connector 需要的函数)"""

    def __init__(self):
        self.lib = ctypes.CDLL("libhccl.so")
        lib = self.lib
        lib.HcclGetErrorString.restype = ctypes.c_char_p
        lib.HcclGetErrorString.argtypes = [ctypes.c_int]
        lib.HcclGetRootInfo.restype = ctypes.c_int
        lib.HcclGetRootInfo.argtypes = [ctypes.c_void_p]
        lib.HcclCommInitRootInfo.restype = ctypes.c_int
        lib.HcclCommInitRootInfo.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.HcclSend.restype = ctypes.c_int
        lib.HcclSend.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p]
        lib.HcclRecv.restype = ctypes.c_int
        lib.HcclRecv.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p]
        lib.HcclCommDestroy.restype = ctypes.c_int
        lib.HcclCommDestroy.argtypes = [ctypes.c_void_p]

    def check(self, ret, ctx=""):
        if ret != 0:
            raise RuntimeError(
                f"HCCL error ({ret}) {ctx}: "
                f"{self.lib.HcclGetErrorString(ret).decode()}")

    def get_root_info(self) -> bytes:
        buf = ctypes.create_string_buffer(ROOT_INFO_BYTES)
        self.check(self.lib.HcclGetRootInfo(buf), "HcclGetRootInfo")
        return buf.raw

    def comm_init_root_info(self, nranks: int, root_info: bytes,
                            rank: int) -> int:
        comm = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(root_info, ROOT_INFO_BYTES)
        self.check(
            self.lib.HcclCommInitRootInfo(nranks, buf, rank,
                                          ctypes.byref(comm)),
            "HcclCommInitRootInfo")
        return comm.value

    def send(self, ptr, numel, dtype, dst, comm, stream):
        self.check(
            self.lib.HcclSend(ptr, numel, dtype, dst, comm, stream),
            f"HcclSend({numel},{dtype})")

    def recv(self, ptr, numel, dtype, src, comm, stream):
        self.check(
            self.lib.HcclRecv(ptr, numel, dtype, src, comm, stream),
            f"HcclRecv({numel},{dtype})")

    def destroy(self, comm):
        if comm:
            self.lib.HcclCommDestroy(comm)


class HcclPDEngine:
    """producer(rank0)/consumer(rank1) 之间传输 KV

    控制面 ZMQ ROUTER/DEALER (双向自由收发):
      - producer: ROUTER bind kv_ip:kv_port + DEALER connect peer
      - consumer: ROUTER bind kv_ip:kv_port + DEALER connect peer
      消息:
        {"type":"ROOT", "root": <bytes>}          -> root info (producer->consumer)
        {"type":"META", "request_id","layer",
         "shape","dtype","numel","hccl_dtype"}     -> 元数据 (producer->consumer)
      应答: {"type":"ACK"}
    数据面: producer HcclSend / consumer HcclRecv (HCCS)
    """

    def __init__(self, local_rank: int, config, hostname: str = "",
                 port_offset: int = 0):
        self.config = config
        self.local_rank = local_rank
        self.rank = port_offset
        self.is_producer = config.is_kv_producer
        self.transport = config.get_from_extra_config("transport", "hccl")
        self.hccl = HcclComm() if self.transport == "hccl" else None
        self._shm = None
        self._shm_t = None
        self._shm_bytes = int(config.get_from_extra_config(
            "shm_size", str(128 * 1024 * 1024)))
        self._buf_free = threading.Event()
        self._buf_free.set()

        if not hostname:
            hostname = get_ip()
        self._hostname = hostname  # 用于 bind
        self._port = int(config.kv_port) + port_offset
        self.peer_host = config.get_from_extra_config("peer_host", get_ip())
        self.peer_port = int(config.get_from_extra_config(
            "peer_port", "14579")) + port_offset

        self.zmq_ctx = zmq.Context()
        self.router_socket = self.zmq_ctx.socket(zmq.ROUTER)
        self.router_socket.setsockopt(zmq.RCVTIMEO, 1000)
        self.router_socket.bind(f"tcp://{self._hostname}:{self._port}")

        self.dealer_socket = self.zmq_ctx.socket(zmq.DEALER)
        self.dealer_socket.setsockopt_string(
            zmq.IDENTITY,
            f"{(self.is_producer and 'P' or 'D')}-{self._port}")
        self.dealer_socket.connect(f"tcp://{self.peer_host}:{self.peer_port}")

        self._peer_identity: bytes = b""
        self._root_info: bytes = b""
        self._root_event = threading.Event()
        self.comm = None

        # 数据面
        self._recv_store: dict[str, torch.Tensor] = {}
        self._recv_store_cv = threading.Condition()
        self._finished_recv: set[str] = set()
        self._finished_send: set[str] = set()
        self._send_lock = threading.Lock()

        self._listener_thread = threading.Thread(
            target=self._listen_loop, daemon=True)
        self._listener_thread.start()

        self._setup_communicator()
        logger.info("HcclPDEngine init OK: role=%s zmq=%s:%d peer=%s:%d",
                    "producer" if self.is_producer else "consumer",
                    self._hostname, self._port, self.peer_host,
                    self.peer_port)

    # ---------------- ZMQ listener ----------------
    def _listen_loop(self):
        while True:
            try:
                msg = self.router_socket.recv_multipart()
            except zmq.Again:
                continue
            except Exception:
                return
            if len(msg) < 2:
                continue
            identity = msg[0]
            self._peer_identity = identity
            payload = msg[-1]
            try:
                data = msgpack.loads(payload)
            except Exception:
                continue
            mtype = data.get("type")
            if mtype == "ROOT":
                self._root_info = data["root"]
                self._root_event.set()
            elif mtype == "META":
                self._handle_meta(data)
            elif mtype == "ACK":
                # 由等待方用单独机制处理, 这里忽略即可
                pass
            elif mtype == "PING":
                self.router_socket.send_multipart(
                    [identity, msgpack.dumps({"type": "PONG"})])

    def _send_to_peer(self, data: dict):
        self.dealer_socket.send(msgpack.dumps(data))

    def _send_ack(self):
        if self._peer_identity:
            self.router_socket.send_multipart(
                [self._peer_identity, msgpack.dumps({"type": "ACK"})])

    # ---------------- communicator ----------------
    def _setup_communicator(self):
        if self.transport == "host_shm":
            if self.is_producer:
                name = f"pd_kv_shm_{self._port}"
                try:
                    self._shm = shared_memory.SharedMemory(
                        name=name, create=True, size=self._shm_bytes)
                except FileExistsError:
                    stale = shared_memory.SharedMemory(name=name,
                                                       create=False)
                    stale.close()
                    stale.unlink()
                    self._shm = shared_memory.SharedMemory(
                        name=name, create=True, size=self._shm_bytes)
                self._shm_t = torch.frombuffer(self._shm.buf,
                                               dtype=torch.uint8)
                self._send_to_peer({"type": "ROOT",
                                    "root": self._shm.name.encode()})
                logger.info("host_shm producer buffer ready: %s (%d MB)",
                            self._shm.name, self._shm_bytes // 1048576)
            else:
                if not self._root_event.wait(timeout=600):
                    raise TimeoutError("Timeout waiting for shm name")
                self._shm = shared_memory.SharedMemory(
                    name=self._root_info.decode(), create=False)
                self._shm_t = torch.frombuffer(self._shm.buf,
                                               dtype=torch.uint8)
                logger.info("host_shm consumer attached: %s", self._shm.name)
            return
        if self.is_producer:
            self._root_info = self.hccl.get_root_info()
            self._send_to_peer({"type": "ROOT", "root": self._root_info})
            self.comm = self.hccl.comm_init_root_info(2, self._root_info, 0)
        else:
            if not self._root_event.wait(timeout=600):
                raise TimeoutError("Timeout waiting for root info from producer")
            self.comm = self.hccl.comm_init_root_info(2, self._root_info, 1)
        logger.info("HCCL communicator established: rank=%d comm=%s",
                    self.rank, hex(self.comm) if self.comm else None)

    # ---------------- producer ----------------
    def send_tensor(self, request_id: str, layer_name: str,
                    tensor: torch.Tensor) -> bool:
        if not self.is_producer:
            return True
        tensor = tensor.contiguous()
        numel = tensor.numel()
        nbytes = numel * tensor.element_size()
        dtype = hccl_dtype_from_torch(tensor.dtype)
        meta = {
            "type": "META",
            "request_id": request_id,
            "layer": layer_name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "numel": numel,
            "hccl_dtype": dtype,
            "nbytes": nbytes,
        }
        if self.transport == "host_shm":
            with self._send_lock:
                if not self._buf_free.wait(timeout=120):
                    raise TimeoutError(f"Timeout buffer for {request_id}")
                self._buf_free.clear()
                view = self._shm_t[:nbytes].view(tensor.dtype).reshape(
                    tensor.shape)
                view.copy_(tensor)
                self._send_to_peer(meta)
                self.dealer_socket.setsockopt(zmq.RCVTIMEO, 120000)
                try:
                    ack = msgpack.loads(self.dealer_socket.recv())
                except zmq.Again:
                    raise TimeoutError(f"Timeout ack for {request_id}")
                if ack.get("type") != "ACK":
                    raise RuntimeError(f"Unexpected ack: {ack}")
                self._buf_free.set()
                self._finished_send.add(request_id)
                print(f"[PD-SHM] producer SENT nbytes={nbytes} "
                      f"req={request_id[:12]} layer={layer_name}", flush=True)
            return True
        with self._send_lock:
            self._send_to_peer(meta)
            # 等待 consumer 确认即将 post HcclRecv, 避免 rendezvous 死锁
            self.dealer_socket.setsockopt(zmq.RCVTIMEO, 120000)
            try:
                ack = msgpack.loads(self.dealer_socket.recv())
            except zmq.Again:
                raise TimeoutError(f"Timeout ack for {request_id}")
            if ack.get("type") != "ACK":
                raise RuntimeError(f"Unexpected ack: {ack}")
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            self.hccl.send(tensor.data_ptr(), numel, dtype, 1, self.comm,
                           stream)
            torch.npu.synchronize()
            self._finished_send.add(request_id)
            print(f"[PD-HCCL] producer SENT numel={numel} dtype={dtype} "
                  f"req={request_id[:12]} layer={layer_name}", flush=True)
        return True

    def wait_for_sent(self):
        pass

    def get_finished(self, finished_req_ids: set[str],
                     no_compile_layers) -> tuple[set, set]:
        self._finished_send.clear()
        self._finished_recv.clear()
        return set(), set()

    # ---------------- consumer ----------------
    def _handle_meta(self, meta: dict):
        try:
            if self.transport == "host_shm":
                dtype_name = meta["dtype"].split(".")[-1]
                dtype = getattr(torch, dtype_name)
                tensor = torch.empty(meta["shape"], dtype=dtype, device="npu")
                nbytes = meta["nbytes"]
                src = self._shm_t[:nbytes].view(dtype).reshape(meta["shape"])
                tensor.copy_(src)
                torch.npu.synchronize()
                key = meta["request_id"] + "#" + meta["layer"]
                with self._recv_store_cv:
                    self._recv_store[key] = tensor
                    self._recv_store_cv.notify_all()
                self._finished_recv.add(meta["request_id"])
                self._send_ack()
                print(f"[PD-SHM] consumer RECV nbytes={nbytes} "
                      f"req={meta['request_id'][:12]} layer={meta['layer']}",
                      flush=True)
                return
            # 回复 ACK 表示 "将立即 post HcclRecv"
            self._send_ack()
            dtype_name = meta["dtype"].split(".")[-1]
            dtype = getattr(torch, dtype_name)
            tensor = torch.empty(meta["shape"], dtype=dtype, device="npu")
            stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
            self.hccl.recv(tensor.data_ptr(), meta["numel"],
                           meta["hccl_dtype"], 0, self.comm, stream)
            torch.npu.synchronize()
            key = meta["request_id"] + "#" + meta["layer"]
            with self._recv_store_cv:
                self._recv_store[key] = tensor
                self._recv_store_cv.notify_all()
            self._finished_recv.add(meta["request_id"])
            print(f"[PD-HCCL] consumer RECV numel={meta['numel']} "
                  f"req={meta['request_id'][:12]} layer={meta['layer']}",
                  flush=True)
            logger.debug("HcclPDEngine recv %s shape=%s", key, meta["shape"])
        except Exception:
            logger.exception("HcclPDEngine _handle_meta failed for %s",
                             meta.get("request_id"))

    def recv_tensor(self, request_id: str, layer_name: str) -> torch.Tensor:
        key = request_id + "#" + layer_name
        deadline = time.time() + 300
        with self._recv_store_cv:
            while key not in self._recv_store:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timeout waiting for KV {key} from prefill")
                self._recv_store_cv.wait(min(remaining, 10.0))
            tensor = self._recv_store.pop(key)
        return tensor

    def close(self):
        try:
            if self.hccl is not None:
                self.hccl.destroy(self.comm)
        except Exception:
            pass
        try:
            if self._shm is not None:
                self._shm.close()
                if self.is_producer:
                    self._shm.unlink()
        except Exception:
            pass
        try:
            self.zmq_ctx.term()
        except Exception:
            pass
