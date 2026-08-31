# SPDX-License-Identifier: Apache-2.0
# 独立验证: 两个进程间用原始 libhccl 建立 2-rank communicator 并做 P2P Send/Recv
# 用法:
#   python3 hccl_p2p_test.py --rank 0   (NPU 0)
#   python3 hccl_p2p_test.py --rank 1   (NPU 1)
import argparse
import ctypes
import os
import socket
import struct
import time

import torch
import torch_npu

hcclResult_t = ctypes.c_int
hcclComm_t = ctypes.c_void_p


class HcclRootInfo(ctypes.Structure):
    _fields_ = [("internal", ctypes.c_byte * 4108)]


aclrtStream_t = ctypes.c_void_p

DT_FLOAT16 = 3
DT_BF16 = 11
DT_INT8 = 0


def load_hccl():
    lib = ctypes.CDLL("libhccl.so")
    lib.HcclGetErrorString.restype = ctypes.c_char_p
    lib.HcclGetErrorString.argtypes = [hcclResult_t]
    lib.HcclGetRootInfo.restype = hcclResult_t
    lib.HcclGetRootInfo.argtypes = [ctypes.POINTER(HcclRootInfo)]
    lib.HcclCommInitRootInfo.restype = hcclResult_t
    lib.HcclCommInitRootInfo.argtypes = [
        ctypes.c_int, ctypes.POINTER(HcclRootInfo), ctypes.c_int,
        ctypes.POINTER(hcclComm_t)]
    lib.HcclSend.restype = hcclResult_t
    lib.HcclSend.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        hcclComm_t, aclrtStream_t]
    lib.HcclRecv.restype = hcclResult_t
    lib.HcclRecv.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int,
        hcclComm_t, aclrtStream_t]
    lib.HcclCommDestroy.restype = hcclResult_t
    lib.HcclCommDestroy.argtypes = [hcclComm_t]
    return lib


def check(lib, ret, ctx=""):
    if ret != 0:
        raise RuntimeError(f"HCCL failed ({ret}) {ctx}: "
                           f"{lib.HcclGetErrorString(ret).decode()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    rank = args.rank

    # 每个进程仅可见单卡（ASCEND_RT_VISIBLE_DEVICES=x），逻辑设备均为 0
    torch.npu.set_device(args.device)
    lib = load_hccl()

    # 1) 建立 root info 交换 (rank0 生成, 经 TCP 广播给 rank1)
    root_info = HcclRootInfo()
    if rank == 0:
        check(lib, lib.HcclGetRootInfo(ctypes.byref(root_info)), "GetRootInfo")
        with socket.create_server((args.host, args.port), family=socket.AF_INET) as srv:
            srv.settimeout(120)
            conn, _ = srv.accept()
            data = bytes(root_info)
            conn.sendall(struct.pack("I", len(data)) + data)
            conn.close()
    else:
        s = socket.create_connection((args.host, args.port), timeout=120)
        sz = struct.unpack("I", s.recv(4))[0]
        buf = b""
        while len(buf) < sz:
            chunk = s.recv(sz - len(buf))
            if not chunk:
                raise RuntimeError("root info recv truncated")
            buf += chunk
        ctypes.memmove(ctypes.byref(root_info), buf, len(buf))
        s.close()

    # 2) 建立 2-rank communicator
    comm = hcclComm_t()
    check(lib, lib.HcclCommInitRootInfo(2, ctypes.byref(root_info), rank,
                                        ctypes.byref(comm)), "CommInitRootInfo")
    print(f"[rank{rank}] HCCL communicator init OK", flush=True)

    # 3) P2P Send/Recv 一个大张量
    n = 1 << 22  # 4M elements
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)
    if rank == 0:
        t = torch.full((n,), 42, dtype=torch.float16, device="npu")
        torch.npu.synchronize()
        check(lib, lib.HcclSend(t.data_ptr(), n, DT_FLOAT16, 1, comm, stream),
              "HcclSend")
        torch.npu.synchronize()
        print(f"[rank0] sent {n} fp16", flush=True)
    else:
        t = torch.zeros(n, dtype=torch.float16, device="npu")
        torch.npu.synchronize()
        check(lib, lib.HcclRecv(t.data_ptr(), n, DT_FLOAT16, 0, comm, stream),
              "HcclRecv")
        torch.npu.synchronize()
        val = t[:8].tolist()
        ok = all(v == 42 for v in val)
        print(f"[rank1] recv {n} fp16, head={val}, OK={ok}", flush=True)
        assert ok, "P2P data mismatch!"

    check(lib, lib.HcclCommDestroy(comm), "CommDestroy")
    print(f"[rank{rank}] P2P test passed", flush=True)


if __name__ == "__main__":
    main()
