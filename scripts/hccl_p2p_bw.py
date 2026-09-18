# SPDX-License-Identifier: Apache-2.0
# 双卡 HCCL P2P 带宽测试 (本机 PHB/HCCS 拓扑验证用)
# 用法:
#   python3 hccl_p2p_bw.py --rank 0 --port 9003
#   python3 hccl_p2p_bw.py --rank 1 --port 9003
import argparse
import ctypes
import socket
import struct
import time

import torch
import torch_npu

DT_BF16 = 11


def load_hccl():
    lib = ctypes.CDLL("libhccl.so")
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
    return lib


def check(lib, ret, ctx=""):
    if ret != 0:
        raise RuntimeError(f"HCCL failed ({ret}) {ctx}: "
                           f"{lib.HcclGetErrorString(ret).decode()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--port", type=int, default=9003)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size-mb", type=int, default=128)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    rank = args.rank

    torch.npu.set_device(args.device)
    lib = load_hccl()

    root = ctypes.create_string_buffer(4108)
    if rank == 0:
        check(lib, lib.HcclGetRootInfo(root), "GetRootInfo")
        with socket.create_server((args.host, args.port),
                                  family=socket.AF_INET) as srv:
            srv.settimeout(120)
            conn, _ = srv.accept()
            data = bytes(root)
            conn.sendall(struct.pack("I", len(data)) + data)
            conn.close()
    else:
        s = socket.create_connection((args.host, args.port), timeout=120)
        sz = struct.unpack("I", s.recv(4))[0]
        buf = b""
        while len(buf) < sz:
            buf += s.recv(sz - len(buf))
        ctypes.memmove(root, buf, len(buf))
        s.close()

    comm = ctypes.c_void_p()
    check(lib, lib.HcclCommInitRootInfo(2, root, rank, ctypes.byref(comm)),
          "CommInitRootInfo")
    stream = ctypes.c_void_p(torch.npu.current_stream().npu_stream)

    numel = args.size_mb * 1024 * 1024 // 2
    t = torch.ones(numel, dtype=torch.bfloat16, device="npu")
    torch.npu.synchronize()
    nbytes = numel * 2

    def send_phase():
        for _ in range(args.iters):
            check(lib, lib.HcclSend(t.data_ptr(), numel, DT_BF16, 1 - rank,
                                    comm, stream), "Send")
        torch.npu.synchronize()

    def recv_phase():
        for _ in range(args.iters):
            check(lib, lib.HcclRecv(t.data_ptr(), numel, DT_BF16, 1 - rank,
                                    comm, stream), "Recv")
        torch.npu.synchronize()

    if rank == 0:
        send_phase()
        recv_phase()
        t0 = time.perf_counter()
        send_phase()
        dt = time.perf_counter() - t0
        print(f"[rank0] rank0->rank1 {args.iters}x{args.size_mb}MB: "
              f"{dt:.3f}s {nbytes * args.iters / dt / 1e9:.2f} GB/s", flush=True)
        t0 = time.perf_counter()
        recv_phase()
        dt = time.perf_counter() - t0
        print(f"[rank0] rank1->rank0 {args.iters}x{args.size_mb}MB: "
              f"{dt:.3f}s {nbytes * args.iters / dt / 1e9:.2f} GB/s", flush=True)
    else:
        recv_phase()
        send_phase()
        t0 = time.perf_counter()
        recv_phase()
        dt = time.perf_counter() - t0
        print(f"[rank1] rank0->rank1 {args.iters}x{args.size_mb}MB: "
              f"{dt:.3f}s {nbytes * args.iters / dt / 1e9:.2f} GB/s", flush=True)
        t0 = time.perf_counter()
        send_phase()
        dt = time.perf_counter() - t0
        print(f"[rank1] rank1->rank0 {args.iters}x{args.size_mb}MB: "
              f"{dt:.3f}s {nbytes * args.iters / dt / 1e9:.2f} GB/s", flush=True)

    check(lib, lib.HcclCommDestroy(comm), "CommDestroy")
    print(f"[rank{rank}] BW test done", flush=True)


if __name__ == "__main__":
    main()
