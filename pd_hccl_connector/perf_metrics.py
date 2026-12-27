import json
import os
import threading

_LOCK = threading.Lock()
_FDS: dict[str, int] = {}


def perf_enabled() -> bool:
    return bool(os.environ.get("PD_PERF_LOG", ""))


def _get_fd(path: str) -> int:
    fd = _FDS.get(path)
    if fd is None:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        _FDS[path] = fd
    return fd


def record_perf(op: str, nbytes: int, duration_s: float, **fields) -> None:
    path = os.environ.get("PD_PERF_LOG", "")
    if not path:
        return
    record = {
        "op": op,
        "bytes": int(nbytes),
        "duration_s": float(duration_s),
    }
    record.update(fields)
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    data = (line + "\n").encode("utf-8")
    with _LOCK:
        try:
            fd = _get_fd(path)
            os.write(fd, data)
        except Exception:
            pass
