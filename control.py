"""Local, read-only telemetry plus cooperative pause and resume for train.py."""

import atexit
import ctypes
import functools
import json
import math
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from run import run as RUN

ROOT = Path(__file__).resolve().parent
PAUSE = RUN / "pause.request"
PORT = 8765
ACTIVE = {"starting", "running", "evaluating", "pausing"}
HISTORY_KEYS = ("step", "win_rate", "eval_wr", "loss", "belief_nll", "sps", "gpu_mb")
guard = threading.Lock()
child = None


class Utilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


@functools.cache
def nvml():
    """Load the installed Windows driver once. No CUDA or trainer dependency."""
    if os.name != "nt":
        return None
    paths = (
        Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/nvml.dll",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation/NVSMI/nvml.dll",
    )
    for path in paths:
        try:
            lib = ctypes.CDLL(str(path))
            lib.nvmlInit_v2.argtypes = ()
            lib.nvmlShutdown.argtypes = ()
            lib.nvmlDeviceGetHandleByIndex_v2.argtypes = (ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
            lib.nvmlDeviceGetName.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint)
            lib.nvmlDeviceGetUtilizationRates.argtypes = (ctypes.c_void_p, ctypes.POINTER(Utilization))
            if lib.nvmlInit_v2() == 0:
                atexit.register(lib.nvmlShutdown)
                return lib
        except (OSError, AttributeError):
            continue
    return None


@functools.cache
def gpu_model():
    lib = nvml()
    handle = ctypes.c_void_p()
    name = ctypes.create_string_buffer(128)
    if (lib is not None
            and lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0
            and lib.nvmlDeviceGetName(handle, name, ctypes.sizeof(name)) == 0):
        return name.value.decode("utf8", errors="replace")
    return None


def gpu_utilization():
    """Latest NVML sample for GPU 0 across all applications, as a percentage."""
    try:
        lib = nvml()
        handle = ctypes.c_void_p()
        rates = Utilization()
        if (lib is not None
                and lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0
                and lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(rates)) == 0
                and rates.gpu <= 100):
            return rates.gpu
    except OSError:
        pass
    return None


def finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def collapse(rows):
    from statistics import mean
    if len(rows) < 100 or rows[0]["step"] + 99 != rows[-1]["step"]:
        return False
    for chunk in (rows[:50], rows[50:]):
        if mean(r["entropy"] for r in chunk) >= .08:
            return False
        duel = [r["win_rate"] for r in chunk if finite(r.get("win_rate"))]
        if mean(r["draw_rate"] for r in chunk) < .90 and (len(duel) < 20 or mean(duel) > .12):
            return False
    return True


def read_object(raw, *, status=False):
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    # The trainer may emit NaN/Infinity before a metric has its first sample.
    out = {
        k: v for k, v in data.items()
        if isinstance(v, (str, int)) or (isinstance(v, float) and math.isfinite(v))
    }
    if status and isinstance(data.get("monitor"), list):
        out["monitor"] = []
        for item in data["monitor"]:
            if not isinstance(item, dict):
                continue
            step, score, train = (item.get(k) for k in ("step", "score", "train_score"))
            if type(step) is int and step >= 0 and finite(score) and 0 <= score <= 1:
                out["monitor"].append(dict(step=step, score=score,
                    train_score=train if finite(train) and 0 <= train <= 1 else None))
    return out


def read_status():
    try:
        return read_object((RUN / "status.json").read_bytes(), status=True)
    except FileNotFoundError:
        return {}


class History:
    """Keep selected fields in memory. Close the log between polls for Windows replace()."""
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.file_id = self.mtime = None
        self.offset = 0
        self.rows = []
        self.generation = str(time.time_ns())

    def update(self):
        try:
            with (RUN / "history.jsonl").open("rb") as f:
                stat = os.fstat(f.fileno())
                file_id = (stat.st_dev, stat.st_ino)
                # On resume the trainer atomically replaces the log, dropping
                # any updates newer than the last complete checkpoint.
                if (self.file_id != file_id or stat.st_size < self.offset
                        or (stat.st_size == self.offset and stat.st_mtime_ns != self.mtime)):
                    self.reset()
                self.file_id, self.mtime = file_id, stat.st_mtime_ns
                f.seek(self.offset)
                for line in f:
                    if not line.endswith(b"\n"):
                        break  # Retry an incomplete write on the next poll.
                    row = read_object(line)
                    if finite(row.get("step")):
                        self.rows.append({k: row[k] for k in HISTORY_KEYS if finite(row.get(k))})
                    self.offset += len(line)
        except FileNotFoundError:
            if self.file_id is not None:
                self.reset()

    def read(self, limit=None, cursor=""):
        with self.lock:
            self.update()
            count = len(self.rows)
            start = max(0, count - limit) if limit is not None else 0
            generation, _, pos = cursor.partition(".")
            if (limit is None and generation == self.generation and pos.isascii()
                    and pos.isdecimal() and len(pos) <= 12 and int(pos) <= count):
                start = int(pos)
            return dict(history=self.rows[start:], history_start=start,
                        history_cursor=f"{self.generation}.{count}")


log_history = History()


def history(limit=600):
    return log_history.read(limit)["history"]


def pid_alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) can terminate a process on Windows.
        from ctypes import wintypes
        api = ctypes.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.restype = wintypes.HANDLE
        api.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        api.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        api.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = api.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() == 5  # access denied
        try:
            return api.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_held():
    if os.name != "nt":
        return False
    import msvcrt
    try:
        with (RUN / "train.lock").open("rb") as lock:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def snapshot():
    status = read_status()
    state = status.get("state", "idle")
    pending = PAUSE.exists()
    launched = child is not None and child.poll() is None
    alive = launched or pid_alive(status.get("pid")) or lock_held()
    can_pause = alive and state in {"starting", "running", "evaluating"} and not pending
    can_resume = not alive and state in ACTIVE | {"paused", "failed"}
    if state in ACTIVE and not alive:
        state = "interrupted"
    elif alive and pending and state in ACTIVE:
        state = "pausing"
    elif launched and state not in ACTIVE and state != "finished":
        state = "starting"
    return dict(status=status, state=state, can_pause=can_pause, can_resume=can_resume)


def request_pause():
    # The trainer checks only for existence. O_EXCL publishes the marker atomically.
    PAUSE.touch(exist_ok=False)


def resume():
    global child
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    if not python.is_file() or not (ROOT / "train.py").is_file():
        raise FileNotFoundError("请检查项目中的 .venv 和 train.py")
    with (RUN / "train.log").open("ab") as log:
        was_pending = PAUSE.exists()
        PAUSE.unlink(missing_ok=True)
        try:
            child = subprocess.Popen(
                [str(python), "-u", "train.py", "--resume"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            if was_pending:
                request_pause()
            raise


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log every poll.

    def reply(self, code, body):
        html = isinstance(body, bytes)
        if not html:
            body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8" if html else "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def local_host(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def do_GET(self):
        if not self.local_host():
            return self.reply(403, {"error": "请通过本机地址访问"})
        path = urlsplit(self.path).path
        try:
            if path == "/":
                return self.reply(200, (ROOT / "console.html").read_bytes())
            if path == "/api/status":
                with guard:
                    data = snapshot()
                    data["gpu_model"] = gpu_model()
                    data["gpu_util_pct"] = gpu_utilization()
                query = parse_qs(urlsplit(self.path).query)
                if query.get("range") == ["all"]:
                    data.update(log_history.read(cursor=query.get("cursor", [""])[0]))
                else:
                    data["history"] = history()
                try:
                    data["report"] = (RUN / "report.md").read_text(encoding="utf-8-sig", errors="replace")
                except FileNotFoundError:
                    data["report"] = ""
                try:
                    data["review"] = (RUN / "review.md").read_text(encoding="utf8")
                except FileNotFoundError:
                    data["review"] = ""
                return self.reply(200, data)
            self.reply(404, {"error": "页面不存在"})
        except OSError as ex:
            self.reply(503, {"error": f"暂时无法读取训练记录，{ex}"})

    def do_POST(self):
        if (not self.local_host()
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("X-Console-Action") != "1"
                or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            return self.reply(403, {"error": "请从本机控制台操作"})
        if self.path not in ("/api/pause", "/api/resume"):
            return self.reply(404, {"error": "操作不存在"})
        action = self.path.rsplit("/", 1)[1]
        try:
            with guard:
                if not snapshot()["can_" + action]:
                    return self.reply(409, {"error": "训练状态已变化，请刷新后重试"})
                if action == "pause":
                    request_pause()
                else:
                    resume()
            self.reply(200, {"ok": True})
        except OSError as ex:
            self.reply(500, {"error": f"操作失败，{ex}"})


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", PORT), Handler) as server:
        print(f"训练控制台  http://127.0.0.1:{PORT}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
