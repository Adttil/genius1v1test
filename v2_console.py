"""Loopback-only dashboard for a single v2 training directory."""
import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

# Reuse the read-only driver and Windows process helpers. Do not call the
# original console's run-specific readers, launcher or watcher.
from control import collapse, gpu_model, gpu_utilization, pid_alive

ROOT = Path(__file__).resolve().parent
SPECIALIST_PORTS = {"ice-specialist": 8775, "lyney-specialist": 8776}
ACTIVE = {"starting", "running", "evaluating", "pausing"}
METRICS = (
    "step", "train_wr", "opponent", "specialist_start", "loss", "policy_loss", "value_loss",
    "critic_loss", "q_loss", "branch_loss", "branch_flip", "aux_loss", "belief_nll", "entropy", "kl",
    "grad_norm", "lr", "boost", "sps", "iteration_s", "gpu_mb", "agreement", "distill_loss",
)


def load_json(path, default):
    try:
        return json.loads(path.read_bytes(), parse_constant=lambda _: None)
    except FileNotFoundError:
        return default


class History:
    """Read complete JSONL rows once, including after a checkpoint rollback."""

    def __init__(self, path):
        self.path = path
        self.reset()

    def reset(self):
        self.file_id = self.mtime = None
        self.offset = 0
        self.rows = []
        self.generation = str(time.time_ns())

    def update(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            if self.file_id is not None:
                self.reset()
            return
        with stream:
            stat = os.fstat(stream.fileno())
            file_id = (stat.st_dev, stat.st_ino)
            if (self.file_id != file_id or self.offset > stat.st_size or
                    (self.offset == stat.st_size and self.mtime != stat.st_mtime_ns)):
                self.reset()
            self.file_id, self.mtime = file_id, stat.st_mtime_ns
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    break  # Retry a partial append next poll.
                self.offset += len(line)
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or type(row.get("step")) is not int:
                    continue
                if self.rows and row["step"] <= self.rows[-1]["step"]:
                    while self.rows and row["step"] <= self.rows[-1]["step"]:
                        self.rows.pop()
                    self.generation = str(time.time_ns())
                if row.get("branches") == 0:
                    row.pop("branch_loss", None)  # No paired rollouts this batch.
                sample = {k: row[k] for k in METRICS
                          if type(row.get(k)) in (int, float) and math.isfinite(row[k])}
                if row.get("opponent") == "v9":
                    sample["opponent"] = "v9"
                self.rows.append(sample)

    def read(self, query):
        self.update()
        count = len(self.rows)
        start = max(count - 600, 0)
        if query.get("range") == ["all"]:
            start = 0
            generation, _, pos = query.get("cursor", [""])[0].partition(".")
            if (generation == self.generation and len(pos) <= 12 and
                    pos.isascii() and pos.isdigit() and int(pos) <= count):
                start = int(pos)
        return dict(history=self.rows[start:], history_start=start,
                    history_cursor=f"{self.generation}.{count}")


def trainer_active(run, pid):
    # The lock is authoritative even if Windows has recycled a dead PID.
    if os.name == "nt":
        import msvcrt
        try:
            with (run / "train.lock").open("rb") as lock:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            return False
        except FileNotFoundError:
            pass
        except OSError:
            return True
    return pid_alive(pid)


class Console:
    def __init__(self, run, *, ice=False):
        run.mkdir(parents=True, exist_ok=True)
        self.run = run
        self.ice = ice
        status = load_json(run / "status.json", {}) if ice else {}
        name = run.name.casefold()
        self.specialist = name in SPECIALIST_PORTS or "specialist_start" in status
        self.lyney = status.get("specialist_deck", "lyney" if name == "lyney-specialist" else "ice") == "lyney"
        self.deck_label = "莉叶林" if self.lyney else "冰草"
        self.pause = run / "pause.request"
        self.history = History(run / "metrics.jsonl")
        self.guard = threading.Lock()
        self.child = None
        self.previous = None

    def snapshot(self):
        status = load_json(self.run / "status.json", {})
        state = status.get("state", "idle")
        launched = self.child is not None and self.child.poll() is None
        alive = launched or trainer_active(self.run, status.get("pid"))
        # A just-launched trainer may still be loading dependencies, while
        # status.json describes the previous process. Detect early exits too.
        if self.child is not None and status == self.previous:
            state = "starting" if alive else "interrupted"
        elif state in ACTIVE and not alive:
            state = "interrupted"
        elif alive and state == "idle":
            state = "starting"
        if alive and state in ACTIVE and self.pause.exists():
            state = "pausing"
        checkpoint = (self.run / "latest.pt").is_file()
        return dict(
            status=status, state=state, run=self.run.name,
            family="ice" if self.ice else "v2",
            checkpoint=checkpoint,
            can_resume=not alive and state != "finished" and (checkpoint or not self.specialist),
            can_pause=alive and state in {"starting", "running", "evaluating"},
        )

    def review(self):
        """Inspect local telemetry only. No external API and no score-based early stopping."""
        from statistics import mean

        with self.guard:
            snap = self.snapshot()
            if not snap["can_pause"] or snap["state"] != "running":
                return
            log = self.run / "metrics.jsonl"
            if not log.exists():
                return
            with log.open("rb") as stream:
                stream.seek(max(0, os.fstat(stream.fileno()).st_size - 320000))
                if stream.tell():
                    stream.readline()
                lines = [line for line in stream if line.endswith(b"\n")]
            if len(lines) < 100:
                return
            rows = [json.loads(line) for line in lines[-100:]]
            if rows[-1]["step"] != snap["status"]["step"]:
                return
            if self.ice:
                # Never mix the inherited self-play history into the specialist window.
                if self.specialist and rows[0]["step"] <= snap["status"]["specialist_start"]:
                    return
                # This phase uses a teacher, so self-play collapse criteria do not apply.
                end = snap["status"].get("distill_steps", 0)
                if rows[-1]["step"] <= end:
                    kl = [r["distill_loss"] for r in rows if r.get("distill_loss") is not None]
                    agree = [r["agreement"] for r in rows if r.get("agreement") is not None]
                    if kl and agree:
                        note = (f"截至第 {rows[-1]['step']:,} 批，近 100 批平均蒸馏 KL 为 {mean(kl):.4f}，"
                                f"与 v9 的首选行动一致率为 {mean(agree):.1%}。")
                        (self.run / "review.md").write_text(note, encoding="utf8")
                    return
                if rows[0]["step"] <= end:
                    return
            for row in rows:
                row["win_rate"] = row.get("train_wr")
            bad = collapse(rows)
            score = [r["train_wr"] for r in rows if r.get("train_wr") is not None]
            note = (f"截至第 {rows[-1]['step']:,} 批，近 100 批平均策略熵 {mean(r['entropy'] for r in rows):.3f}，"
                    f"平局 {mean(r['draw_rate'] for r in rows):.1%}。")
            if score:
                label = f"{self.deck_label}对冻结 v9 的训练得分" if self.specialist else "对冻结历史策略的训练得分"
                note += f"{label} {mean(score):.1%}。"
            if bad:
                note += "连续两个窗口出现极低熵且高平局或明显失分，已请求暂停。"
                self.pause.touch()
            (self.run / "review.md").write_text(note, encoding="utf8")

    def monitor(self):
        while True:
            try:
                self.review()
            except (OSError, ValueError, KeyError) as err:
                print("Local telemetry", err, flush=True)
            time.sleep(60)

    def read(self, query):
        with self.guard:
            data = self.snapshot()
            data.update(self.history.read(query))
            note = self.run / "review.md"
            if note.is_file():
                data["review"] = note.read_text("utf8")
            data["benchmarks"] = load_json(self.run / "benchmarks.json", [])
            if self.specialist:
                deck = "lyney" if self.lyney else "ice"
                from room_score import room_score
                for row in data["benchmarks"]:
                    if "room" not in row and all("wins" in row.get(d, {}) for d in ("ice", "lyney")):
                        row["room"] = room_score(row["ice"], row["lyney"])
                data["best"] = load_json(self.run / f"best-{deck}.json", None)
            data["gpu_model"] = gpu_model()
            data["gpu_util_pct"] = gpu_utilization()
            return data

    def action(self, action):
        with self.guard:
            data = self.snapshot()
            if not data["can_" + action]:
                return False
            if action == "pause":
                self.pause.touch(exist_ok=False)
                return True
            if not (ROOT / "v2_train.py").is_file():
                raise FileNotFoundError("未找到 v2_train.py")
            with (self.run / "train.log").open("ab") as log:
                pending = self.pause.exists()
                self.pause.unlink(missing_ok=True)
                try:
                    command = [sys.executable, "-B", "-u", "v2_train.py"]
                    if self.ice:
                        command.append("--ice")
                    self.child = subprocess.Popen(
                        [*command, "--run", str(self.run)],
                        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        env=dict(os.environ, PYTHONUTF8="1"),
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError:
                    if pending:
                        self.pause.touch()
                    raise
                self.previous = data["status"]
            return True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in {f"127.0.0.1:{port}", f"localhost:{port}"}

    def reply(self, code, body):
        html = isinstance(body, bytes)
        if not html:
            body = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                         "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "请通过本机地址访问"})
        try:
            url = urlsplit(self.path)
            if url.path == "/":
                page = (ROOT / "v2_console.html").read_bytes()
                if self.server.console.ice:
                    tag = b'data-family="ice"'
                    if self.server.console.specialist:
                        tag += b' data-specialist="lyney"' if self.server.console.lyney else b' data-specialist'
                    page = page.replace(b'data-family="v2"', tag, 1)
                return self.reply(200, page)
            if url.path == "/api/status":
                return self.reply(200, self.server.console.read(parse_qs(url.query)))
            self.reply(404, {"error": "页面不存在"})
        except (OSError, ValueError) as exc:
            self.reply(503, {"error": f"暂时无法读取训练记录，{exc}"})

    def do_POST(self):
        if (not self.local()
                or self.headers.get("Origin") != "http://" + self.headers["Host"]
                or self.headers.get("X-Console-Action") != "1"
                or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin"):
            return self.reply(403, {"error": "请从本机控制台操作"})
        if self.path not in ("/api/pause", "/api/resume"):
            return self.reply(404, {"error": "操作不存在"})
        try:
            if not self.server.console.action(self.path.rsplit("/", 1)[1]):
                return self.reply(409, {"error": "训练状态已变化，请稍后重试"})
            self.reply(200, {"ok": True})
        except (OSError, ValueError) as exc:
            self.reply(500, {"error": f"操作失败，{exc}"})


def open_dashboard(port, run, *, browser=True, ice=False):
    """Open an existing dashboard or launch the loopback server without a terminal."""
    from http.client import HTTPConnection
    import webbrowser

    def ready():
        conn = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            conn.request("GET", "/api/status")
            reply = json.loads(conn.getresponse().read())
            if (reply.get("run") != run.name or "can_pause" not in reply
                    or (reply.get("family") == "ice") != ice):
                raise RuntimeError(f"Port {port} belongs to a different application")
            return True
        except ConnectionRefusedError:
            return False
        finally:
            conn.close()

    run.mkdir(exist_ok=True, parents=True)
    if not ready():
        with (run / "console.log").open("ab") as log:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(ROOT/"v2_console.py"),
                 "--run", str(run), "--port", str(port), *(["--ice"] if ice else [])], cwd=ROOT,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONUTF8="1"),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        for _ in range(60):
            time.sleep(.2)
            if ready():
                break
            if proc.poll() is not None:
                raise RuntimeError(f"Console exited. See {run/'console.log'}")
        else:
            raise TimeoutError("Console did not respond within 12 seconds")
    if browser:
        webbrowser.open(f"http://127.0.0.1:{port}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--ice", action="store_true", help="Ice vs Lyney, v9 distillation then reinforcement learning")
    parser.add_argument("--open", action="store_true", help="Start or reuse the console and open in browser")
    parser.add_argument("--background", action="store_true", help="Start or reuse the console without opening a browser")
    args = parser.parse_args()
    default = "ice-standard" if args.ice else "v2-standard"
    run = (ROOT / (args.run or Path("runs", default))).resolve()
    name = run.name.casefold()
    if name in SPECIALIST_PORTS and (not args.ice or not run.is_dir()):
        parser.error(f"Create the specialist branch first, then use --ice --run runs/{name}.")
    port = args.port if args.port is not None else SPECIALIST_PORTS.get(name, 8773 if args.ice else 8772)
    if run == (ROOT / "runs" / ("v2-standard" if args.ice else "ice-standard")).resolve():
        parser.error("The selected experiment does not match the run directory.")
    if args.open or args.background:
        return open_dashboard(port, run, browser=args.open, ice=args.ice)
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.console = Console(run, ice=args.ice)
        threading.Thread(target=server.console.monitor, daemon=True).start()
        title = server.console.deck_label + "专项" if server.console.specialist else "冰莉" if args.ice else "莉镜 v2"
        print(f"{title}  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
