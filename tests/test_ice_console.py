"""Exercise the ice dashboard with an isolated stand-in. No CUDA or real runs."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import v2_console as console


class IceConsoleTest(unittest.TestCase):
    def setUp(self):
        base = console.ROOT / ".tmp"
        base.mkdir(exist_ok=True)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=base)))
        self.enterContext(patch.object(console, "ROOT", self.root))
        self.enterContext(patch.object(console, "gpu_model", return_value=None))
        self.enterContext(patch.object(console, "gpu_utilization", return_value=None))
        self.run = self.root / "runs/ice-standard"
        self.ui = console.Console(self.run, ice=True)

    def test_disjoint_launchers(self):
        (self.root / "runs/ice-specialist").mkdir()
        (self.root / "runs/lyney-specialist").mkdir()
        for args, port, run, flag in [
            (["--ice"], 8773, "ice-standard", True),
            (["--ice", "--run", "runs/ice-specialist"], 8775, "ice-specialist", True),
            (["--ice", "--run", "runs/lyney-specialist"], 8776, "lyney-specialist", True),
            ([], 8772, "v2-standard", False),
        ]:
            with patch.object(sys, "argv", ["v2_console.py", "--background", *args]), \
                    patch.object(console, "open_dashboard") as opener:
                console.main()
                opener.assert_called_once_with(port, self.root / "runs" / run, browser=False, ice=flag)

    def test_specialist_requires_existing_branch_and_checkpoint(self):
        run = self.root / "runs/ice-specialist"
        argv = ["v2_console.py", "--background", "--ice", "--run", "runs/ice-specialist"]
        with patch.object(sys, "argv", argv), patch.object(sys, "stderr"), \
                patch.object(console, "open_dashboard") as opener, self.assertRaises(SystemExit):
            console.main()
        opener.assert_not_called()
        self.assertFalse(run.exists())
        run.mkdir()
        ui = console.Console(run, ice=True)
        ui.pause.touch()
        (self.root / "v2_train.py").touch()
        with patch.object(console.subprocess, "Popen") as spawn:
            self.assertFalse(ui.snapshot()["can_resume"])
            self.assertFalse(ui.action("resume"))
            self.assertTrue(ui.pause.exists())
            spawn.assert_not_called()
            (run / "latest.pt").touch()
            self.assertTrue(ui.action("resume"))
            self.assertFalse(ui.pause.exists())
            args = spawn.call_args.args[0]
            self.assertIn("-B", args)
            self.assertEqual(args[-4:], ["v2_train.py", "--ice", "--run", str(run)])
            spawn.return_value.poll.return_value = None
            self.assertTrue(ui.action("pause"))
            self.assertTrue(ui.pause.exists())

    def test_specialist_history_and_monitor_start_at_fork(self):
        run = self.root / "runs/ice-specialist"
        ui = console.Console(run, ice=True)
        handler = Mock(path="/")
        handler.server.console = ui
        (self.root / "v2_console.html").write_bytes(b'<html data-family="v2">')
        console.Handler.do_GET(handler)
        handler.reply.assert_called_once_with(200, b'<html data-family="ice" data-specialist>')
        start = 7960
        rows = [dict(step=start, entropy=.01, draw_rate=1., opponent=7460, train_wr=0.)]
        rows.extend(dict(step=start+i, specialist_start=start, entropy=.1, draw_rate=0.,
                         opponent="v9", train_wr=.5) for i in range(1, 101))
        log = run / "metrics.jsonl"
        log.write_text("".join(json.dumps(r)+"\n" for r in rows[:-1]))
        status = dict(step=start+99, specialist_start=start, distill_steps=960)
        with patch.object(ui, "snapshot", return_value=dict(state="running", can_pause=True, status=status)):
            ui.review()
            data = ui.read({"range": ["all"]})
            self.assertNotIn("review", data)
            self.assertEqual(data["history"][1]["opponent"], "v9")
            self.assertEqual(data["history"][0]["opponent"], 7460)
            self.assertEqual(data["history"][9]["specialist_start"], start)
            with log.open("a") as stream:
                stream.write(json.dumps(rows[-1])+"\n")
            status["step"] += 1
            ui.review()
            update = ui.read({"range": ["all"], "cursor": [data["history_cursor"]]})
            self.assertIn("冰草对冻结 v9 的训练得分 50.0%", update["review"])
            self.assertEqual([r["step"] for r in update["history"]], [start + 100])

    def test_lyney_specialist_page_and_monitor(self):
        run = self.root / "runs/lyney-specialist"
        run.mkdir()
        start = 7760
        status = dict(step=start+100, specialist_start=start, specialist_deck="lyney",
                      distill_steps=960, ice_step=7960)
        (run / "status.json").write_text(json.dumps(status))
        ui = console.Console(run, ice=True)
        self.assertFalse(ui.snapshot()["can_resume"])
        handler = Mock(path="/")
        handler.server.console = ui
        (self.root / "v2_console.html").write_bytes(b'<html data-family="v2">')
        console.Handler.do_GET(handler)
        handler.reply.assert_called_once_with(200, b'<html data-family="ice" data-specialist="lyney">')
        rows = [dict(step=start+i, entropy=.1, draw_rate=0., opponent="v9", train_wr=.625)
                for i in range(1, 101)]
        (run / "metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        best = dict(step=start+100, lyney=dict(score=.65), ice=dict(score=.5))
        (run / "best-lyney.json").write_text(json.dumps(best))
        with patch.object(ui, "snapshot", return_value=dict(state="running", can_pause=True, status=status)):
            ui.review()
            update = ui.read({})
        self.assertIn("莉叶林对冻结 v9 的训练得分 62.5%", update["review"])
        self.assertEqual(update["best"], best)
        self.assertEqual(update["status"]["ice_step"], 7960)
        self.assertEqual(len(update["history"]), 100)

    def test_pause_resume_keeps_family(self):
        (self.root / "v2_train.py").write_text("""
from pathlib import Path
import sys, time
assert sys.argv[1:3] == ["--ice", "--run"]
run = Path(sys.argv[3])
assert not (run / "pause.request").exists()
print("resume" if (run / "latest.pt").exists() else "start")
(run / "started").touch()
for _ in range(300):
    if (run / "pause.request").exists():
        (run / "latest.pt").touch()
        break
    time.sleep(.01)
""")
        for _ in range(2):
            self.assertTrue(self.ui.action("resume"))
            for _ in range(200):
                if (self.run / "started").exists():
                    break
                time.sleep(.01)
            (self.run / "started").unlink()
            self.assertTrue(self.ui.action("pause"))
            self.assertEqual(self.ui.child.wait(timeout=6), 0)
            self.assertTrue(self.ui.snapshot()["checkpoint"])
        self.assertEqual((self.run / "train.log").read_text().splitlines(), ["start", "resume"])

    def test_distillation_and_asymmetric_scores(self):
        metrics = [dict(step=i, distill_loss=.32, agreement=.73) for i in range(1, 101)]
        (self.run / "metrics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in metrics))
        results = [dict(step=100, ice=dict(score=.4), lyney=dict(score=.6), v9=dict(score=.5))]
        (self.run / "benchmarks.json").write_text(json.dumps(results))
        with patch.object(self.ui, "snapshot", return_value=dict(
                state="running", can_pause=True, status=dict(step=100, distill_steps=960))):
            self.ui.review()
            info = self.ui.read({})
        self.assertIn("73.0%", info["review"])
        self.assertFalse(self.ui.pause.exists())
        self.assertEqual(info["benchmarks"], results)
        self.assertEqual(info["history"], metrics)


if __name__ == "__main__":
    unittest.main()
