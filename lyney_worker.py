"""Transfer a verified 7760 checkpoint once, then resume on the local build."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.request import urlopen, Request
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/lyney-specialist"
START = 7760
BASE = ROOT / "handoff/lyney-7760.zip"
URL = "https://github.com/Adttil/genius1v1test/releases/download/lyney-resume-7760/" + BASE.name
SHA = "e8c5571b74f3c3ec0f8255347b73e70ce228a8ebcc78b4a722f9392de460b841"


def digest(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def launch(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def dependencies(source):
    """Reuse only pinned third-party files. Never write to the v0 directory."""
    if source:
        paths = {}
        for rev in read(ROOT / "assets/upstream.json")["revisions"].values():
            paths.update(rev["sha256"])
        versions = read(ROOT / "assets/versions.json")
        for name in ("v9.safetensors", "golden_v9.safetensors"):
            paths["assets/" + name] = versions[name]["sha256"]
        for name, expected in paths.items():
            src, dst = source / name, ROOT / name
            if dst.exists() or not src.is_file() or digest(src) != expected:
                continue
            dst.parent.mkdir(exist_ok=True, parents=True)
            with src.open("rb") as f, dst.open("xb") as out:
                shutil.copyfileobj(f, out)
    launch("tools/fetch_sources.py")
    launch("tools/fetch_baselines.py", "--versions", "9")


def download():
    if not BASE.exists():
        print("Downloading", URL, flush=True)
        part = BASE.with_suffix(".zip.part")
        with urlopen(URL, timeout=120) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f, 1024 * 1024)
        check(digest(part) == SHA, "Checkpoint download checksum mismatch")
        part.rename(BASE)
    check(digest(BASE) == SHA, "Unexpected lyney-7760.zip")


def verify_engine():
    os.environ["ICE_LYNEY"] = "1"
    os.environ.pop("LINNEA_TACTICAL_ARENA", None)
    for name, sha in read(ROOT / "handoff/engine.json").items():
        check(digest(ROOT / name) == sha, f"Modified input: {name}")
    launch("tools/fetch_sources.py", "--check-only")
    launch("tools/fetch_baselines.py", "--versions", "9", "--check-only")
    launch("-m", "unittest", "discover", "-s", "tests", "-p", "test_ice*.py")


def make_run(dest):
    from policy import torch, load_teacher
    from v2_train import VERSION, lineage, save_json, write
    from v2_eval import ice_summary
    from v2_model import Actor
    local = lineage(True)
    with ZipFile(BASE) as z:
        def load(name):
            return torch.load(io.BytesIO(z.read(name)), weights_only=True, map_location="cpu")
        ck = load("latest.pt")
        ice = load("ice-7960.pt")
        pairs = z.read("pairs/7760-v9.json")
        metrics = z.read("metrics.jsonl")
    cfg, stats, original = ck["cfg"], ck["stats"], ck["fingerprint"]
    check(ck["version"] == VERSION and cfg["family"] == "ice" and stats["step"] == START
          and ck["matches"][-1]["step"] == START and ice["family"] == "ice"
          and ice["step"] == 7960 and ice["seed"] == cfg["seed"] and ice["fingerprint"] == original,
          "Wrong checkpoint or reference")
    check(dict(original, **{"arena_ice.dll": local["arena_ice.dll"]}) == local,
          "Model, deck or v9 differs from 7760")
    check(ice_summary(json.loads(pairs))["lyney"]["wins"] == ck["matches"][-1]["lyney"]["wins"]
          and json.loads(metrics.splitlines()[-1])["step"] == START, "Mismatched 7760 records")
    probe = Actor()
    for state in (ck["learner"]["ema"], ice["actor"]):
        probe.load_state_dict(state, strict=True)
    load_teacher(9, "cpu")
    cfg.update(steps=START+3000, specialist_start=START, specialist_deck="lyney",
               forked_from="ice-retry-7760")
    stats.update(state="paused", phase="已暂停", message="莉叶林专项 · 对 v9 冰草",
                 specialist_start=START, specialist_deck="lyney", ice_step=7960,
                 total_steps=cfg["steps"], pid=0, opponent="v9", train_wr=None,
                 updated_at=time.time(), device_name=None, gpu_mb=None, reserved_mb=None, eta_s=None)
    # The training state (including optimizer moments) is unchanged. Only the new
    # experiment's mixed-deck opponents, practice roots and throughput history reset.
    ck.update(pool={}, review=[], fresh=[], speeds={}, fingerprint=local, ice_actor=ice["actor"])
    for name in ("pool", "pairs", "candidates"):
        (dest / name).mkdir()
    (dest / "pairs/7760-v9.json").write_bytes(pairs)
    (dest / "metrics.jsonl").write_bytes(metrics)
    save_json(dest/"transfer.json", dict(sha256=SHA, original=original, local=local))
    save_json(dest/"status.json", stats)
    save_json(dest/"benchmarks.json", ck["matches"])
    write(dest/"latest.pt", ck)


def prepare():
    if RUN.exists():
        status = read(RUN / "status.json")
        check(status.get("specialist_deck") == "lyney" and status.get("specialist_start") == START
              and (RUN / "latest.pt").is_file(), "A different run already exists")
        print("Keeping existing run", status["step"], status["state"])
        return
    check(shutil.disk_usage(ROOT).free >= 3_500_000_000, "Allow at least 3.5 GB for the run")
    download()
    verify_engine()
    RUN.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN.parent) as tmp:
        dest = Path(tmp) / "staged"
        dest.mkdir()
        make_run(dest)
        dest.rename(RUN)
    print("Ready", RUN, START, "->", START+3000)


def start():
    os.environ.pop("LINNEA_TACTICAL_ARENA", None)
    prepare()
    launch("v2_console.py", "--ice", "--run", str(RUN), "--port", "8776", "--background")
    site = "http://127.0.0.1:8776"
    with urlopen(site + "/api/status", timeout=10) as stream:
        data = json.load(stream)
    check(data["run"] == RUN.name and data["status"]["specialist_deck"] == "lyney",
          "Wrong dashboard on port 8776")
    if data["can_resume"]:
        with urlopen(Request(site + "/api/resume", data=b"",
                            headers={"Origin": site, "X-Console-Action": "1"}), timeout=10) as reply:
            check(json.load(reply)["ok"], "Could not start")
    print(site, "Check training progress in runs/lyney-specialist/train.log")


def export(step):
    """Export only the trained side; keep optimizer and other policy local."""
    import torch
    from v2_train import write, save_json
    if step is None:
        step = read(RUN/"best-lyney.json")["step"]
    if step == START:
        download()
        with ZipFile(BASE) as z:
            original = torch.load(io.BytesIO(z.read("latest.pt")), map_location="cpu", weights_only=True)
        actor = original["learner"]["ema"]
        seed = original["cfg"]["seed"]
        fp = original["fingerprint"]
    else:
        t = torch.load(RUN/"candidates"/f"{step}.pt", weights_only=True, map_location="cpu")
        check(t.get("specialist_deck")=="lyney" and t["lyney_step"]==t["step"]==step, "Not a Lyney candidate")
        actor, seed, fp = t["lyney_actor"], t["seed"], t["fingerprint"]
    dev = next(r for r in read(RUN/"benchmarks.json") if r["step"]==step)
    out = ROOT/"exchange/lyney"/f"lyney-{step}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        write(out, dict(actor=actor, step=step, seed=seed, family="ice", deck="lyney", fingerprint=fp))
    existing = torch.load(out, weights_only=True, map_location="cpu")
    check(existing["step"]==step and existing["deck"]=="lyney" and
          all(torch.equal(existing["actor"][k],v) for k,v in actor.items()), "Conflicting export")
    save_json(out.with_suffix(".json"), dict(step=step, deck="lyney", opponent="v9-ice",
              score=dev["lyney"], sha256=digest(out), fingerprint=fp))
    print(out, digest(out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("deps","prepare","start","export"))
    p.add_argument("--from-v0", type=Path)
    p.add_argument("--step", type=int)
    args = p.parse_args()
    if args.action == "deps":
        dependencies(args.from_v0)
    elif args.action == "start":
        start()
    elif args.action == "prepare":
        prepare()
    else:
        export(args.step)
