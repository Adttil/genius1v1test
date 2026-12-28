"""Restore the two pinned Retaim source subsets. Requires only Python 3.13."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import re
import sys
import tarfile
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "assets" / "upstream.json"
CORE = "crates/retaim-core/src/"
REPO = "piovium/retaim-invokation"


def source_path(version, name):
    """Map allowed local paths to paths relative to the pinned upstream tree."""
    if not re.fullmatch(r"[a-zA-Z0-9_./-]+", name) or ".." in name.split("/"):
        raise ValueError(f"Invalid path in manifest: {name}")
    if name.startswith(f"extern/v{version}/"):
        path = name.split("/", 2)[2]
        if path in ("decks/classic.toml", "decks/meta.toml"):
            return path
        if path.startswith(CORE) and path.endswith((".rs", ".bin")):
            return path
    if name.startswith(f"model{version}/") and name.count("/") == 1:
        leaf = name.split("/")[1]
        if leaf.endswith(".py") and leaf != "_retaim_native.py":
            return "train/retaim_train/" + leaf
        if leaf == "vocab.rs" or leaf.endswith(".bin"):
            return CORE + "v2/generated/" + leaf
    raise ValueError(f"Unexpected dependency: {name}")


def adapt_attention(data, expected):
    # Local change, 2026-12-28. CUDA FP32 uses the reference attention path.
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected upstream model.py before the FP32 patch")
    before = b'if backend in ("sdpa", "hybrid") and q.is_cuda:'
    after = before[:-1] + b' and q.dtype != torch.float32:'
    if data.count(before) != 1:
        raise ValueError("Expected exactly one CUDA attention condition in model.py")
    # Match the two Windows-adapted model files byte for byte on every OS.
    return data.replace(before, after).replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def fetch(revision, wanted):
    commit = revision["commit"]
    url = f"https://codeload.github.com/{REPO}/tar.gz/{commit}"
    prefix = f"retaim-invokation-{commit}/"
    print(f"Fetching {REPO} @ {commit}", flush=True)
    for attempt in range(3):
        pending = dict(wanted)
        verified = {}
        try:
            with urlopen(url, timeout=60) as stream, tarfile.open(fileobj=stream, mode="r|gz") as archive:
                for member in archive:
                    if not member.name.startswith(prefix):
                        continue
                    src = member.name[len(prefix):]
                    if src not in pending:
                        continue
                    if not member.isfile() or not 0 <= member.size <= 16 * 1024**2:
                        raise ValueError(f"Unexpected archive member: {member.name}")
                    # Never use archive paths as output paths. Some generated
                    # tables are shared between the Rust and Python subsets.
                    with archive.extractfile(member) as file:
                        data = file.read()
                    if src == "train/retaim_train/model.py":
                        data = adapt_attention(data, revision["upstream_model_py_sha256"])
                    digest = hashlib.sha256(data).hexdigest()
                    for name in pending.pop(src):
                        if digest != revision["sha256"][name]:
                            raise ValueError(f"Unexpected SHA-256 for {name}")
                        verified[name] = data
                    if not pending:
                        return verified
            raise ValueError(f"Missing from upstream archive: {', '.join(pending)}")
        except (OSError, http.client.HTTPException, tarfile.TarError, EOFError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def restore(check_only):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    if manifest["repository"] != REPO or set(manifest["revisions"]) != {"7", "9"}:
        raise ValueError("Unexpected repository or version in upstream.json")
    requests = []
    errors = []
    count = 0
    for version, revision in manifest["revisions"].items():
        if not re.fullmatch("[0-9a-f]{40}", revision["commit"]):
            raise ValueError(f"Invalid v{version} commit")
        wanted = {}
        for name, expected in revision["sha256"].items():
            source = source_path(version, name)
            path = ROOT / name
            if path.resolve() != path or not re.fullmatch("[0-9a-f]{64}", expected):
                raise ValueError(f"Unexpected path or SHA-256: {name}")
            count += 1
            if not path.exists():
                if check_only:
                    errors.append(f"Missing: {name}")
                else:
                    wanted.setdefault(source, []).append(name)
                continue
            with path.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                    errors.append(f"SHA-256 mismatch, preserving local file: {name}")
        if wanted:
            requests.append((revision, wanted))
    if errors:
        raise ValueError("\n".join(errors))

    # Check both archives before creating the first file. Existing files and
    # the two project-owned _retaim_native.py adapters are never overwritten.
    verified = {}
    for revision, wanted in requests:
        verified.update(fetch(revision, wanted))
    for name, data in verified.items():
        path = ROOT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            file.write(data)
    print(f"SHA-256 OK for {count} dependencies ({len(verified)} restored).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                        help="Report missing or changed files without downloads or writes.")
    args = parser.parse_args()
    try:
        restore(args.check_only)
    except (OSError, http.client.HTTPException, tarfile.TarError, EOFError, ValueError, KeyError) as exc:
        sys.exit(f"Source check failed: {exc}")


if __name__ == "__main__":
    main()
