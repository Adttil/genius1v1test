"""Fetch the selected Retaim weights and golden samples, or verify them offline."""

import argparse
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.request import urlopen


ASSETS = Path(__file__).resolve().parents[1] / "assets"
RELEASES = "https://github.com/piovium/retaim-invokation/releases/download/weights/"
VERSIONS = ("6", "7", "9")


def selected_files(versions):
    manifest = json.loads((ASSETS / "versions.json").read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict):
        raise ValueError("Expected an object in assets/versions.json")
    files = []
    for version in dict.fromkeys(versions):
        for name in (f"golden_v{version}.safetensors", f"v{version}.safetensors"):
            item = manifest.get(name)
            if not isinstance(item, dict):
                raise ValueError(f"Missing entry for {name} in assets/versions.json")
            url, digest = item.get("url"), item.get("sha256")
            if not isinstance(url, str) or not url.startswith(f"{RELEASES}v{version}.") or not url.endswith(".safetensors"):
                raise ValueError(f"Unexpected release URL for {name}")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
                raise ValueError(f"Invalid SHA-256 for {name}")
            files.append((ASSETS / name, url, digest.lower()))
    return files


def verify(path, expected):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch (expected {expected}, got {actual})")


def ensure(path, url, expected, check_only):
    if path.is_file():
        try:
            verify(path, expected)
        except ValueError as exc:
            raise ValueError(f"{exc}. Kept existing file. Move it aside before retrying.") from exc
        print(f"OK  {path.name} (already verified)")
        return
    if path.exists() or path.is_symlink():
        raise FileExistsError("Destination is not a regular file. Left untouched.")
    if check_only:
        raise FileNotFoundError("Missing file. Run without --check-only to download.")

    print(f"Downloading {path.name} ...", flush=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False)
    partial = Path(temp.name)
    try:
        with temp, urlopen(url, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                temp.write(chunk)
        verify(partial, expected)
        # Publish only a verified file. Both operations fail if another
        # process created the destination while the download was in flight.
        if os.name == "nt":
            partial.rename(path)
        else:
            path.hardlink_to(partial)
        print(f"OK  {path.name} (downloaded and verified)")
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", choices=VERSIONS, default=VERSIONS,
                        help="One or more teacher versions (default: all)")
    parser.add_argument("--check-only", action="store_true",
                        help="Verify local files only. Never download or modify anything.")
    args = parser.parse_args()
    try:
        files = selected_files(args.versions)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    failures = 0
    for path, url, expected in files:
        try:
            ensure(path, url, expected, args.check_only)
        except (OSError, ValueError, HTTPException) as exc:
            print(f"ERROR  assets/{path.name}: {exc}", file=sys.stderr)
            failures += 1
    print(f"Verified {len(files) - failures}/{len(files)} files.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
