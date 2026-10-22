"""Download the frozen dataset (hi-small-v1) from the GitHub Release and verify every checksum.

    python scripts/fetch_data.py                 # processed dataset -> data/processed/hi-small-v1/
    python scripts/fetch_data.py --raw           # also the raw IBM HI-Small files -> data/raw/

Needs the GitHub CLI (`gh auth login`) for private repos; public repos also work without it.
Checksums come from manifests/hi-small-v1_manifest.json (processed) and manifests/HI-Small_manifest.json (raw).
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from fedshield.utils.config import REPO_ROOT, get_paths

REPO = "prags8585/FedShield-AML-Triage"
TAG = "hi-small-v1"


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(name, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("gh"):
        subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", name,
                        "--dir", str(dest.parent), "--clobber"], check=True)
    else:
        urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/{TAG}/{name}", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="also fetch the raw IBM files")
    args = ap.parse_args()
    P = get_paths()
    man = json.load(open(REPO_ROOT / "manifests" / f"{TAG}_manifest.json"))
    out = P["processed_dir"] / TAG
    todo = [(fn, out / fn, meta["sha256"]) for fn, meta in man["files"].items()]
    if args.raw:
        raw = json.load(open(REPO_ROOT / "manifests" / "HI-Small_manifest.json"))
        todo += [(f["file"], P["raw_dir"] / f["file"], f["sha256"]) for f in raw["files"]]
    for name, dest, want in todo:
        if dest.exists() and sha256(dest) == want:
            print(f"ok (already present)  {name}")
            continue
        print(f"downloading {name} ...")
        download(name, dest)
        got = sha256(dest)
        if got != want:
            raise SystemExit(f"CHECKSUM MISMATCH for {name}: expected {want[:12]}, got {got[:12]}")
        print(f"ok (verified)         {name}")


if __name__ == "__main__":
    main()
