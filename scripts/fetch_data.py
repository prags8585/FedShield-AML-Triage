"""Download the frozen dataset (default hi-medium-v1) from the GitHub Release and verify every checksum.

    python scripts/fetch_data.py                 # processed dataset -> data/processed/hi-medium-v1/
    python scripts/fetch_data.py --raw           # also the raw IBM files -> the raw dir

Needs the GitHub CLI (`gh auth login`) for private repos; public repos also work without it.
Checksums come from manifests/<version>_manifest.json (processed) and manifests/<dataset>_manifest.json (raw).
"""
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

from fedshield.utils.config import REPO_ROOT, get_paths

REPO = "prags8585/FedShield-AML-Triage"
DEFAULT_TAG = "hi-medium-v1"


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def download(name, dest: Path, TAG=DEFAULT_TAG):
    """Download release asset `name` into dest's folder."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("gh"):
        subprocess.run(["gh", "release", "download", TAG, "--repo", REPO, "--pattern", name,
                        "--dir", str(dest.parent), "--clobber"], check=True)
    else:
        urllib.request.urlretrieve(f"https://github.com/{REPO}/releases/download/{TAG}/{name}", dest.parent / name)


def fetch_one(name, dest: Path, want_sha: str, TAG, compressed: bool):
    """Raw IBM files are stored in the release as <name>.gz (GitHub's limit is 2 GB per file)."""
    if dest.exists() and sha256(dest) == want_sha:
        print(f"ok (already present)  {name}")
        return
    asset = name + ".gz" if compressed else name
    print(f"downloading {asset} ...")
    download(asset, dest, TAG)
    if compressed:
        gz = dest.parent / asset
        with gzip.open(gz, "rb") as fin, open(dest, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 22)
        gz.unlink()
    got = sha256(dest)
    if got != want_sha:
        raise SystemExit(f"CHECKSUM MISMATCH for {name}: expected {want_sha[:12]}, got {got[:12]}")
    print(f"ok (verified)         {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", action="store_true", help="also fetch the raw IBM files")
    ap.add_argument("--version", default=DEFAULT_TAG, help="dataset version / release tag")
    args = ap.parse_args()
    TAG = args.version
    P = get_paths()
    man = json.load(open(REPO_ROOT / "manifests" / f"{TAG}_manifest.json"))
    out = P["processed_dir"] / TAG
    todo = [(fn, out / fn, meta["sha256"], False) for fn, meta in man["files"].items()]
    if args.raw:
        raw = json.load(open(REPO_ROOT / "manifests" / f"{man['source_manifest']['dataset']}_manifest.json"))
        todo += [(f["file"], P["raw_dir"] / f["file"], f["sha256"], True) for f in raw["files"]]
    for name, dest, want, compressed in todo:
        fetch_one(name, dest, want, TAG, compressed)


if __name__ == "__main__":
    main()
