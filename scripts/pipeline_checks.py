"""Small gate/report steps used by the Airflow DAG `fedshield_eda` (they also work standalone).

    python scripts/pipeline_checks.py raw             [--dataset HI-Medium]   # raw files must match their manifest
    python scripts/pipeline_checks.py rebuild-compare [--dataset HI-Medium]   # rebuild the frozen dataset and compare checksums (~15 min)
    python scripts/pipeline_checks.py report          [--dataset HI-Medium]   # one-page summary of the whole EDA run

Every subcommand exits non-zero on failure, so a pipeline stops at the first broken step.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import nbformat
import yaml

from fedshield.utils.config import REPO_ROOT, get_paths, load_config
from fedshield.utils.io import git_commit


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def cmd_raw(ds):
    P = get_paths()
    man = json.load(open(P["manifest_dir"] / f"{ds}_manifest.json"))
    bad = 0
    for f in man["files"]:
        p = P["raw_dir"] / f["file"]
        ok = p.exists() and p.stat().st_size == f["bytes"] and sha256(p) == f["sha256"]
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {f['file']}  ({f['bytes']:,} bytes)")
    if bad:
        sys.exit(f"{bad} raw file(s) do not match manifests/{ds}_manifest.json: refusing to continue")
    print("raw files match the manifest")


def cmd_rebuild_compare(ds):
    P = get_paths()
    cfg = load_config(f"configs/data_{ds.lower()}-v1.yaml")
    version = cfg["version"]
    frozen = json.load(open(P["manifest_dir"] / f"{version}_manifest.json"))
    vcfg = dict(cfg, version=version + "-verify")
    cfg_path = P["interim_dir"] / ds / "rebuild_check.yaml"
    cfg_path.write_text(yaml.safe_dump(vcfg))
    subprocess.run([sys.executable, "scripts/build_v1.py", "--config", str(cfg_path)], check=True, cwd=REPO_ROOT)
    vman_path = P["manifest_dir"] / f"{version}-verify_manifest.json"
    vman = json.load(open(vman_path))
    shutil.move(str(vman_path), str(P["interim_dir"] / ds / vman_path.name))     # keep Git clean
    bad = 0
    for name, meta in frozen["files"].items():
        same = vman["files"][name]["sha256"] == meta["sha256"]
        bad += not same
        print(f"{'IDENTICAL' if same else 'DIFFERENT'}  {name}")
    if bad:
        sys.exit(f"{bad} file(s) differ between the frozen dataset and a fresh rebuild: the build is not reproducible")
    print("a fresh rebuild is byte-identical to the frozen dataset")


def cmd_report(ds):
    P = get_paths()
    eda = P["results_dir"] / "eda" / ds
    cfg = load_config(f"configs/data_{ds.lower()}-v1.yaml")
    ver = json.load(open(eda / "verification.json"))
    find = json.load(open(eda / "findings.json"))
    man = json.load(open(P["manifest_dir"] / f"{cfg['version']}_manifest.json"))
    nb_path = REPO_ROOT / "notebooks" / "02_hi-medium_eda_walkthrough.ipynb"
    nb = nbformat.read(nb_path, 4) if nb_path.exists() else None
    nb_err = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error") if nb else None
    nb_charts = sum(1 for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {})) if nb else None
    sections = find["_meta"]["sections_present"]
    report = {"dataset": ds, "version": cfg["version"], "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "git_commit": git_commit(),
              "eda_sections_run": sections, "eda_sections_count": len(sections),
              "verification": {"checks": ver["checks"], "passed": ver["passed"], "failed": ver["failed"], "run_utc": ver["created_utc"]},
              "frozen_files": {k: {"rows": v["rows"], "bytes": v["bytes"], "sha256": v["sha256"][:16]} for k, v in man["files"].items()},
              "frozen_build_hard_checks_passed": all(c["passed"] for c in man["checks"] if c["hard"]),
              "notebook": {"charts": nb_charts, "error_outputs": nb_err},
              "headline": {"transactions": find["integrity"]["n"], "laundering": find["integrity"]["pos"],
                           "schemes": find["scenarios"]["n"], "scheme_groups": find["scenarios"]["independent_groups"]}}
    json.dump(report, open(eda / "pipeline_report.json", "w"), indent=2)
    print(f"=== EDA pipeline report: {ds} ({cfg['version']}) ===")
    print(f"EDA sections run     : {len(sections)} ({', '.join(sections)})")
    print(f"independent checks   : {ver['passed']} / {ver['checks']} pass")
    print(f"frozen build checks  : {'all hard checks pass' if report['frozen_build_hard_checks_passed'] else 'FAILED'}")
    print(f"notebook             : {nb_charts} charts, {nb_err} error outputs")
    ok = ver["failed"] == 0 and report["frozen_build_hard_checks_passed"] and nb_err == 0
    if not ok:
        sys.exit("pipeline report: something failed (see above)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["raw", "rebuild-compare", "report"])
    ap.add_argument("--dataset", default="HI-Medium")
    a = ap.parse_args()
    {"raw": cmd_raw, "rebuild-compare": cmd_rebuild_compare, "report": cmd_report}[a.command](a.dataset)
