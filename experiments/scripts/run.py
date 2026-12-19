"""Run one configured experiment in an isolated, timestamped directory.

Usage:
    python scripts/run.py configs/closure_controls.yaml

Creates experiments/<name>__<UTC timestamp>/ with
    config/   copy of the config
    logs/     run.log
    results/  raw per-input CSV tables
    analysis/ summary.json (+ summary CSV)
    report/   report.md (generated skeleton with the summary tables)
    manifest.json  code commit, dirty flag, software, hardware, timing
Existing directories are never overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ENV_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV_DIR))

from sortenv import __version__  # noqa: E402
from sortenv.distance import backend  # noqa: E402
from sortenv.experiments import REGISTRY  # noqa: E402


def git_info() -> dict:
    def sh(*args):
        return subprocess.run(["git", *args], cwd=ENV_DIR, capture_output=True, text=True).stdout.strip()
    try:
        # experiments/ holds run outputs and is excluded from the dirty check
        status = sh("status", "--porcelain", "--", ".", ":(exclude)experiments")
        return {"commit": sh("rev-parse", "HEAD"), "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    git = git_info()  # before any output is written
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = ENV_DIR / "experiments" / f"{cfg['name']}__{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("config", "logs", "results", "analysis", "report"):
        (out / sub).mkdir()
    (out / "config" / "config.yaml").write_text(Path(args.config).read_text())
    logf = open(out / "logs" / "run.log", "w")

    def log(msg: str) -> None:
        line = f"[{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}] {msg}"
        print(line)
        logf.write(line + "\n")
        logf.flush()

    manifest = {
        "experiment_id": cfg["id"], "name": cfg["name"], "timestamp_utc": stamp,
        "git": git, "sortenv_version": __version__, "distance_backend": backend(),
        "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "config_file": str(args.config),
    }
    log(f"start {cfg['id']} {cfg['name']} commit={manifest['git']['commit']} dirty={manifest['git']['dirty']}")
    run_fn, summarize_fn = REGISTRY[cfg["experiment"]]
    cfg["_out_dir"] = str(out)
    t0 = time.time()
    tables = run_fn(cfg, log)
    for name, df in tables.items():
        df.to_csv(out / "results" / f"{name}.csv", index=False)
    summary = summarize_fn(tables, cfg)
    (out / "analysis" / "summary.json").write_text(json.dumps(summary, indent=2))
    if "rows" in summary:
        pd.DataFrame(summary["rows"]).to_csv(out / "analysis" / "summary.csv", index=False)
    manifest["wall_clock_seconds"] = round(time.time() - t0, 2)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "report" / "report.md").write_text(
        f"# {cfg['id']} {cfg['name']}\n\n"
        f"Question: {cfg.get('question', '')}\n\n"
        f"Commit: `{manifest['git']['commit']}` (dirty={manifest['git']['dirty']}); "
        f"wall clock {manifest['wall_clock_seconds']} s.\n\n"
        "Machine-readable summary: `analysis/summary.json`. Interpretation is in the\n"
        "environment-level PILOT_REPORT.md and in FINDINGS.md.\n")
    log(f"done in {manifest['wall_clock_seconds']} s -> {out}")


if __name__ == "__main__":
    main()
