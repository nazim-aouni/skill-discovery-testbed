"""Experiments 2 and 3 on a local GPU (e.g. RTX 3050 Ti, 4 GB): test-time temperature and best-of-N.

Uses the imitation models of Experiment 1 (experiments/imitation/models/imit_M_s<seed>/). No training.
For every (seed, tau): sample M trajectories per input on the test sets (sd_neural.py bestofn),
then score them with the discovery metrics (sortenv.discovery_metrics):
  Experiment 3 (temperature)            = rows with N = 1
  Experiment 2 (test-time feedback)     = rows with N > 1 (highest-reward of N samples)
Each finished job is exported at once; an interrupted run resumes where it stopped (run the same
command again). Results go to experiments/test_time__<timestamp>/.

Usage (from envs/sorting):
  python scripts/run_test_time_evaluation.py                     # seed 0, tau 0.1..1.0 + 1.5, 2.0, M = 256  (~6-12 h)
  python scripts/run_test_time_evaluation.py --quick             # seed 0, tau 0.1..1.0, M = 128             (~3-5 h)
  python scripts/run_test_time_evaluation.py --seeds 0 1         # both seeds (~12-24 h)
  python scripts/run_test_time_evaluation.py --dry-run           # show the plan only
  python scripts/run_test_time_evaluation.py --aggregate-only    # rebuild tables and figures from finished jobs
Stop with Ctrl+C: the running job saves its progress (per test set) and the next run resumes it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ENV = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ENV / "neural"))
sys.path.insert(0, str(ENV))

import yaml  # noqa: E402

from job_runner import Job, run_queue, run_status  # noqa: E402

EXPERIMENTS = ENV / "experiments"
SETS = [
    {"n": 6, "split": "all"},                       # all 720 orders: exact R*_adapt for the N = 1 rows
    {"n": 8, "split": "heldout", "count": 200},     # IID held-out orders
    {"n": 12, "split": "heldout", "count": 200},
]                                                   # OOD lengths omitted: validity ~0 in Experiment 1


def find_imitation() -> Path:
    c = sorted(EXPERIMENTS.glob("imitation"))
    if not c:
        sys.exit("experiments/imitation (Experiment 1, with the imitation models) not found")
    return c[-1]


def exp_dir(create: bool) -> Path:
    c = sorted(EXPERIMENTS.glob("test_time__*"))
    if c:
        return c[-1]
    if not create:
        sys.exit("no test_time folder yet")
    d = EXPERIMENTS / f"test_time__{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    d.mkdir(parents=True)
    return d


def build_jobs(d: Path, models: Path, seeds, taus, M, N_list, batch):
    (d / "config").mkdir(exist_ok=True)
    jobs = []
    for seed in seeds:                               # seed-major: one seed complete first
        ck = models / f"imit_M_s{seed}" / "model.pt"
        if not (ck.exists() and (ck.parent / "splits.json.gz").exists()):
            sys.exit(f"missing {ck} (or its splits.json.gz)")
        for tau in taus:
            name = f"bon_s{seed}_t{tau:g}"
            cfg = {"seed": seed, "checkpoint": str(ck), "precision": "auto", "eval_batch": batch,
                   "sample": [{**s, "N": M, "tau": float(tau)} for s in SETS]}
            path = d / "config" / f"{name}.yaml"
            if not path.exists():                    # keep the original config when resuming
                path.write_text(yaml.safe_dump(cfg, sort_keys=False))
            jobs.append(Job(name, "bestofn", str(path), scorer="discovery",
                            score_args=["--bestofn", "--N", *map(str, [n for n in N_list if n <= M]),
                                        "--gamma", "1e-9"]))
    return jobs


def aggregate(d: Path, imitation: Path):
    import pandas as pd
    frames = []
    for f in sorted((d / "exports").glob("bon_s*_t*_discovery_metrics.csv")):
        x = pd.read_csv(f)
        x["seed"] = int(f.name.split("_s")[1].split("_")[0])
        frames.append(x)
    if not frames:
        print("no scored jobs yet")
        return
    allm = pd.concat(frames, ignore_index=True)
    allm["set_name"] = "n" + allm["n"].astype(str) + "_" + allm["split"]
    # tau = 0 (greedy) reference from Experiment 1, same splits (the held-out sets there use all held-out inputs)
    g = imitation / "analysis" / "discovery_metrics.csv"
    if g.exists():
        e = pd.read_csv(g)
        e = e[e.set.isin(["n6_all", "n8_iid", "n12_iid"])].copy()
        e["set_name"] = e.set.map({"n6_all": "n6_all", "n8_iid": "n8_heldout", "n12_iid": "n12_heldout"})
        e["seed"] = e.run.str.extract(r"_s(\d+)").astype(int)
        e["tau"], e["N"] = 0.0, 1
        allm = pd.concat([allm, e[e.seed.isin(allm.seed.unique())]], ignore_index=True)
    out = d / "analysis"
    out.mkdir(exist_ok=True)
    allm.to_csv(out / "exp23_all_metrics.csv", index=False)
    cols = ["V", "D", "U", "S", "T"]
    agg = (allm.groupby(["set_name", "tau", "N"])
               .agg(**{c: (c, "mean") for c in cols}, seeds=("seed", "nunique"),
                    discovery_seeds=("discovery", "sum"), useful_seeds=("useful_discovery", "sum"),
                    benchmark=("benchmark", "first"))
               .reset_index())
    exp3, exp2 = agg[agg.N == 1].drop(columns="N"), agg[agg.N > 1]
    exp3.to_csv(out / "exp3_temperature.csv", index=False)
    exp2.to_csv(out / "exp2_feedback.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nEXPERIMENT 3 (N = 1; tau = 0 is greedy from imitation)\n", exp3.round(4).to_string(index=False))
    print("\nEXPERIMENT 2 (best-of-N), N in {16, max}\n",
          exp2[exp2.N.isin([16, exp2.N.max()])].round(4).to_string(index=False))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping figures")
        return
    sets = sorted(agg.set_name.unique())
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    for k, c in enumerate(["V", "D", "U", "S"]):
        for sn in sets:
            e = exp3[exp3.set_name == sn].sort_values("tau")
            ax[k].plot(e.tau, e[c], marker="o", label=sn)
        ax[k].set_title(f"{c} vs temperature (N = 1)")
        ax[k].set_xlabel("tau")
        if c == "S":
            ax[k].axhline(0, color="k", lw=0.8)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(out / "exp3_temperature.png", dpi=130)
    fig, ax = plt.subplots(len(sets), 4, figsize=(18, 3.6 * len(sets)), squeeze=False)
    for i, sn in enumerate(sets):
        for k, c in enumerate(["V", "D", "U", "S"]):
            for tau in sorted(t for t in agg.tau.unique() if t > 0):
                e = agg[(agg.set_name == sn) & (agg.tau == tau)].sort_values("N")
                ax[i][k].plot(e.N, e[c], marker=".", label=f"tau={tau:g}")
            ax[i][k].set_xscale("log", base=2)
            ax[i][k].set_title(f"{sn}: {c} vs N")
            ax[i][k].set_xlabel("N")
            if c == "S":
                ax[i][k].axhline(0, color="k", lw=0.8)
    ax[0][0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "exp2_feedback.png", dpi=110)
    print(f"\ntables and figures in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--taus", type=float, nargs="+", default=[round(0.1 * k, 1) for k in range(1, 11)] + [1.5, 2.0])
    ap.add_argument("--samples", type=int, default=256, help="M, samples per input (best-of-N up to N = M)")
    ap.add_argument("--quick", action="store_true", help="tau 0.1..1.0 only and M = 128")
    ap.add_argument("--batch", type=int, default=128, help="sampling batch (lower if CUDA runs out of memory)")
    ap.add_argument("--workers", type=int, default=2, help="CPU processes for scoring")
    ap.add_argument("--hours", type=float, default=1000, help="stop starting new jobs after this many hours")
    ap.add_argument("--models", type=Path, help="folder with imit_M_s<seed>/ (default: experiments/imitation/models)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--sd-script", type=Path, help=argparse.SUPPRESS)   # testing hook
    a = ap.parse_args()
    if a.quick:
        a.taus, a.samples = [round(0.1 * k, 1) for k in range(1, 11)], 128
    imitation = find_imitation()
    if a.aggregate_only:
        aggregate(exp_dir(create=False), imitation)
        return
    d = exp_dir(create=not a.dry_run) if not a.dry_run else (sorted(EXPERIMENTS.glob("test_time__*")) or
                                                             [EXPERIMENTS / "test_time__<new>"])[-1]
    models = a.models or imitation / "models"
    N_list = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
    if a.dry_run:
        print(f"experiment folder: {d}\nmodels: {models}\nseeds {a.seeds}, taus {a.taus}, M = {a.samples}, "
              f"{len(a.seeds) * len(a.taus)} jobs; sets: {SETS}")
        return
    jobs = build_jobs(d, models, a.seeds, a.taus, a.samples, N_list, a.batch)
    man = d / "manifest.json"
    if not man.exists():
        man.write_text(json.dumps({"experiment": "test_time_evaluation",
                                   "question": "Exp. 3: effect of sampling temperature (N = 1); Exp. 2: test-time "
                                               "external feedback (best-of-N selected by reward), imitation models",
                                   "models": str(models), "seeds": a.seeds, "taus": a.taus, "samples_per_input": a.samples,
                                   "sets": SETS, "metrics": "sortenv/discovery_metrics.py defaults (metrics.md)",
                                   "created": dt.datetime.now().isoformat(timespec="seconds")}, indent=2))
    (d / "logs").mkdir(exist_ok=True)
    print(f"experiment folder: {d}")
    for j in jobs:
        print(f"  {j.name:14s} {run_status(d / 'runs' / j.name)}")
    try:
        run_queue(jobs, d / "runs", d / "exports", gpus=[0], budget_hours=a.hours, min_start_minutes=0.5,
                  stop_grace_minutes=0.2, score_workers=a.workers, max_scorers=1, poll_seconds=10,
                  script=a.sd_script, logfile=d / "logs" / "queue.log")
    except KeyboardInterrupt:
        print("\nstopped: the running job saves its progress; run the same command again to resume")
    aggregate(d, imitation)


if __name__ == "__main__":
    main()
