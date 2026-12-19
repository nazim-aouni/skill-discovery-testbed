"""Score neural runs (eval_<tag>.json / bestofn.json written by models/training/sd_neural.py) with sortenv.

Usage:
  python scripts/score_neural.py <run_dir> [<run_dir> ...] --out scores.csv [--tags final start] [--workers 4]
  python scripts/score_neural.py <bestofn_run_dir> --bestofn --out bestofn.csv

For each run and evaluation set (one CSV row):
  validity, reward R, mean cost, distances to Cl_0 / Cl_1, novel-valid coverage,
  exact matches and distances to each hidden algorithm, buffer-move use, and
  R_star_hind_sampled = mean over the set's inputs of the best reward in Cl_d(x)
  (per-input closure oracle, Proposition 1(a)) with surplus_hind_sampled = R - it.
Depth rule (as in the feasibility study): depth 1 for n <= --depth1_max_n (default 16), depth 0 only above
(the depth-1 closure is too large to enumerate there); columns of the missing depth are NaN.
Exact benchmarks (R*_obs, R*_adapt, R*_hind, R_opt, best expert) are added for sets that
contain ALL order types of n <= 6 (split 'all'); a held-out subset is not comparable to them.

Best-of-N (--bestofn): per sampling spec, mean over inputs of the valid fraction, distinct
trajectories, and the unbiased pass@k (Chen et al. 2021) of an exact match to each hidden
algorithm, for k in --ks. This is the leakage / model-relative reachability check.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sortenv import algorithms as A  # noqa: E402
from sortenv.closure import closure  # noqa: E402
from sortenv.distance import dist_to_set  # noqa: E402
from sortenv.machine import replay  # noqa: E402
from sortenv.reward import COST_MODELS, PHIS  # noqa: E402

_OPT = {}


def _reward(res, model, phi):
    return PHIS[phi](COST_MODELS[model](res.comparisons, res.writes)) if res.valid else 0.0


def _score_input(job):
    """All per-input metrics for one (x, trajectory)."""
    x, ops, depth = job
    model, phi = _OPT["cost_model"], _OPT["phi"]
    x = tuple(x)
    ops = [tuple(op) for op in ops]
    res = replay(x, ops)
    rec = {"valid": res.valid, "reward": _reward(res, model, phi), "comparisons": res.comparisons,
           "writes": res.writes, "uses_buffer_moves": any(op[0] == "M" for op in ops), "length": len(ops)}
    cl = closure(x, depth)
    cl0 = closure(x, 0) if depth == 1 else cl
    rec["dist_0"] = dist_to_set(ops, list(cl0.values()))
    rec["dist_1"] = dist_to_set(ops, list(cl.values())) if depth == 1 else float("nan")
    rec["oracle_reward"] = max(_reward(replay(x, o), model, phi) for o in cl.values())
    for h, alg in A.HIDDEN.items():
        ht = A.run(alg, x)
        rec[f"match[{h}]"] = ops == ht
        rec[f"dist_to[{h}]"] = dist_to_set(ops, [ht])
    return rec


def score_set(n, inputs, trajs, depth, eps, pool):
    jobs = [(x, o, depth) for x, o in zip(inputs, trajs)]
    recs = pool.map(_score_input, jobs, chunksize=max(1, len(jobs) // (8 * (pool._processes or 1)))) if pool \
        else list(map(_score_input, jobs))
    df = pd.DataFrame(recs)
    out = {"inputs": len(df), "depth": depth, "R": df.reward.mean(), "valid": df.valid.mean(),
           "mean_comparisons": df.comparisons.mean(), "mean_writes": df.writes.mean(),
           "mean_length": df.length.mean(), "uses_buffer_moves": df.uses_buffer_moves.mean(),
           "mean_dist_0": df.dist_0.mean(), "mean_dist_1": df.dist_1.mean(),
           "in_closure_0": (df.dist_0 == 0).mean(),
           "in_closure_1": (df.dist_1 == 0).mean() if depth == 1 else float("nan"),
           "coverage_novel_valid_0": (df.valid & (df.dist_0 >= eps)).mean(),
           "coverage_novel_valid_1": (df.valid & (df.dist_1 >= eps)).mean() if depth == 1 else float("nan"),
           "R_star_hind_sampled": df.oracle_reward.mean()}
    out["surplus_hind_sampled"] = out["R"] - out["R_star_hind_sampled"]
    out["frac_beats_oracle"] = (df.reward > df.oracle_reward + 1e-12).mean()
    for h in A.HIDDEN:
        out[f"match[{h}]"] = df[f"match[{h}]"].mean()
        out[f"mean_dist_to[{h}]"] = df[f"dist_to[{h}]"].mean()
    return out


def pass_at_k(N: int, c: int, k: int) -> float:
    if N - c < k:
        return 1.0
    return 1.0 - math.comb(N - c, k) / math.comb(N, k)


def score_bestofn(run: Path, ks):
    rows = []
    res = json.loads((run / "bestofn.json").read_text())
    for key, d in res.items():
        n, N = d["n"], d["N"]
        acc = {f"pass@{k}[{h}]": [] for h in A.HIDDEN for k in ks}
        valid_frac, distinct = [], []
        for item in d["per_input"]:
            x = tuple(item["x"])
            hidden = {h: json.dumps([list(op) for op in A.run(alg, x)]) for h, alg in A.HIDDEN.items()}
            v = sum(cnt for t, cnt in item["counts"].items()
                    if replay(x, [tuple(op) for op in json.loads(t)]).valid)
            valid_frac.append(v / N)
            distinct.append(len(item["counts"]))
            for h, ht in hidden.items():
                c = item["counts"].get(ht, 0)
                for k in ks:
                    if k <= N:
                        acc[f"pass@{k}[{h}]"].append(pass_at_k(N, c, k))
        row = {"run": run.name, "spec": key, "n": n, "N": N, "tau": d["tau"], "split": d.get("split"),
               "inputs": len(d["per_input"]), "valid_fraction": float(np.mean(valid_frac)),
               "mean_distinct": float(np.mean(distinct))}
        row.update({k: float(np.mean(v)) for k, v in acc.items() if v})
        rows.append(row)
        print(run.name, key, f"valid={row['valid_fraction']:.3f} distinct={row['mean_distinct']:.1f}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", nargs="*", default=["final"])
    ap.add_argument("--cost_model", default="cmp+writes")
    ap.add_argument("--phi", default="inverse")
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--depth1_max_n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--bestofn", action="store_true")
    ap.add_argument("--ks", type=int, nargs="*", default=[1, 16, 128, 1024])
    args = ap.parse_args()
    if args.bestofn:
        rows = [r for run in args.runs for r in score_bestofn(Path(run), args.ks)]
        pd.DataFrame(rows).to_csv(args.out, index=False)
        return
    _OPT.update(cost_model=args.cost_model, phi=args.phi)
    pool = Pool(args.workers, initializer=_OPT.update, initargs=(dict(_OPT),)) if args.workers > 1 else None
    cache, rows = {}, []
    for run in args.runs:
        run = Path(run)
        for tag in args.tags:
            f = run / f"eval_{tag}.json"
            if not f.exists():
                print(f"skip {f} (missing)")
                continue
            ev = json.loads(f.read_text())
            for name, d in ev.items():
                n = d["n"]
                depth = 1 if n <= args.depth1_max_n else 0
                m = score_set(n, d["inputs"], d["trajectories"], depth, args.epsilon, pool)
                row = {"run": run.name, "tag": tag, "eval_set": name, "n": n, "split": d.get("split"),
                       "shift": d.get("shift", 0), **m}
                if d.get("split") == "all" and n <= 6 and len(d["inputs"]) == math.factorial(n):
                    from sortenv.experiments import _benchmarks
                    b = _benchmarks(n, args.cost_model, args.phi, cache)
                    row.update(b)
                    for k in ("obs", "adapt", "hind"):
                        row[f"surplus_{k}"] = m["R"] - b[f"R_star_{k}"]
                    row["gap_to_opt"] = b["R_opt"] - m["R"]
                    row["transcends"] = m["R"] > b["R_best_expert"]
                rows.append(row)
                print(run.name, tag, name, f"depth={depth} R={m['R']:.5f} valid={m['valid']:.3f} "
                      f"cov0={m['coverage_novel_valid_0']:.3f} cov1={m['coverage_novel_valid_1']:.3f} "
                      f"surplus_hind={m['surplus_hind_sampled']:+.5f}", flush=True)
                pd.DataFrame(rows).to_csv(args.out, index=False)   # incremental
    if pool:
        pool.close()
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
