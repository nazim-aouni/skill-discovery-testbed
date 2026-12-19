"""Skill-discovery metrics V, D, U, S for a decoding policy (see Transcendence/metrics.md).

A decoding policy pi_{tau,N} returns one trajectory per input: greedy (tau = 0, N = 1),
one sample at temperature tau (N = 1), or the highest-reward of N samples (external
feedback at test time). Per input x, pi(.|x) is represented by WEIGHTED TRAJECTORIES:

  * greedy:        one trajectory, weight 1
  * sampling:      a pool of M samples (distinct trajectories with counts), weight count / M
  * best-of-N:     the same pool, weights = probability that a uniformly random N-subset of the
                   pool selects that sample (order statistics; exact under random tie-breaking):
                   P(select the i-th lowest reward) = C(i-1, N-1) / C(M, N)

Metrics (averaged over test inputs; 95% bootstrap CIs over inputs for sampled test sets, exact values
for sets that contain all order types, where uncertainty is across seeds only):
  V  validity                Pr[y valid]
  D  discovery rate          1[exists y: valid, dist_d(y, x) >= eps, pi(y|x) >= delta]   (Def. 6)
  U  useful-discovery rate   Pr[y valid, novel, r(x, y) > r*_d(x)]
  S  surplus                 R(pi) - R*, R* = R*_Cl_d (= R*_hind) or R*_adapt (n <= 6, all orders)
Auxiliary: R, R*, T = R - max_i R(f_i) over the experts on the same inputs (transcendence,
Zhang et al. 2024, Def. 1).
Decisions: discovery iff D >= gamma; useful discovery iff D >= gamma and S >= margin (CI > 0).

Usage:
  python -m sortenv.discovery_metrics <run_dir> --out metrics.csv                 # eval_final.json (greedy)
  python -m sortenv.discovery_metrics <run_dir> --bestofn --N 1 4 16 64 256 1024 --out bon.csv
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import algorithms as A
from .closure import closure
from .distance import Tokenizer, yujian_bo
from .machine import replay
from .reward import COST_MODELS, PHIS


@dataclass(frozen=True)
class Settings:
    eps: float = 0.1             # novelty threshold on dist_d
    delta: float = 0.05          # use threshold: pi(y|x) >= delta
    gamma: float = 0.5           # coverage threshold for "discovery" (tabular study)
    margin: float = 0.0          # surplus margin Delta for "useful discovery"
    cost_model: str = "cmp+writes"
    phi: str = "inverse"
    depth1_max_n: int = 16       # depth 1 for n <= this, depth 0 above (closure too large)
    boot_reps: int = 10_000      # bootstrap resamples (Zhang et al. 2024 use 10k)
    seed: int = 0

    def depth(self, n: int) -> int:
        return 1 if n <= self.depth1_max_n else 0


def reward(x, ops, s: Settings) -> Tuple[bool, float]:
    res = replay(x, ops)
    if not res.valid:
        return False, 0.0
    return True, PHIS[s.phi](COST_MODELS[s.cost_model](res.comparisons, res.writes))


class ClosureView:
    """Cl_d(x) of one input: encoded trajectories, best reward r*_d(x), novelty test."""

    def __init__(self, x: Sequence[int], depth: int, s: Settings):
        self.tok = Tokenizer()
        trajs = list(closure(tuple(x), depth).values())
        self.exact = {tuple(map(tuple, t)) for t in trajs}
        self.enc = [np.asarray(self.tok.encode(t)) for t in trajs]
        self.lens = np.array([len(e) for e in self.enc])
        self.r_star = max(reward(x, t, s)[1] for t in trajs)

    def dist(self, ops) -> float:
        """dist_d(y, x) = min over Cl_d(x) of the Yujian-Bo normalized Levenshtein metric."""
        if tuple(map(tuple, ops)) in self.exact:
            return 0.0
        e = self.tok.encode(ops)
        return min((yujian_bo(e, c) for c in self.enc), default=1.0)

    def is_novel(self, ops, eps: float) -> bool:
        """dist_d(y, x) >= eps, with pruning: ed >= |len difference| bounds rho from below."""
        if tuple(map(tuple, ops)) in self.exact:
            return False
        e = self.tok.encode(ops)
        L = len(e)
        dl = np.abs(self.lens - L)
        lower = 2 * dl / np.maximum(L + self.lens + dl, 1)
        for k in np.argsort(dl):
            if lower[k] >= eps:
                break                 # every remaining trajectory is at least eps away
            if yujian_bo(e, self.enc[k]) < eps:
                return False
        return True


def selection_weights(rewards: np.ndarray, N: int, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """P(sample i is the output of best-of-N) for a pool of M samples (one entry per sample).

    Uniformly random N-subset without replacement, output = highest reward, ties broken
    uniformly at random (tied samples share their group's probability equally).
    N = 1 gives 1/M each; N = M puts all mass on the best (tied) samples.
    """
    r = np.asarray(rewards, dtype=float)
    M = len(r)
    if not 1 <= N <= M:
        raise ValueError(f"need 1 <= N <= M (N={N}, M={M})")
    order = np.argsort(r, kind="stable")
    log_den = math.lgamma(M + 1) - math.lgamma(N + 1) - math.lgamma(M - N + 1)
    w_sorted = np.zeros(M)
    for i in range(N, M + 1):                  # rank i (1 = lowest) is selected w.p. C(i-1, N-1) / C(M, N)
        w_sorted[i - 1] = math.exp(math.lgamma(i) - math.lgamma(N) - math.lgamma(i - N + 1) - log_den)
    rs = r[order]
    # tie groups share their probability equally
    start = 0
    for k in range(1, M + 1):
        if k == M or rs[k] != rs[start]:
            w_sorted[start:k] = w_sorted[start:k].mean()
            start = k
    w = np.empty(M)
    w[order] = w_sorted
    return w / w.sum()


def traj_flags(x: Sequence[int], trajs: List[list], cv: ClosureView, s: Settings) -> np.ndarray:
    """Per distinct trajectory: (valid, reward, novel); novelty is only checked for valid ones."""
    out = np.zeros((len(trajs), 3))
    for k, ops in enumerate(trajs):
        valid, r = reward(x, ops, s)
        out[k] = (valid, r, valid and cv.is_novel(ops, s.eps))
    return out


def metrics_from_flags(flags: np.ndarray, weights: np.ndarray, r_star: float, s: Settings) -> dict:
    """V_x, D_x, U_x, R_x of a policy putting probability weights[k] on trajectory k."""
    w = np.asarray(weights, dtype=float)
    valid, r, novel = flags[:, 0] > 0, flags[:, 1], flags[:, 2] > 0
    useful = valid & novel & (r > r_star + 1e-12)
    return {"V": float(w[valid].sum()), "D": float(((valid & novel) & (w >= s.delta)).any()),
            "U": float(w[useful].sum()), "R": float((w * r).sum()), "r_star": r_star}


def expert_rewards(x: Sequence[int], s: Settings) -> dict:
    return {e: reward(x, A.run(alg, tuple(x)), s)[1] for e, alg in A.EXPERTS.items()}


def input_metrics(x: Sequence[int], trajs: List[list], weights: np.ndarray, s: Settings,
                  cv: Optional[ClosureView] = None) -> dict:
    """V_x, D_x, U_x, R_x, r*_d(x) for one input; trajs are DISTINCT trajectories with pi(y|x) = weights."""
    cv = cv or ClosureView(x, s.depth(len(x)), s)
    rec = metrics_from_flags(traj_flags(x, trajs, cv, s), weights, cv.r_star, s)
    rec["expert_rewards"] = expert_rewards(x, s)
    return rec


def bootstrap(values: np.ndarray, reps: int, rng: np.random.Generator) -> Tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (math.nan,) * 3
    means = np.empty(reps)
    for b in range(0, reps, 1000):                      # chunked to bound memory
        k = min(1000, reps - b)
        means[b:b + k] = v[rng.integers(0, len(v), size=(k, len(v)))].mean(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(v.mean()), float(lo), float(hi)


def aggregate(per_input: List[dict], n: int, s: Settings, benchmark: str = "auto",
              all_orders: bool = False) -> dict:
    """Set-level V, D, U, S with 95% bootstrap CIs and the decisions.

    benchmark: 'closure' -> R* = R*_Cl_d = mean r*_d(x) (hindsight; use with test-time feedback);
               'adapt'   -> R* = R*_adapt (exact, needs n <= 6 and all order types);
               'auto'    -> 'adapt' when available, else 'closure' (a conservative stand-in,
                            since R*_adapt <= R*_Cl_d).
    """
    rng = np.random.default_rng(s.seed)
    get = lambda k: np.array([p[k] for p in per_input])
    R, rstar = get("R"), get("r_star")
    use_adapt = benchmark == "adapt" or (benchmark == "auto" and all_orders and n <= 6)
    if use_adapt:
        if not (all_orders and n <= 6):
            raise ValueError("R*_adapt is exact only over all order types with n <= 6")
        from .adaptive import adaptive_benchmark
        r_bench = adaptive_benchmark(n, s.depth(n), s.cost_model, s.phi)
        S_x, bench = R - r_bench, "R*_adapt"
    else:
        S_x, bench = R - rstar, "R*_Cl_d"
    out = {"n": n, "inputs": len(per_input), "depth": s.depth(n), "benchmark": bench}
    for name, vals in (("V", get("V")), ("D", get("D")), ("U", get("U")), ("S", S_x)):
        if all_orders:     # the set is the whole population: exact value, uncertainty only across seeds
            m = lo = hi = float(np.mean(vals))
        else:              # sampled inputs: 95% bootstrap CI over inputs
            m, lo, hi = bootstrap(vals, s.boot_reps, rng)
        out.update({name: m, f"{name}_lo": lo, f"{name}_hi": hi})
    out["R"] = float(R.mean())
    out["R_star"] = float(R.mean() - S_x.mean())
    experts = per_input[0]["expert_rewards"]
    out["best_expert"] = max(experts, key=lambda e: np.mean([p["expert_rewards"][e] for p in per_input]))
    out["T"] = float(R.mean() - np.mean([p["expert_rewards"][out["best_expert"]] for p in per_input]))
    out["discovery"] = bool(out["D"] >= s.gamma)
    out["useful_discovery"] = bool(out["discovery"] and out["S"] >= s.margin and out["S_lo"] > 0)
    return out


_S = {}


def _init(s):
    _S["s"] = s


def _job_greedy(item):
    x, ops = item
    s = _S["s"]
    return input_metrics(x, [[tuple(op) for op in ops]], np.array([1.0]), s)


def _job_pool(item):
    x, counts, Ns = item
    s = _S["s"]
    keys = list(counts)
    trajs = [[tuple(op) for op in json.loads(k)] for k in keys]
    cnt = np.array([counts[k] for k in keys])
    M = int(cnt.sum())
    cv = ClosureView(x, s.depth(len(x)), s)
    flags = traj_flags(x, trajs, cv, s)                       # validity / reward / novelty computed once
    sample_idx = np.repeat(np.arange(len(keys)), cnt)        # one entry per sample
    er = expert_rewards(x, s)
    out = {}
    for N in Ns:
        if N > M:
            continue
        ws = selection_weights(flags[sample_idx, 1], N)
        w = np.bincount(sample_idx, weights=ws, minlength=len(keys))
        out[N] = {**metrics_from_flags(flags, w, cv.r_star, s), "expert_rewards": er}
    return out


def score_eval(path: Path, s: Settings, benchmark: str, workers: int) -> List[dict]:
    """Greedy outputs (eval_<tag>.json of sd_neural.py): the tau = 0, N = 1 point."""
    ev = json.loads(Path(path).read_text())
    rows = []
    with Pool(workers, _init, (s,)) if workers > 1 else _Serial(s) as pool:
        for name, d in ev.items():
            n = d["n"]
            per = pool.map(_job_greedy, list(zip(d["inputs"], d["trajectories"])))
            all_orders = d.get("split") == "all" and len(d["inputs"]) == math.factorial(n)
            row = {"set": name, "split": d.get("split"), "tau": 0.0, "N": 1,
                   **aggregate(per, n, s, benchmark, all_orders)}
            rows.append(row)
            print(_fmt(row), flush=True)
    return rows


def score_bestofn(path: Path, Ns: Sequence[int], s: Settings, benchmark: str, workers: int) -> List[dict]:
    """Sample pools (bestofn.json of sd_neural.py): N = 1 is temperature sampling, N > 1 best-of-N."""
    res = json.loads(Path(path).read_text())
    rows = []
    with Pool(workers, _init, (s,)) if workers > 1 else _Serial(s) as pool:
        for key, d in res.items():
            n = d["n"]
            per = pool.map(_job_pool, [(it["x"], it["counts"], list(Ns)) for it in d["per_input"]])
            all_orders = d.get("split") == "all" and len(per) == math.factorial(n)
            for N in Ns:
                recs = [p[N] for p in per if N in p]
                if not recs:
                    continue
                bm = benchmark if benchmark != "auto" else ("closure" if N > 1 else "auto")
                row = {"set": key, "split": d.get("split"), "tau": d["tau"], "N": N,
                       **aggregate(recs, n, s, bm, all_orders)}
                rows.append(row)
                print(_fmt(row), flush=True)
    return rows


class _Serial:
    def __init__(self, s):
        _init(s)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, items):
        return [f(i) for i in items]


def _fmt(r):
    return (f"{r['set']} tau={r['tau']} N={r['N']} n={r['n']}: V={r['V']:.3f} D={r['D']:.3f} U={r['U']:.3f} "
            f"S={r['S']:+.5f} [{r['S_lo']:+.5f},{r['S_hi']:+.5f}] vs {r['benchmark']} T={r['T']:+.5f} "
            f"discovery={r['discovery']} useful={r['useful_discovery']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="final", help="greedy evaluation file eval_<tag>.json")
    ap.add_argument("--bestofn", action="store_true", help="score bestofn.json sample pools instead")
    ap.add_argument("--N", type=int, nargs="*", default=[1, 4, 16, 64, 256, 1024])
    ap.add_argument("--benchmark", choices=["auto", "closure", "adapt"], default="auto",
                    help="auto: R*_adapt if exact (n<=6, all orders, no feedback), else R*_Cl_d; best-of-N "
                         "with N>1 always uses R*_Cl_d (hindsight selection vs hindsight oracle)")
    ap.add_argument("--workers", type=int, default=1)
    for f, v in asdict(Settings()).items():
        ap.add_argument(f"--{f}", type=type(v), default=v)
    a = ap.parse_args()
    s = Settings(**{f: getattr(a, f) for f in asdict(Settings())})
    import pandas as pd
    rows = []
    for run in a.runs:
        run = Path(run)
        part = (score_bestofn(run / "bestofn.json", a.N, s, a.benchmark, a.workers) if a.bestofn
                else score_eval(run / f"eval_{a.tag}.json", s, a.benchmark, a.workers))
        rows += [{"run": run.name, **r} for r in part]
        pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
