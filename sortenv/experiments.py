"""Experiment definitions (no learner involved).

Each function takes a config dict and an output directory layout, writes raw
per-input results (CSV), a machine-readable summary (JSON) and returns the
summary. Report generation lives in scripts/run.py.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import pandas as pd

from . import algorithms as A
from .closure import closure, seq
from .data import random_inputs
from .distance import dist_to_set
from .metrics import bootstrap_ci, compare_to_closure, stats


def _rng(cfg: dict, n: int) -> np.random.Generator:
    return np.random.default_rng([int(cfg["seed"]), int(n)])


def closure_controls(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    """Closure construction, composition-only control, admission of hidden algorithms."""
    rows, size_rows = [], []
    ctrl = cfg["control"]
    first, second = A.EXPERTS[ctrl["first"]], A.EXPERTS[ctrl["second"]]
    for n in cfg["n_values"]:
        xs = random_inputs(n, cfg["num_inputs"], _rng(cfg, n))
        t0 = time.time()
        for xi, x in enumerate(xs):
            cls = {d: closure(x, d) for d in cfg["depths"]}
            for d, cl in cls.items():
                st = [stats(x, ops) for ops in cl.values()]
                size_rows.append({"n": n, "x_index": xi, "depth": d, "closure_size": len(cl),
                                  "closure_valid": sum(s.valid for s in st)})
            t_first = len(A.run(first, x))
            hybrid = seq(first, second, int(round(ctrl["switch_fraction"] * t_first)), x)
            behaviours = {"control_hybrid": hybrid}
            behaviours.update({h: A.run(A.HIDDEN[h], x) for h in cfg["hidden"]})
            for name, ops in behaviours.items():
                row = {"n": n, "x_index": xi, "behaviour": name, "valid": stats(x, ops).valid}
                for d, cl in cls.items():
                    row[f"dist_{d}"] = dist_to_set(ops, list(cl.values()))
                rows.append(row)
        log(f"closure_controls n={n}: {len(xs)} inputs in {time.time() - t0:.1f}s")
    return {"per_input": pd.DataFrame(rows), "closure_sizes": pd.DataFrame(size_rows)}


def summarize_closure_controls(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    df, sizes = tables["per_input"], tables["closure_sizes"]
    out: dict = {"closure_sizes": {}, "behaviours": {}}
    for (n, d), g in sizes.groupby(["n", "depth"]):
        out["closure_sizes"][f"n={n},d={d}"] = {
            "mean_size": float(g.closure_size.mean()), "max_size": int(g.closure_size.max()),
            "mean_valid_fraction": float((g.closure_valid / g.closure_size).mean())}
    for (name, n), g in df.groupby(["behaviour", "n"]):
        entry = {"valid_fraction": float(g.valid.mean())}
        for d in cfg["depths"]:
            col = g[f"dist_{d}"]
            entry[f"dist_{d}"] = {"mean": float(col.mean()), "min": float(col.min()),
                                  "q10": float(col.quantile(0.1)), "max": float(col.max())}
            entry[f"admission_{d}"] = {str(e): float((col >= e).mean()) for e in cfg["epsilon_grid"]}
            entry[f"in_closure_{d}"] = float((col == 0.0).mean())
        out["behaviours"].setdefault(name, {})[f"n={n}"] = entry
    return out


def feasibility(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    """Delta_max of each hidden algorithm against the closure oracle, per cost model."""
    rows = []
    for n in cfg["n_values"]:
        xs = random_inputs(n, cfg["num_inputs"], _rng(cfg, n))
        t0 = time.time()
        depths = [d for d in cfg["depths"] if n <= cfg.get("max_n_depth1", 10 ** 9) or d == 0]
        for xi, x in enumerate(xs):
            expert_stats = {e: stats(x, A.run(alg, x)) for e, alg in A.EXPERTS.items()}
            for d in depths:
                cl = closure(x, d)
                cst = [stats(x, ops) for ops in cl.values()]
                for h in cfg["hidden"]:
                    rec = compare_to_closure(x, A.run(A.HIDDEN[h], x), cl, d, cfg["cost_models"],
                                             cfg["phi"], closure_stats=cst)
                    row = {"x_index": xi, "behaviour": h, **rec.flat()}
                    for e, s in expert_stats.items():
                        for model in cfg["cost_models"]:
                            row[f"expert_cost[{e}][{model}]"] = s.cost(model)
                            row[f"expert_reward[{e}][{model}]"] = s.reward(model, cfg["phi"])
                    rows.append(row)
        log(f"feasibility n={n}: {len(xs)} inputs, depths {depths}, {time.time() - t0:.1f}s")
    return {"per_input": pd.DataFrame(rows)}


def summarize_feasibility(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    df = tables["per_input"]
    rng = np.random.default_rng(int(cfg["seed"]) + 999)
    out: list = []
    for (h, n, d), g in df.groupby(["behaviour", "n", "depth"]):
        for model in cfg["cost_models"]:
            s_r, b_r = g[f"sigma_reward[{model}]"], g[f"best_closure_reward[{model}]"]
            s_c, b_c = g[f"sigma_cost[{model}]"], g[f"best_closure_cost[{model}]"]
            gain = (s_r - b_r).clip(lower=0)
            dmax, lo, hi = bootstrap_ci(gain.values, rng)
            rstar = float(b_r.mean())
            best_single = max(float(g[f"expert_reward[{e}][{model}]"].mean()) for e in A.EXPERTS)
            out.append({
                "behaviour": h, "n": int(n), "depth": int(d), "cost_model": model,
                "num_inputs": int(len(g)),
                "p_beats_oracle": float((s_c < b_c).mean()),
                "delta_max": dmax, "delta_max_ci95": [lo, hi],
                "rel_cost_gain": float((b_c - s_c).clip(lower=0).mean() / b_c.mean()),
                "mean_sigma_cost": float(s_c.mean()), "mean_oracle_cost": float(b_c.mean()),
                "R_star": rstar, "R_sigma": float(s_r.mean()),
                "best_single_expert_R": best_single,
                "oracle_minus_best_expert": rstar - best_single,
                "mean_dist": float(g["dist"].mean()),
            })
    return {"rows": out}


def values_visible_exploit(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    """Can the proposed reward be gamed when the learner sees x?"""
    rows = []
    for n in cfg["n_values"]:
        xs = random_inputs(n, cfg["num_inputs"], _rng(cfg, n))
        d = 1 if n <= cfg["max_n_depth1"] else 0
        for xi, x in enumerate(xs):
            cl = closure(x, d)
            rec = compare_to_closure(x, A.run(A.verify_and_permute, x), cl, d, cfg["cost_models"], cfg["phi"])
            rows.append({"x_index": xi, "behaviour": "verify_and_permute", **rec.flat()})
        log(f"values_visible_exploit n={n}: depth {d}")
    return {"per_input": pd.DataFrame(rows)}


def summarize_exploit(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    import math
    df = tables["per_input"]
    out = []
    for (n, d), g in df.groupby(["n", "depth"]):
        for model in cfg["cost_models"]:
            s_c, b_c = g[f"sigma_cost[{model}]"], g[f"best_closure_cost[{model}]"]
            s_r, b_r = g[f"sigma_reward[{model}]"], g[f"best_closure_reward[{model}]"]
            out.append({"n": int(n), "depth": int(d), "cost_model": model,
                        "valid_fraction": float(g.sigma_valid.mean()),
                        "p_beats_oracle": float((s_c < b_c).mean()),
                        "delta_max": float((s_r - b_r).clip(lower=0).mean()),
                        "mean_sigma_cost": float(s_c.mean()), "mean_oracle_cost": float(b_c.mean()),
                        "mean_dist": float(g["dist"].mean()),
                        "log2_n_factorial": math.log2(math.factorial(int(n)))})
    return {"rows": out}


REGISTRY = {
    "closure_controls": (closure_controls, summarize_closure_controls),
    "feasibility": (feasibility, summarize_feasibility),
    "values_visible_exploit": (values_visible_exploit, summarize_exploit),
}


def exact_ceiling(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    """Exact benchmarks over all order types (D14, D15) and the optimal-policy ceiling (T1)."""
    from .exact import evaluate, named_behaviours, rewards
    from .optimal import OptimalPolicyDP
    rows, beh_rows = [], []
    for n in cfg["n_values"]:
        t0 = time.time()
        closure_beh = named_behaviours(n, 1)
        depth0 = set(A.EXPERTS)
        hidden = {h: (lambda alg: (lambda x: A.run(alg, x)))(A.HIDDEN[h]) for h in cfg["hidden"]}
        names_c, v_c, c_c, w_c = evaluate(closure_beh, n)
        names_h, v_h, c_h, w_h = evaluate(hidden, n)
        dp = OptimalPolicyDP(n)
        min_cmp = dp.min_mean_comparisons()
        log(f"exact_ceiling n={n}: evaluated {len(names_c)} closure behaviours, min mean cmp {min_cmp:.4f}")
        for model in cfg["cost_models"]:
            r_c = rewards(v_c, c_c, w_c, model, cfg["phi"])
            r_h = rewards(v_h, c_h, w_h, model, cfg["phi"])
            r_opt = dp.optimal_reward(model, cfg["phi"])
            d0_idx = [i for i, nm in enumerate(names_c) if nm in depth0]
            for d, idx in ((0, d0_idx), (1, list(range(len(names_c))))):
                sub = r_c[idx]
                means = sub.mean(axis=1)
                best = int(np.argmax(means))
                r_hind = float(sub.max(axis=0).mean())
                r_obs = float(means[best])
                from .adaptive import adaptive_benchmark
                row = {"n": n, "cost_model": model, "depth": d, "num_behaviours": len(idx),
                       "R_star_adapt": adaptive_benchmark(n, d, model, cfg["phi"]),
                       "R_star_hind": r_hind, "R_star_obs": r_obs,
                       "R_star_obs_behaviour": names_c[idx[best]],
                       "best_expert": max(depth0, key=lambda e: r_c[names_c.index(e)].mean()),
                       "R_best_expert": float(max(r_c[names_c.index(e)].mean() for e in depth0)),
                       "R_opt": r_opt, "min_mean_comparisons": min_cmp,
                       "ceiling_surplus_obs": r_opt - r_obs, "ceiling_surplus_hind": r_opt - r_hind}
                for hi, h in enumerate(names_h):
                    row[f"R[{h}]"] = float(r_h[hi].mean())
                    row[f"surplus_obs[{h}]"] = float(r_h[hi].mean()) - r_obs
                    row[f"surplus_hind[{h}]"] = float(r_h[hi].mean()) - r_hind
                    row[f"delta_max_hind[{h}]"] = float(np.clip(r_h[hi] - sub.max(axis=0), 0, None).mean())
                rows.append(row)
            for i, nm in enumerate(names_c + names_h):
                rr = r_c[i] if i < len(names_c) else r_h[i - len(names_c)]
                vv = v_c[i] if i < len(names_c) else v_h[i - len(names_c)]
                beh_rows.append({"n": n, "cost_model": model, "behaviour": nm, "R": float(rr.mean()),
                                 "valid_fraction": float(vv.mean()),
                                 "kind": "expert" if nm in depth0 else ("hidden" if nm in hidden else "composition")})
        log(f"exact_ceiling n={n}: done in {time.time() - t0:.1f}s")
    return {"benchmarks": pd.DataFrame(rows), "behaviours": pd.DataFrame(beh_rows)}


def summarize_exact(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    return {"rows": tables["benchmarks"].to_dict(orient="records")}


REGISTRY["exact_ceiling"] = (exact_ceiling, summarize_exact)


def _benchmarks(n: int, model: str, phi: str, cache: dict) -> dict:
    key = (n, model, phi)
    if key not in cache:
        from .exact import evaluate, named_behaviours, rewards
        from .optimal import OptimalPolicyDP
        names, v, c, w = evaluate(named_behaviours(n, 1), n)
        r = rewards(v, c, w, model, phi)
        d0 = [i for i, nm in enumerate(names) if nm in A.EXPERTS]
        cache[key] = {
            "R_star_obs": float(r.mean(axis=1).max()), "R_star_hind": float(r.max(axis=0).mean()),
            "R_star_hind_d0": float(r[d0].max(axis=0).mean()),
            "R_best_expert": float(r[d0].mean(axis=1).max()),
            "R_opt": OptimalPolicyDP(n).optimal_reward(model, phi)}
        from .adaptive import adaptive_benchmark
        cache[key]["R_star_adapt"] = adaptive_benchmark(n, 1, model, phi)
    return cache[key]


def evaluate_policy_trajectories(n: int, trajs: Dict[tuple, list], model: str, phi: str,
                                 eps: float, ref_logprob=None) -> dict:
    """Metrics of a deterministic (greedy) policy over all order types."""
    from .reward import COST_MODELS as CM, PHIS as PH
    hidden_traj = {h: {x: A.run(A.HIDDEN[h], x) for x in trajs} for h in A.HIDDEN}
    recs = []
    for x, ops in trajs.items():
        res = replay_ = __import__("sortenv.machine", fromlist=["replay"]).replay(x, ops)
        r = PH[phi](CM[model](res.comparisons, res.writes)) if res.valid else 0.0
        cl0, cl1 = closure(x, 0), closure(x, 1)
        rec = {"valid": res.valid, "reward": r, "comparisons": res.comparisons, "writes": res.writes,
               "dist_0": dist_to_set(ops, list(cl0.values())), "dist_1": dist_to_set(ops, list(cl1.values())),
               "uses_buffer_moves": any(op[0] == "M" for op in ops)}
        for h, ht in hidden_traj.items():
            rec[f"match[{h}]"] = ops == ht[x]
            rec[f"dist_to[{h}]"] = dist_to_set(ops, [ht[x]])
        if ref_logprob is not None:
            rec["ref_log10prob"] = ref_logprob(x, ops) / np.log(10)
        recs.append(rec)
    df = pd.DataFrame(recs)
    out = {"R": float(df.reward.mean()), "valid": float(df.valid.mean()),
           "mean_comparisons": float(df.comparisons.mean()), "mean_writes": float(df.writes.mean()),
           "mean_dist_0": float(df.dist_0.mean()), "mean_dist_1": float(df.dist_1.mean()),
           "in_closure_1": float((df.dist_1 == 0).mean()),
           "coverage_novel_valid_1": float((df.valid & (df.dist_1 >= eps)).mean()),
           "coverage_novel_valid_0": float((df.valid & (df.dist_0 >= eps)).mean()),
           "uses_buffer_moves": float(df.uses_buffer_moves.mean())}
    for h in A.HIDDEN:
        out[f"match[{h}]"] = float(df[f"match[{h}]"].mean())
        out[f"mean_dist_to[{h}]"] = float(df[f"dist_to[{h}]"].mean())
    if ref_logprob is not None:
        out["median_ref_log10prob"] = float(df.ref_log10prob.median())
        out["frac_ref_prob_ge_1e-3"] = float((df.ref_log10prob >= -3).mean())
    return out


def tabular_rl(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    from . import tabular_rl as T
    rows, curves, bench_cache = [], [], {}
    model, phi, eps, gamma = cfg["cost_model"], cfg["phi"], cfg["epsilon"], cfg["gamma"]
    for run in cfg["runs"]:
        n = run["n"]
        bench = _benchmarks(n, model, phi, bench_cache)
        space = T.ActionSpace(n)
        experts = run.get("experts", list(A.EXPERTS))
        state = run.get("state", "history")
        counts = T.imitation_counts(n, experts, state)
        for seed in run["seeds"]:
            t0 = time.time()
            rng = np.random.default_rng([int(cfg["seed"]), n, int(seed)])
            lam = run.get("smoothing", cfg["smoothing"])
            pol = T.TabularPolicy(space, counts, lam, run["init"], state)
            ref = T.TabularPolicy(space, counts, lam, "imitation", state)
            target = None
            if run.get("target") == "composition_control":
                perms = [tuple(p) for p in __import__("itertools").permutations(range(1, n + 1))]
                m_fix = int(round(np.mean([len(A.run(A.bubble, p)) for p in perms]) / 2))
                tgt = {p: seq(A.bubble, A.insertion, m_fix, p) for p in perms}
                target = lambda x, ops: 1.0 if ops == tgt[x] else 0.0
            hist = [] if run["episodes"] == 0 else T.train(pol, n, run["episodes"], run["tau"], run["beta"], cfg["lr"], model, phi,
                           cfg["t_max"][n], rng, target_reward=target, log_every=cfg["log_every"])
            for hh in hist:
                curves.append({"run": run["name"], "seed": seed, **hh})
            trajs = T.greedy_trajectories(pol, n, cfg["t_max"][n])

            def ref_lp(x, ops, ref=ref, n=n):
                lp, m = 0.0, __import__("sortenv.machine", fromlist=["Machine"]).Machine(x)
                for t in range(len(ops) + 1):
                    h = ref.key(ops[:t])
                    mask = space.legal(np.array([c is not None for c in m.cells]))
                    a = T.op_to_action(ops[t]) if t < len(ops) else T.STOP
                    z = ref.ref_logprobs(h, mask)
                    lp += float(z[space.index[a]])
                    if t < len(ops):
                        k, i, j = a
                        (m.less if k == "C" else m.swap if k == "S" else m.move)(i, j)
                return lp

            ev = evaluate_policy_trajectories(n, trajs, model, phi, eps, ref_lp)
            row = {"run": run["name"], "n": n, "seed": seed, "init": run["init"], "tau": run["tau"],
                   "smoothing": lam, "state": state,
                   "beta": run["beta"], "episodes": run["episodes"], "experts": "+".join(experts),
                   "target": run.get("target", "task"), **bench, **ev,
                   "surplus_obs": ev["R"] - bench["R_star_obs"], "surplus_hind": ev["R"] - bench["R_star_hind"],
                   "surplus_adapt": ev["R"] - bench["R_star_adapt"],
                   "gap_to_opt": bench["R_opt"] - ev["R"], "transcends": ev["R"] > bench["R_best_expert"],
                   "table_size": len(pol.theta), "seconds": round(time.time() - t0, 1)}
            row["discovery_1"] = ev["coverage_novel_valid_1"] >= gamma
            row["useful_obs_1"] = row["discovery_1"] and row["surplus_obs"] > 0
            row["useful_hind_1"] = row["discovery_1"] and row["surplus_hind"] > 0
            row["useful_adapt_1"] = row["discovery_1"] and row["surplus_adapt"] > 0
            if run.get("target") == "composition_control":
                row["ctrl_match"] = float(np.mean([trajs[x] == tgt[x] for x in trajs]))
                row["ctrl_match_in_closure_1"] = float(np.mean(
                    [trajs[x] in closure(x, 1).values() for x in trajs if trajs[x] == tgt[x]] or [float("nan")]))
            rows.append(row)
            if cfg.get("_out_dir"):  # incremental save (D19)
                pd.DataFrame(rows).to_csv(Path(cfg["_out_dir"]) / "results" / "runs_partial.csv", index=False)
            del pol, ref
            log(f"{run['name']} seed {seed}: R={ev['R']:.5f} obs={bench['R_star_obs']:.5f} "
                f"opt={bench['R_opt']:.5f} cov1={ev['coverage_novel_valid_1']:.2f} "
                f"valid={ev['valid']:.2f} ({row['seconds']}s)")
    return {"runs": pd.DataFrame(rows), "curves": pd.DataFrame(curves)}


def summarize_tabular(tables: Dict[str, pd.DataFrame], cfg: dict) -> dict:
    df = tables["runs"]
    num = ["R", "valid", "surplus_obs", "surplus_adapt", "surplus_hind", "gap_to_opt", "coverage_novel_valid_1",
           "in_closure_1", "mean_dist_1", "uses_buffer_moves", "match[quick_lomuto]"]
    agg = df.groupby("run")[num].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    flags = df.groupby("run")[["discovery_1", "useful_obs_1", "useful_adapt_1", "useful_hind_1", "transcends"]].sum()
    out = agg.join(flags).reset_index()
    return {"rows": out.to_dict(orient="records")}


REGISTRY["tabular_rl"] = (tabular_rl, summarize_tabular)


def characterize(cfg: dict, log: Callable[[str], None]) -> Dict[str, pd.DataFrame]:
    """Re-train given tabular configurations (deterministic seeds, identical to the confirmatory tabular study)
    and save the greedy trajectories with per-input statistics."""
    import itertools
    import json
    from . import tabular_rl as T
    rows = []
    for run in cfg["runs"]:
        n, seed = run["n"], run["seed"]
        space = T.ActionSpace(n)
        counts = T.imitation_counts(n, list(A.EXPERTS), run["state"])
        rng = np.random.default_rng([int(cfg["seed"]), n, int(seed)])
        pol = T.TabularPolicy(space, counts, cfg["smoothing"], "imitation", run["state"])
        T.train(pol, n, run["episodes"], run["tau"], run["beta"], cfg["lr"], cfg["cost_model"], cfg["phi"],
                cfg["t_max"][n], rng)
        trajs = T.greedy_trajectories(pol, n, cfg["t_max"][n])
        if cfg.get("_out_dir"):
            (Path(cfg["_out_dir"]) / "results" / f"trajectories_{run['name']}.json").write_text(
                json.dumps({" ".join(map(str, x)): [list(op) for op in o] for x, o in trajs.items()}))
        for x, ops in trajs.items():
            res = __import__("sortenv.machine", fromlist=["replay"]).replay(x, ops)
            cl1 = closure(x, 1)
            best = min((s for s in (stats(x, t) for t in cl1.values()) if s.valid),
                       key=lambda s: s.comparisons + s.writes)
            row = {"run": run["name"], "n": n, "x": " ".join(map(str, x)), "valid": res.valid,
                   "comparisons": res.comparisons, "writes": res.writes,
                   "dist_1": dist_to_set(ops, list(cl1.values())),
                   "best_closure_cost": best.comparisons + best.writes,
                   "uses_buffer": any(op[0] == "M" for op in ops)}
            for e, alg in A.ALL_ALGORITHMS.items():
                s = stats(x, A.run(alg, x))
                row[f"cmp[{e}]"], row[f"writes[{e}]"] = s.comparisons, s.writes
                row[f"match[{e}]"] = ops == A.run(alg, x)
            rows.append(row)
        log(f"{run['name']}: characterized {len(trajs)} inputs")
    return {"per_input": pd.DataFrame(rows)}


def summarize_characterize(tables, cfg):
    df = tables["per_input"]
    out = []
    for run, g in df.groupby("run"):
        e = {"run": run, "valid": float(g.valid.mean()), "mean_comparisons": float(g.comparisons.mean()),
             "mean_writes": float(g.writes.mean()), "novel_valid_cov1": float((g.valid & (g.dist_1 >= 0.1)).mean()),
             "uses_buffer": float(g.uses_buffer.mean()),
             "frac_cheaper_than_best_closure": float((g.valid & (g.comparisons + g.writes < g.best_closure_cost)).mean())}
        for alg in A.ALL_ALGORITHMS:
            e[f"mean_cmp[{alg}]"] = float(g[f"cmp[{alg}]"].mean())
            e[f"mean_writes[{alg}]"] = float(g[f"writes[{alg}]"].mean())
            e[f"match[{alg}]"] = float(g[f"match[{alg}]"].mean())
        out.append(e)
    return {"rows": out}


REGISTRY["characterize"] = (characterize, summarize_characterize)
