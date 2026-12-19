"""Analysis of the confirmatory tabular study Tabular (preregistered rule).

Usage: python scripts/analyze_tabular_results.py
Reads the latest tabular_rl_n4/tabular_rl_n5_rerun/tabular_rl_composition runs, applies the decision rule of
the study decision rule, writes analysis/tabular_summary.csv, analysis/tabular_tables.md
and analysis/tabular_rewards.png into the tabular_rl_n4 run directory, and prints the tables.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

EXP = Path(__file__).resolve().parents[1] / "experiments"


def latest(prefix):
    runs = sorted([*EXP.glob(f"{prefix}__*"), *([EXP / prefix] if (EXP / prefix).is_dir() else [])])
    return runs[-1] if runs else None


def boot_ci(v, reps=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) == 1:
        return v[0], v[0], v[0]
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (reps, len(v)))].mean(1)
    return v.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975)


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main():
    frames = []
    for tag in ("tabular_rl_n4", "tabular_rl_n5_rerun", "tabular_rl_n5_history_tau2", "tabular_rl_n5_knowledge_beta", "tabular_rl_n5_knowledge_seeds"):
        d = latest(tag)
        if d is None:
            continue
        for fn in ("runs.csv", "runs_partial.csv"):  # tabular_rl_n5_rerun was stopped by design
            if (d / "results" / fn).exists():
                frames.append(pd.read_csv(d / "results" / fn))
                break
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["run", "seed"], keep="last")
    df["primary"] = (df.coverage_novel_valid_1 >= 0.5) & (df.surplus_adapt > 0)
    rows = []
    for (run, n), g in df.groupby(["run", "n"], sort=False):
        m, lo, hi = boot_ci(g.surplus_adapt.values)
        k = int(g.primary.sum())
        rows.append({
            "config": run, "n": n, "state": g.state.iloc[0], "tau": g.tau.iloc[0], "beta": g.beta.iloc[0],
            "episodes": int(g.episodes.iloc[0]), "seeds": len(g),
            "R_mean": round(g.R.mean(), 5), "R_min": round(g.R.min(), 5), "R_max": round(g.R.max(), 5),
            "valid": round(g.valid.mean(), 3),
            "novel_valid_cov1": round(g.coverage_novel_valid_1.mean(), 3),
            "in_closure_1": round(g.in_closure_1.mean(), 3),
            "surplus_adapt_mean": round(m, 5), "surplus_adapt_ci95": f"[{lo:.5f}, {hi:.5f}]",
            "surplus_hind_mean": round(g.surplus_hind.mean(), 5),
            "gap_to_opt_mean": round(g.gap_to_opt.mean(), 5),
            "transcends": f"{int(g.transcends.sum())}/{len(g)}",
            "primary_seeds": f"{k}/{len(g)}",
            "useful_discovery": (k >= 4 and lo > 0) if len(g) >= 5 else "n/a (1 seed)",
            "match_lomuto": round(g["match[quick_lomuto]"].mean(), 3),
            "buffer_moves": round(g.uses_buffer_moves.mean(), 3),
            "ref_prob_ge_1e-3": round(g["frac_ref_prob_ge_1e-3"].mean(), 3),
        })
    summ = pd.DataFrame(rows)
    out_dir = latest("tabular_rl_n4") / "analysis"
    summ.to_csv(out_dir / "tabular_summary.csv", index=False)
    bench = df.groupby("n")[["R_best_expert", "R_star_obs", "R_star_adapt", "R_star_hind", "R_opt"]].first()
    text = "## Tabular benchmarks\n\n" + md(bench.reset_index().round(5)) + "\n\n## Tabular configurations\n\n"
    cols = ["config", "seeds", "R_mean", "valid", "novel_valid_cov1", "in_closure_1", "surplus_adapt_mean",
            "surplus_adapt_ci95", "surplus_hind_mean", "gap_to_opt_mean", "transcends", "primary_seeds",
            "useful_discovery", "ref_prob_ge_1e-3"]
    text += md(summ[cols]) + "\n"
    c = latest("tabular_rl_composition")
    if c is not None and (c / "results" / "runs.csv").exists():
        cc = pd.read_csv(c / "results" / "runs.csv")
        text += "\n## tabular_rl_composition composition-only control\n\n" + md(cc[["run", "seed", "ctrl_match",
                                                                     "ctrl_match_in_closure_1", "in_closure_1",
                                                                     "mean_dist_1"]].round(3)) + "\n"
    (out_dir / "tabular_tables.md").write_text(text)
    print(text)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, n in zip(axes, sorted(df.n.unique())):
        g = df[df.n == n]
        b = bench.loc[n]
        configs = list(dict.fromkeys(g.run))
        for i, cfg in enumerate(configs):
            v = g[g.run == cfg].R.values
            ax.scatter(np.full(len(v), i), v, s=14, color="#4C72B0" if "history" in cfg else "#DD8452", zorder=3)
        styles = [("R_best_expert", "best expert", ":"), ("R_star_adapt", "R*_adapt", "-"),
                  ("R_star_hind", "R*_hind", "--"), ("R_opt", "R_opt", "-.")]
        for key, lab, ls in styles:
            ax.axhline(b[key], linestyle=ls, color="gray", linewidth=1)
            ax.text(len(configs) - 0.5, b[key], lab, fontsize=7, va="bottom", ha="right")
        ax.set_xticks(range(len(configs)))
        ax.set_xticklabels([c.replace(f"n{n}_", "").replace("_rl", "") for c in configs], rotation=60,
                           ha="right", fontsize=7)
        ax.set_title(f"n = {n} (blue: history-indexed, orange: knowledge-indexed)", fontsize=9)
        ax.set_ylabel("exact expected reward (greedy policy)")
    fig.tight_layout()
    fig.savefig(out_dir / "tabular_rewards.png", dpi=150)
    fig.savefig(out_dir / "tabular_rewards.pdf")


if __name__ == "__main__":
    main()
