"""Tables and figures for the Phase-1 pilots (closure controls, feasibility and values-visible controls).

Usage: python scripts/analyze_sorting_controls.py
Reads the latest run of each experiment, writes markdown tables and PNG
figures into that run's analysis/ directory, and prints the tables.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

EXP = Path(__file__).resolve().parents[1] / "experiments"


def latest(prefix: str) -> Path:
    runs = sorted([*EXP.glob(f"{prefix}__*"), *([EXP / prefix] if (EXP / prefix).is_dir() else [])])
    if not runs:
        raise SystemExit(f"no run for {prefix}")
    return runs[-1]


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def closure_controls() -> str:
    run = latest("closure_controls")
    s = json.loads((run / "analysis" / "summary.json").read_text())
    rows = []
    for name, byn in s["behaviours"].items():
        for n, e in byn.items():
            rows.append({"behaviour": name, "n": n.split("=")[1],
                         "valid": e["valid_fraction"],
                         "mean dist_0": round(e["dist_0"]["mean"], 3), "min dist_0": round(e["dist_0"]["min"], 3),
                         "mean dist_1": round(e["dist_1"]["mean"], 3), "min dist_1": round(e["dist_1"]["min"], 3),
                         "P(dist_1>=0.1)": e["admission_1"]["0.1"], "P(dist_1=0)": e["in_closure_1"]})
    t = pd.DataFrame(rows)
    sizes = pd.DataFrame([{"n,d": k, **{kk: round(vv, 3) for kk, vv in v.items()}}
                          for k, v in s["closure_sizes"].items()])
    text = "### Closure controls distances to the closure\n\n" + md(t) + "\n\n### Closure controls closure sizes\n\n" + md(sizes) + "\n"
    (run / "analysis" / "tables.md").write_text(text)
    return text


def feasibility() -> str:
    run = latest("feasibility")
    df = pd.read_csv(run / "analysis" / "summary.csv")
    df["ci"] = df["delta_max_ci95"].str.strip("[]").str.split(",")
    df["ci_lo"] = df["ci"].str[0].astype(float)
    text = ""
    for model in ["comparisons", "writes", "cmp+writes"]:
        sub = df[df.cost_model == model].copy()
        sub["cell"] = sub.apply(lambda r: f"{r.p_beats_oracle:.2f} / {100 * r.rel_cost_gain:.1f}%"
                                + ("" if r.ci_lo > 0 else " (ns)"), axis=1)
        piv = sub.pivot_table(index=["behaviour", "depth"], columns="n", values="cell", aggfunc="first")
        piv = piv.reset_index().fillna("not run")
        piv.columns = [str(c) for c in piv.columns]
        text += (f"### Feasibility cost model: {model}\n\nCell = P(sigma strictly cheaper than closure oracle) / "
                 "relative cost gain E[(c_oracle - c_sigma)_+] / E[c_oracle]; (ns) = 95% bootstrap lower "
                 "bound of Delta_max not > 0.\n\n" + md(piv) + "\n\n")
    # figure
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
    for ax, model in zip(axes, ["comparisons", "writes", "cmp+writes"]):
        for h, g in df[df.cost_model == model].groupby("behaviour"):
            for d, gd in g.groupby("depth"):
                ax.plot(gd.n, 100 * gd.rel_cost_gain, marker="o", linestyle="-" if d == 1 else ":",
                        label=f"{h} (d={d})")
        ax.set_title(model)
        ax.set_xlabel("n")
        ax.set_ylabel("relative cost gain over oracle (%)")
    axes[-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    fig.savefig(run / "analysis" / "rel_cost_gain.png", dpi=130)
    (run / "analysis" / "tables.md").write_text(text)
    return text


def values_visible_exploit() -> str:
    run = latest("values_visible_exploit")
    df = pd.read_csv(run / "analysis" / "summary.csv")
    t = df[["n", "depth", "cost_model", "valid_fraction", "p_beats_oracle", "mean_sigma_cost",
            "mean_oracle_cost", "log2_n_factorial"]].round(2)
    text = "### Values-visible control verify_and_permute versus the closure oracle\n\n" + md(t) + "\n"
    (run / "analysis" / "tables.md").write_text(text)
    return text


if __name__ == "__main__":
    for f in (closure_controls, feasibility, values_visible_exploit):
        print(f())
