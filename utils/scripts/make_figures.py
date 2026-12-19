"""Regenerate every figure of the results package from the CSVs in experiments/results/aggregated.

Usage (from the package folder or anywhere):
    python plotting/make_figures.py
Writes experiments/results/aggregated/figures/<name>.pdf (vector, for LaTeX) and ../figures/<name>.png (300 dpi).
Style: single-panel figures sized for one column (3.4 x 2.5 in), no titles, labelled axes,
one legend; colours are a colour-blind-checked categorical palette, plus one blue ramp for
ordered values (temperature). Markers differ per series, so the figures also read in grayscale.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "experiments/results/aggregated", ROOT / "experiments/results/aggregated/figures"
OUT.mkdir(exist_ok=True)

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]        # categorical series, fixed order
RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96"]       # ordered series (temperature), light -> dark
MARK = ["o", "s", "^", "D"]
SETS = ["n6_all", "n8_heldout", "n12_heldout"]
SET_LABEL = {"n6_all": "n = 6 (all orders)", "n8_heldout": "n = 8 (held-out)", "n12_heldout": "n = 12 (held-out)"}
YLABEL = {"V": "Validity V", "D": "Discovery rate D", "U": "Useful-discovery rate U",
          "S": "Surplus S", "T": "Transcendence margin T"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "lines.linewidth": 1.4, "lines.markersize": 4, "legend.frameon": True, "legend.framealpha": 0.85,
    "legend.edgecolor": "none", "legend.facecolor": "white", "legend.borderpad": 0.3,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def new(w=3.4, h=2.5):
    return plt.subplots(figsize=(w, h))


def legend_above(ax):
    """Legend in a row above the plot area: never covers data."""
    h, l = ax.get_legend_handles_labels()
    ncol = len(l) if max(len(x) for x in l) <= 12 else (2 if len(l) <= 4 else 3)
    ax.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False,
              columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)


def zero_line(ax):
    ax.axhline(0, color="0.55", lw=0.7, zorder=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", name)


def exp1():
    e = pd.read_csv(DATA / "exp1_metrics_per_seed.csv")
    order = list(dict.fromkeys(e.test_set))
    x = range(len(order))
    for m in ["V", "D", "S", "T"]:
        fig, ax = new(3.6, 2.5)
        for i, seed in enumerate(sorted(e.seed.unique())):
            g = e[e.seed == seed].set_index("test_set").loc[order]
            ax.plot([k + (i - 0.5) * 0.2 for k in x], g[m], ls="none", marker=MARK[i], color=CAT[i],
                    markersize=5, label=f"seed {seed}")
        ax.set_xticks(list(x))
        ax.set_xticklabels([t.replace("_", " ") for t in order], rotation=45, ha="right")
        ax.set_xlabel("Test set")
        ax.set_ylabel(YLABEL[m])
        if m in ("S", "T"):
            zero_line(ax)
        legend_above(ax)
        save(fig, f"exp1_{m}_by_test_set")


def exp3():
    d = pd.read_csv(DATA / "exp3_temperature.csv")
    for m in ["V", "D", "U", "S", "T"]:
        fig, ax = new()
        scale = 1e4 if m == "U" else 1.0           # U is tiny here: show it in units of 1e-4
        for i, s in enumerate(SETS):
            g = d[d.test_set == s].sort_values("tau")
            ax.plot(g.tau, g[m] * scale, marker=MARK[i], color=CAT[i], label=SET_LABEL[s])
        ax.set_xlabel(r"Temperature $\tau$")
        ax.set_ylabel(YLABEL[m] + (r" ($\times 10^{-4}$)" if scale != 1.0 else ""))
        if m in ("S", "T"):
            zero_line(ax)
        legend_above(ax)
        save(fig, f"exp3_{m}_vs_temperature")


def exp2():
    a = pd.read_csv(DATA / "exp23_metrics_all.csv")
    # all sets at one temperature
    for tau, m in [(t, m) for t in (0.9, 1.5) for m in ["D", "U", "S", "T"]]:
        fig, ax = new()
        for i, s in enumerate(SETS):
            g = a[(a.test_set == s) & (a.tau == tau)].sort_values("N")
            if m == "S":
                g = g[g.N > 1]          # N = 1 at n = 6 uses another benchmark (R*_adapt)
            ax.plot(g.N, g[m], marker=MARK[i], color=CAT[i], label=SET_LABEL[s])
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Number of samples N (best kept by reward)")
        ax.set_ylabel(YLABEL[m])
        if m in ("S", "T"):
            zero_line(ax)
        legend_above(ax)
        save(fig, f"exp2_{m}_vs_N_tau{tau:g}")
    # several temperatures, one test set per figure
    taus = [0.1, 0.5, 1.0, 1.5]
    for s in SETS:
        for m in ["D", "U", "S", "T"]:
            fig, ax = new()
            for k, tau in enumerate(taus):
                g = a[(a.test_set == s) & (a.tau == tau)].sort_values("N")
                if m == "S":
                    g = g[g.N > 1]
                ax.plot(g.N, g[m], marker=MARK[k], color=RAMP[k], label=rf"$\tau$ = {tau:g}")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("Number of samples N (best kept by reward)")
            ax.set_ylabel(YLABEL[m])
            if m in ("S", "T"):
                zero_line(ax)
            legend_above(ax)
            save(fig, f"exp2_{m}_vs_N_by_tau_{s}")


def pools():
    p = pd.read_csv(DATA / "exp23_sample_pool_composition.csv")
    experts = ["insertion", "bubble", "selection", "merge"]
    for s in SETS:
        g = p[p.set == s].sort_values("tau")
        fig, ax = new()
        for k, ex in enumerate(experts):
            ax.plot(g.tau, g[f"share_expert_{ex}"], marker=MARK[k], color=CAT[k], label=ex)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"Temperature $\tau$")
        ax.set_ylabel("Share of samples (exact expert)")
        legend_above(ax)
        save(fig, f"pool_expert_share_vs_temperature_{s}")

        fig, ax = new()
        for k, (col, lab) in enumerate([("share_other_valid", "novel (valid, outside closure)"),
                                        ("share_closure_composition", "composition of experts"),
                                        ("share_invalid", "invalid")]):
            ax.plot(g.tau, g[col], marker=MARK[k], color=CAT[k], label=lab)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"Temperature $\tau$")
        ax.set_ylabel("Share of samples")
        legend_above(ax)
        save(fig, f"pool_other_share_vs_temperature_{s}")


def data_distribution():
    t = pd.read_csv(DATA / "training_data_distribution.csv")
    labels = [str(n) for n in t.n]
    x = range(len(t))
    w = 0.27
    # 1) sequences / orderings per n, log scale
    fig, ax = new(3.6, 2.5)
    series = [("train_sequences", "training sequences", CAT[0]),
              ("heldout_iid_test_orderings", "held-out test inputs (IID)", CAT[1]),
              ("ood_test_orderings", "unseen-length test inputs (OOD)", CAT[2])]
    for k, (col, lab, c) in enumerate(series):
        vals = t[col].where(t[col] > 0)          # no bar where the count is 0 (log scale)
        ax.bar([i + (k - 1) * w for i in x], vals, width=w, color=c, edgecolor="white", linewidth=0.6, label=lab)
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Array length n")
    ax.set_ylabel("Count (log scale)")
    legend_above(ax)
    save(fig, "data_sequences_per_length")
    # 2) share of training tokens per n (training lengths only)
    tr = t[t.train_sequences > 0]
    fig, ax = new()
    ax.bar([str(n) for n in tr.n], 100 * tr.share_of_train_tokens, width=0.6, color=CAT[0])
    for i, v in enumerate(100 * tr.share_of_train_tokens):
        if v < 1:
            ax.text(i, v + 0.4, f"{v:.2g}%", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xlabel("Array length n")
    ax.set_ylabel("Share of training tokens (%)")
    save(fig, "data_token_share_per_length")


def trajectory_examples():
    """Action-by-action view of example trajectories (experiments/results/aggregated/example_trajectories.csv)."""
    from matplotlib.patches import Patch, Rectangle
    t = pd.read_csv(DATA / "example_trajectories.csv")
    fill = {"C": "#cfe3f9", "S": "#fde0cf", "M": "#c9f1e6"}          # light tints of the categorical blue/orange/green
    name = {"C": "compare", "S": "swap", "M": "write"}
    for ex, g in t.groupby("example", sort=False):
        rows = list(dict.fromkeys(g.row))
        steps = int(g.step.max())
        fig, ax = new(0.42 * steps + 2.6, 0.42 * len(rows) + 0.75)
        for r, row in enumerate(rows):
            y = len(rows) - 1 - r
            for _, a in g[g.row == row].iterrows():
                x0 = a.step - 1
                hl = bool(a.highlight)
                ax.add_patch(Rectangle((x0 + 0.04, y + 0.12), 0.92, 0.76, facecolor=fill[a.kind],
                                       edgecolor="#191919" if hl else "white", linewidth=1.4 if hl else 0.6))
                label = f"{a.kind}{int(a.i)}{int(a.j)}" + (str(a.outcome) if isinstance(a.outcome, str) else "")
                ax.text(x0 + 0.5, y + 0.5, label, ha="center", va="center", fontsize=6.5,
                        fontweight="bold" if hl else "normal")
        ax.set_xlim(0, steps)
        ax.set_ylim(0, len(rows))
        costs = [int(g[g.row == row].row_cost.iloc[0]) for row in rows]
        ax.set_yticks([len(rows) - 1 - r + 0.5 for r in range(len(rows))])
        ax.set_yticklabels([f"{row}  (cost {c})" for row, c in zip(rows, costs)])
        ax.set_xticks([k + 0.5 for k in range(steps)])
        ax.set_xticklabels([str(k + 1) for k in range(steps)])
        ax.set_xlabel(f"Step (input [{', '.join(g.input.iloc[0].split())}])")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        handles = [Patch(facecolor=fill[k], edgecolor="white", label=name[k]) for k in ["C", "S", "M"] if k in set(g.kind)]
        if g.highlight.any():
            handles.append(Patch(facecolor="white", edgecolor="#191919", linewidth=1.4, label="extra action"))
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False)
        save(fig, f"example_{ex}")


def hidden_closest():
    h = pd.read_csv(DATA / "hidden_algorithm_closest_approach.csv")
    lab = {"quick_lomuto": "Quicksort\n(Lomuto)", "quick_hoare": "Quicksort\n(Hoare)", "heap": "Heapsort", "shell": "Shell sort"}
    fig, ax = new()
    ax.bar([lab[a] for a in h.hidden_algorithm], h.closest_distance_excluding_closure_coincidences, width=0.55, color=CAT[0])
    ax.axhline(0.1, color="0.35", lw=0.8, ls="--")
    ax.text(len(h) - 0.5, 0.1, r"novelty threshold $\varepsilon$", ha="right", va="bottom", fontsize=7, color="0.35")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Distance to closest valid model output")
    save(fig, "hidden_algorithms_closest_model_output")


if __name__ == "__main__":
    exp1()
    exp3()
    exp2()
    pools()
    data_distribution()
    trajectory_examples()
    hidden_closest()
