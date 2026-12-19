"""Generate LaTeX tables for the paper directly from saved analysis files.

Usage: python scripts/make_paper_tables.py <paper_dir>
Writes tab_learners.tex from the latest tabular_rl_n4 analysis/tabular_summary.csv.
"""
import sys
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parents[1] / "experiments"


def main():
    out = Path(sys.argv[1])
    run = sorted(EXP.glob("tabular_rl_n4*"))[-1]
    s = pd.read_csv(run / "analysis" / "tabular_summary.csv")
    order = {"history": 0, "knowledge": 1}
    s["cond"] = s.apply(lambda r: "imitation only" if r.episodes == 0
                        else f"RL $\\tau={r.tau:g}$, $\\beta={r.beta:g}$"
                        + (f" ({int(r.episodes) // 1000}k ep.)" if r.episodes != 100000 else ""), axis=1)
    s = s.sort_values(["n", "state"], key=lambda c: c.map(order) if c.name == "state" else c, kind="stable")
    lines = [r"\begin{tabular}{rllccccc}", r"\toprule",
             r"$n$ & policy index & condition & seeds & $R$ (mean) & novel-valid cov. & $R-R^\star_{\mathrm{adapt}}$ [95\% CI] & rule\\",
             r"\midrule"]
    prev = None
    for _, r in s.iterrows():
        if prev is not None and (r.n, r.state) != prev:
            lines.append(r"\midrule" if r.n != prev[0] else r"\cmidrule(lr){2-8}")
        prev = (r.n, r.state)
        ci = r.surplus_adapt_ci95.strip("[]").split(",")
        ci_txt = (f"{r.surplus_adapt_mean:+.4f}" if r.seeds == 1
                  else f"{r.surplus_adapt_mean:+.4f} [{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]")
        rule = "--" if r.seeds == 1 else (f"\\textbf{{yes}} ({r.primary_seeds})" if str(r.useful_discovery) == "True"
                                         else f"no ({r.primary_seeds})")
        lines.append(f"{int(r.n)} & {r.state} & {r.cond} & {int(r.seeds)} & {r.R_mean:.4f} & "
                     f"{r.novel_valid_cov1:.2f} & {ci_txt} & {rule}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_learners.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
