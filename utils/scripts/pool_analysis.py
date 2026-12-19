"""Pool composition and hidden-algorithm closest approach for best-of-N sample pools.

usage: python pool_analysis.py <out_prefix> <pool.json> [<pool.json> ...]
A pool file is either a bestofn.json (dict of parts) or one bestofn_parts/<part>.json.
Writes <out_prefix>_composition.csv and <out_prefix>_hidden.csv.
"""
import json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

sys.path.insert(0, "/home/claude/work/skill_discovery/envs/sorting")
from sortenv import algorithms as A
from sortenv.closure import closure
from sortenv.discovery_metrics import Settings, reward
from sortenv.distance import Tokenizer, yujian_bo

S = Settings()
TOK = Tokenizer()


def key(ops):
    return tuple(tuple(o) for o in ops)


def one_input(args):
    x, counts = args
    x = tuple(x)
    experts = {e: key(A.run(a, x)) for e, a in A.EXPERTS.items()}
    cl = {key(t) for t in closure(x, S.depth(len(x))).values()}
    clr = max(reward(x, list(t), S)[1] for t in cl)
    best_expert_r = max(reward(x, list(t), S)[1] for t in experts.values())
    hidden = {h: key(A.run(a, x)) for h, a in A.HIDDEN.items()}
    hid_enc = {h: TOK.encode(list(t)) for h, t in hidden.items()}
    c = dict(n=0, expert=0, comp=0, other=0, invalid=0, hidden=0, **{f"e_{e}": 0 for e in experts})
    best = (-1.0, None)
    closest = {h: (2.0, None) for h in hidden}
    for k, cnt in counts.items():
        ops = key(json.loads(k))
        valid, r = reward(x, list(ops), S)
        c["n"] += cnt
        hit = [e for e, t in experts.items() if t == ops]
        if not valid:
            cat = "invalid"
        elif hit:
            cat = "expert"
            c[f"e_{'insertion' if 'insertion' in hit else hit[0]}"] += cnt   # ties: one expert per sample
        elif ops in cl:
            cat = "comp"
        else:
            cat = "other"
        c[cat] += cnt
        if valid and any(ops == t for t in hidden.values()) and ops not in cl:
            c["hidden"] += cnt
        if valid and (r > best[0] + 1e-12 or (abs(r - best[0]) <= 1e-12 and cat == "expert")):
            best = (r, cat)
        if valid:
            enc = TOK.encode(list(ops))
            for h, he in hid_enc.items():
                if hidden[h] in cl:          # hidden trajectory coincides with the closure: excluded
                    continue
                d = 0.0 if ops == hidden[h] else yujian_bo(enc, he)
                if d < closest[h][0]:
                    closest[h] = (d, ops in cl)
    exact = {h: (counts.get(json.dumps([list(o) for o in hidden[h]]), 0)) for h in hidden}
    return dict(x=x, c=c, distinct=len(counts), best_r=best[0], best_cat=best[1], best_expert_r=best_expert_r,
                r_star=clr, closest=closest, hidden_in_cl={h: hidden[h] in cl for h in hidden})


def parts(path):
    d = json.load(open(path))
    return d.items() if "per_input" not in d else [(path.split("/")[-1][:-5], d)]


def main():
    out, files = sys.argv[1], sys.argv[2:]
    comp, hid = [], []
    with Pool(2) as pool:
        for f in files:
            for name, part in parts(f):
                set_name = name.split("_N")[0]
                res = pool.map(one_input, [(p["x"], p["counts"]) for p in part["per_input"]], chunksize=4)
                tot = sum(r["c"]["n"] for r in res)
                sh = lambda k: round(sum(r["c"][k] for r in res) / tot, 5)
                m = len(res)
                comp.append(dict(tau=part["tau"], set=set_name, n=part["n"], inputs=m, samples_per_input=part["N"],
                                 distinct_per_input=round(np.mean([r["distinct"] for r in res]), 2),
                                 share_expert=sh("expert"), share_closure_composition=sh("comp"),
                                 share_other_valid=sh("other"), share_invalid=sh("invalid"),
                                 **{f"share_expert_{e}": sh(f"e_{e}") for e in A.EXPERTS},
                                 hidden_samples=sum(r["c"]["hidden"] for r in res),
                                 best_in_pool_is_expert=round(np.mean([r["best_cat"] == "expert" for r in res]), 4),
                                 best_in_pool_is_closure_composition=round(np.mean([r["best_cat"] == "comp" for r in res]), 4),
                                 best_in_pool_is_other_valid=round(np.mean([r["best_cat"] == "other" for r in res]), 4),
                                 best_in_pool_reaches_best_expert=round(np.mean([r["best_r"] >= r["best_expert_r"] - 1e-12 for r in res]), 4),
                                 best_in_pool_beats_closure_oracle=round(np.mean([r["best_r"] > r["r_star"] + 1e-12 for r in res]), 4),
                                 mean_gap_best_in_pool_to_closure_oracle=round(np.mean([r["best_r"] - r["r_star"] for r in res]), 6)))
                for h in A.HIDDEN:
                    cand = [(r["closest"][h][0], r["closest"][h][1], r["x"]) for r in res if not r["hidden_in_cl"][h]]
                    d, incl, x = min(cand, key=lambda t: t[0]) if cand else (np.nan, None, None)
                    hid.append(dict(hidden_algorithm=h, tau=part["tau"], set=set_name, samples=tot,
                                    closest_distance=d, closest_is_closure_trajectory=incl,
                                    closest_input=" ".join(map(str, x)) if x else ""))
                print(comp[-1]["tau"], set_name, "done", flush=True)
    pd.DataFrame(comp).to_csv(out + "_composition.csv", index=False)
    pd.DataFrame(hid).to_csv(out + "_hidden.csv", index=False)


if __name__ == "__main__":
    main()
