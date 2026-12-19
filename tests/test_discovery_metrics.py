"""Skill-discovery metrics V, D, U, S (sortenv/discovery_metrics.py; Transcendence/metrics.md)."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sortenv import algorithms as A  # noqa: E402
from sortenv import discovery_metrics as M  # noqa: E402
from sortenv.closure import closure  # noqa: E402
from sortenv.distance import dist_to_set  # noqa: E402

S = M.Settings(boot_reps=500)


def all_orders(n):
    return [tuple(p) for p in itertools.permutations(range(1, n + 1))]


def greedy(xs, alg):
    return [M.input_metrics(x, [A.run(alg, x)], np.array([1.0]), S) for x in xs]


def test_expert_outputs_are_valid_not_novel_no_surplus():
    xs = all_orders(4)
    per = greedy(xs, A.EXPERTS["insertion"])
    agg = M.aggregate(per, 4, S, "closure", all_orders=True)
    assert agg["V"] == 1.0 and agg["D"] == 0.0 and agg["U"] == 0.0
    assert agg["S"] <= 0 and not agg["discovery"] and not agg["useful_discovery"]


def test_lomuto_quicksort_is_a_useful_discovery_at_n5():
    # Closure controls: quick_lomuto is novel at depth 1; Exact ceiling: it beats R*_hind (= R*_Cl_1) and R*_adapt at n = 5
    xs = all_orders(5)
    per = greedy(xs, A.HIDDEN["quick_lomuto"])
    for bench in ("closure", "adapt"):
        agg = M.aggregate(per, 5, S, bench, all_orders=True)
        assert agg["V"] == 1.0 and agg["D"] >= 0.9 and agg["U"] > 0
        assert agg["S"] > 0 and agg["useful_discovery"], bench
    assert M.aggregate(per, 5, S, "auto", all_orders=True)["benchmark"] == "R*_adapt"
    assert M.aggregate(per[:50], 5, S, "auto", all_orders=False)["benchmark"] == "R*_Cl_d"


def test_novelty_test_matches_exact_distance():
    rng = np.random.default_rng(0)
    for n in (4, 6):
        x = tuple(int(v) for v in rng.permutation(n) + 1)
        cv = M.ClosureView(x, 1, S)
        cl = list(closure(x, 1).values())
        for alg in list(A.ALL_ALGORITHMS.values()):
            ops = A.run(alg, x)
            d = dist_to_set(ops, cl)
            assert abs(cv.dist(ops) - d) < 1e-12
            for eps in (0.05, 0.1, 0.2):
                assert cv.is_novel(ops, eps) == (d >= eps)


@pytest.mark.parametrize("N", [1, 2, 3, 5])
def test_selection_weights_match_brute_force(N):
    r = np.array([0.0, 0.2, 0.2, 0.5, 0.1])          # with a tie
    w = M.selection_weights(r, N)
    bf = np.zeros(len(r))
    subsets = list(itertools.combinations(range(len(r)), N))
    for sub in subsets:
        top = max(r[list(sub)])
        winners = [i for i in sub if r[i] == top]
        for i in winners:
            bf[i] += 1 / len(winners) / len(subsets)
    assert np.allclose(w, bf)


def test_use_threshold_delta():
    x = (3, 1, 2, 4)
    novel = A.run(A.HIDDEN["quick_lomuto"], x)
    cv = M.ClosureView(x, 1, S)
    assert cv.is_novel(novel, S.eps)
    expert = A.run(A.EXPERTS["bubble"], x)
    low = M.input_metrics(x, [novel, expert], np.array([0.03, 0.97]), S)
    high = M.input_metrics(x, [novel, expert], np.array([0.10, 0.90]), S)
    assert low["D"] == 0.0 and high["D"] == 1.0
    assert abs(low["V"] - 1.0) < 1e-12


def test_score_files_end_to_end(tmp_path):
    xs = all_orders(4)
    ev = {"n4_all": {"n": 4, "split": "all", "inputs": [list(x) for x in xs],
                     "trajectories": [[list(o) for o in A.run(A.HIDDEN["quick_lomuto"], x)] for x in xs]}}
    (tmp_path / "eval_final.json").write_text(json.dumps(ev))
    rows = M.score_eval(tmp_path / "eval_final.json", S, "auto", 1)
    assert rows[0]["benchmark"] == "R*_adapt" and rows[0]["V"] == 1.0
    per_input = []
    for x in xs[:6]:
        good = json.dumps([list(o) for o in A.run(A.HIDDEN["quick_lomuto"], x)])
        bad = json.dumps([["C", 0, 1, "<"]])               # invalid
        per_input.append({"x": list(x), "counts": {good: 2, bad: 8}})
    (tmp_path / "bestofn.json").write_text(json.dumps(
        {"k": {"n": 4, "N": 10, "tau": 1.0, "split": "heldout", "per_input": per_input}}))
    rows = M.score_bestofn(tmp_path / "bestofn.json", [1, 10], S, "auto", 1)
    by_n = {r["N"]: r for r in rows}
    assert abs(by_n[1]["V"] - 0.2) < 1e-9                  # 2 of 10 samples valid
    assert by_n[10]["V"] == 1.0                            # selection always finds the valid one
    assert by_n[10]["benchmark"] == "R*_Cl_d"
