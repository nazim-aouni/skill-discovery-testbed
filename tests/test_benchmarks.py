"""Tests for the exact benchmarks (T1, D14, D18)."""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sortenv import algorithms as A  # noqa: E402
from sortenv.adaptive import adaptive_benchmark  # noqa: E402
from sortenv.exact import evaluate, named_behaviours, rewards  # noqa: E402
from sortenv.optimal import OptimalPolicyDP, min_writes  # noqa: E402
from sortenv.tabular_rl import ActionSpace, TabularPolicy, greedy_trajectories, imitation_counts  # noqa: E402
from sortenv.machine import replay  # noqa: E402
from sortenv.closure import closure  # noqa: E402


def test_min_mean_comparisons_known_values():
    for n, v in [(3, 8 / 3), (4, 112 / 24), (5, 832 / 120)]:
        assert abs(OptimalPolicyDP(n).min_mean_comparisons() - v) < 1e-9


def test_min_writes_cycles():
    assert min_writes((0, 1, 2)) == 0
    assert min_writes((1, 0, 2)) == 2          # 2-cycle: one swap
    assert min_writes((1, 2, 0)) == 4          # 3-cycle: 2 swaps or 4 moves
    assert min_writes((1, 2, 3, 0)) == 5       # 4-cycle: moves via buffer (L+1)


def test_benchmark_ordering():
    for n in (3, 4):
        for model in ("comparisons", "cmp+writes"):
            names, v, c, w = evaluate(named_behaviours(n, 1), n)
            r = rewards(v, c, w, model)
            r_obs, r_hind = r.mean(axis=1).max(), r.max(axis=0).mean()
            r_adapt = adaptive_benchmark(n, 1, model)
            r_opt = OptimalPolicyDP(n).optimal_reward(model)
            assert r_obs <= r_adapt + 1e-12
            assert r_adapt <= r_hind + 1e-12
            assert r_adapt <= r_opt + 1e-12
            # every algorithm is a comparison-oracle policy, hence below the optimum
            for alg in A.ALL_ALGORITHMS.values():
                perms = list(itertools.permutations(range(1, n + 1)))
                rr = []
                for x in perms:
                    res = replay(x, A.run(alg, x))
                    cost = res.comparisons + (res.writes if model == "cmp+writes" else 0)
                    rr.append(1 / (1 + cost) if res.valid else 0.0)
                assert np.mean(rr) <= r_opt + 1e-12


def test_exact_imitation_greedy_stays_in_depth0_closure():
    n = 4
    pol = TabularPolicy(ActionSpace(n), imitation_counts(n, list(A.EXPERTS)), 0.01, "imitation")
    for x, ops in greedy_trajectories(pol, n, 40).items():
        assert ops in closure(x, 0).values()
