"""Correctness tests for the sorting environment."""
import itertools
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sortenv import algorithms as A  # noqa: E402
from sortenv.closure import closure, nest_merge, seq  # noqa: E402
from sortenv.data import random_inputs  # noqa: E402
from sortenv.distance import (levenshtein, levenshtein_numpy, yujian_bo,  # noqa: E402
                              dist_to_set, backend)
from sortenv.machine import CMP, MOV, SWAP, Machine, replay, InvalidOperation  # noqa: E402
from sortenv.metrics import compare_to_closure, stats  # noqa: E402
from sortenv.reward import reward  # noqa: E402

RNG = np.random.default_rng(12345)
SMALL = [x for n in range(1, 7) for x in itertools.permutations(range(10, 10 + n))]
RANDOM = [x for n in (7, 8, 12, 16, 23) for x in random_inputs(n, 40, RNG)]


# ------------------------------------------------------------------ machine
def test_machine_records_ops_and_semantics():
    m = Machine((3, 1, 2))
    assert m.less(1, 0) is True
    m.swap(0, 1)
    m.move(3, 0)
    assert m.ops == [(CMP, 1, 0, "<"), (SWAP, 0, 1), (MOV, 3, 0)]
    assert m.cells[:4] == [1, 0, 2, 1]


def test_machine_rejects_bad_ops():
    m = Machine((1, 2))
    with pytest.raises(InvalidOperation):
        m.less(0, 5)
    with pytest.raises(InvalidOperation):
        m.move(0, 3)  # aux cell 3 is empty


# --------------------------------------------------------------- algorithms
@pytest.mark.parametrize("name", sorted(A.ALL_ALGORITHMS))
def test_algorithms_sort_and_are_certified(name):
    alg = A.ALL_ALGORITHMS[name]
    for x in SMALL + RANDOM:
        ops = A.run(alg, x)
        res = replay(x, ops)
        assert res.valid, (name, x, res)


@pytest.mark.parametrize("name", sorted(A.ALL_ALGORITHMS))
def test_algorithms_are_deterministic(name):
    alg = A.ALL_ALGORITHMS[name]
    for x in RANDOM[:20]:
        assert A.run(alg, x) == A.run(alg, x)


def test_known_operation_counts():
    for x in RANDOM:
        n = len(x)
        swaps_sel = sum(op[0] == SWAP for op in A.run(A.selection, x))
        assert swaps_sel <= n - 1
        cmp_merge = sum(op[0] == CMP for op in A.run(A.merge, x))
        k = math.ceil(math.log2(n))
        assert cmp_merge <= n * k - 2 ** k + 1  # worst case of top-down merge sort
        cmp_ins = sum(op[0] == CMP for op in A.run(A.insertion, x))
        assert cmp_ins <= n * (n - 1) // 2


def test_comparison_lower_bound_holds_on_average():
    # information-theoretic bound: mean comparisons over all permutations >= log2(n!)
    for n in range(2, 7):
        perms = list(itertools.permutations(range(n)))
        for name, alg in A.ALL_ALGORITHMS.items():
            mean_c = np.mean([sum(op[0] == CMP for op in A.run(alg, p)) for p in perms])
            assert mean_c >= math.log2(math.factorial(n)) - 1e-9, name


# ------------------------------------------------------------------ validity
def test_replay_rejects_unsorted_and_wrong_outcomes():
    x = (2, 1)
    assert not replay(x, []).sorted_permutation
    assert not replay(x, [(CMP, 0, 1, "<")]).well_formed  # wrong outcome
    assert replay(x, [(CMP, 0, 1, ">"), (SWAP, 0, 1)]).valid


def test_certificate_required():
    x = (2, 1, 3)
    # sorts by a single swap but compares nothing: sorted, not certified
    res = replay(x, [(SWAP, 0, 1)])
    assert res.sorted_permutation and not res.certified
    res = replay(x, [(SWAP, 0, 1), (CMP, 0, 1, "<"), (CMP, 1, 2, "<")])
    assert res.valid


def test_duplicated_elements_are_invalid():
    x = (1, 2)
    res = replay(x, [(MOV, 1, 0), (CMP, 0, 1, "=")])
    assert not res.sorted_permutation


def test_verify_and_permute_is_valid_and_below_lower_bound():
    for x in RANDOM:
        ops = A.run(A.verify_and_permute, x)
        res = replay(x, ops)
        assert res.valid
        assert res.comparisons == len(x) - 1


# ------------------------------------------------------------------ distance
def test_levenshtein_backends_agree_and_are_correct():
    def brute(a, b):
        d = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
        d[:, 0] = range(len(a) + 1)
        d[0, :] = range(len(b) + 1)
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (a[i - 1] != b[j - 1]))
        return d[-1, -1]
    rng = np.random.default_rng(0)
    for _ in range(300):
        a = rng.integers(0, 4, size=rng.integers(0, 15))
        b = rng.integers(0, 4, size=rng.integers(0, 15))
        e = brute(a, b)
        assert levenshtein(a, b) == e
        assert levenshtein_numpy(a, b) == e


def test_yujian_bo_is_a_metric_on_samples():
    rng = np.random.default_rng(1)
    words = [rng.integers(0, 3, size=rng.integers(0, 7)) for _ in range(40)]
    for a, b, c in itertools.product(words[:15], words[:15], words[:15]):
        assert yujian_bo(a, c) <= yujian_bo(a, b) + yujian_bo(b, c) + 1e-12
    for a in words:
        assert yujian_bo(a, a) == 0.0
        for b in words:
            assert 0.0 <= yujian_bo(a, b) <= 1.0
            assert abs(yujian_bo(a, b) - yujian_bo(b, a)) < 1e-12


# ------------------------------------------------------------------- closure
def test_depth0_closure_is_expert_trajectories():
    x = RANDOM[3]
    cl = closure(x, 0)
    assert {tuple(v) for v in cl.values()} == {tuple(A.run(alg, x)) for alg in A.EXPERTS.values()}


def test_closure_monotone_in_depth():
    for x in RANDOM[:5]:
        c0 = {tuple(v) for v in closure(x, 0).values()}
        c1 = {tuple(v) for v in closure(x, 1).values()}
        assert c0 <= c1
        sigma = A.run(A.quick_lomuto, x)
        assert dist_to_set(sigma, [list(v) for v in c1]) <= dist_to_set(sigma, [list(v) for v in c0])


def test_seq_boundary_cases():
    for x in RANDOM[:10]:
        for a, b in itertools.product(A.EXPERTS.values(), repeat=2):
            assert seq(a, b, 0, x) == A.run(b, x)
            t_a = len(A.run(a, x))
            full = seq(a, b, t_a, x)
            assert full[:t_a] == A.run(a, x)  # then b runs on a sorted array


def test_nest_boundary_cases():
    for x in RANDOM[:10]:
        n = len(x)
        for base in (A.bubble, A.insertion, A.selection):
            assert nest_merge(base, n, x) == A.run(base, x)      # one block: plain base
            assert nest_merge(base, 1, x) == A.run(A.merge, x)   # blocks of 1: plain merge


def test_composition_control_novel_at_depth0_not_depth1():
    for x in RANDOM[:10]:
        t_b = len(A.run(A.bubble, x))
        hybrid = seq(A.bubble, A.insertion, t_b // 2, x)
        d0 = dist_to_set(hybrid, list(closure(x, 0).values()))
        d1 = dist_to_set(hybrid, list(closure(x, 1).values()))
        assert d1 == 0.0
        if hybrid not in closure(x, 0).values():
            assert d0 > 0.0


def test_rstar_closed_form_matches_brute_force():
    # Prop. 1(a): sup over closure-supported predictors = mean of per-input best reward.
    xs = RANDOM[:6]
    per_input_best = []
    for x in xs:
        cl = closure(x, 0)
        rewards = [reward(x, ops, "cmp+writes") for ops in cl.values()]
        per_input_best.append(max(rewards))
        # any mixture over the closure does no better than the best element
        w = np.random.default_rng(0).dirichlet(np.ones(len(rewards)))
        assert float(np.dot(w, rewards)) <= max(rewards) + 1e-12
    # Prop. 1(b): the closure benchmark is at least each expert's mean reward
    for alg in A.EXPERTS.values():
        assert np.mean([reward(x, A.run(alg, x), "cmp+writes") for x in xs]) <= np.mean(per_input_best) + 1e-12


def test_compare_to_closure_record():
    x = RANDOM[0]
    cl = closure(x, 0)
    rec = compare_to_closure(x, A.run(A.heap, x), cl, 0, ["comparisons", "writes"])
    assert rec.sigma_valid and rec.closure_valid == rec.closure_size
    assert rec.dist > 0.0
    rec_self = compare_to_closure(x, A.run(A.merge, x), cl, 0, ["comparisons"])
    assert rec_self.dist == 0.0


def test_backend_reported():
    assert backend() in ("c", "numpy")
