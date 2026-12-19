"""Tokenizer, legal masks and splits of the neural learners (torch-free; the neural model implementation)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "training"))
from neural_tokens import (PREFIX_LEN, RolloutState, Vocab, eval_inputs, make_splits, max_tokens,  # noqa: E402
                           t_max_for, teacher_force)
from sortenv import algorithms as A  # noqa: E402
from sortenv.machine import replay  # noqa: E402

V = Vocab(24)
TM = {"coef": 1.25, "min": 40}


def rand_x(rng, n):
    return tuple(int(v) for v in rng.permutation(n) + 1)


@pytest.mark.parametrize("n", [2, 3, 4, 6, 9, 12, 16, 24])
def test_round_trip_and_expert_legality(n):
    rng = np.random.default_rng(n)
    for _ in range(4):
        x = rand_x(rng, n)
        for name, alg in A.ALL_ALGORITHMS.items():
            ops = A.run(alg, x)
            assert len(ops) <= t_max_for(n, TM), (name, n)
            for b in {0, V.n_abs - n, int(rng.integers(0, V.n_abs - n + 1))}:
                toks = V.encode(n, ops, b)
                assert V.decode(toks, n, b) == ops
                assert len(toks) <= max_tokens(t_max_for(n, TM))
                ok, pos = teacher_force(V, x, ops, b, t_max_for(n, TM))
                assert ok, (name, n, b, pos)


def test_shift_is_addition_on_cell_tokens():
    rng = np.random.default_rng(0)
    for n in (4, 8, 12):
        x = rand_x(rng, n)
        ops = A.run(A.EXPERTS["merge"], x)
        t0 = np.array(V.encode(n, ops, 0))
        for b in range(V.n_abs - n + 1):
            assert (V.shift(t0, b) == np.array(V.encode(n, ops, b))).all()


def test_target_mask_excludes_prefix_and_outcomes():
    x = (3, 1, 2)
    toks = np.array(V.encode(3, A.run(A.EXPERTS["bubble"], x), 0))
    m = V.target_mask(toks)
    assert not m[:PREFIX_LEN].any()
    assert not m[np.isin(toks, [V.LT, V.GT, V.EQ, V.PAD])].any()
    assert m[-1] and toks[-1] == V.STOP


@pytest.mark.parametrize("n", [2, 3, 5, 8, 12])
def test_random_legal_policy_is_always_well_formed(n):
    rng = np.random.default_rng(100 + n)
    xs = [rand_x(rng, n) for _ in range(48)]
    st = RolloutState(V, xs, n, rng.integers(0, V.n_abs - n + 1, size=48), t_max=40)
    while not st.done:
        legal, dec = st.masks()
        assert legal.any(1).all()
        assert (legal[~dec].sum(1) == 1).all()          # non-decisions are forced
        p = legal / legal.sum(1, keepdims=True)
        st.step(np.array([rng.choice(V.size, p=row) for row in p]))
    toks = st.tokens()
    for r, (x, ops) in enumerate(zip(xs, st.ops)):
        assert len(ops) <= 40
        assert replay(x, ops).well_formed
        assert V.decode([int(t) for t in toks[r] if t != V.PAD], n, int(st.shifts[r])) == ops


def test_equal_outcome_after_copy():
    # move the element of cell 0 into the buffer, then compare it with itself: outcome '='
    x = (2, 1)
    st = RolloutState(V, [x], 2, 0, t_max=10)
    for t in [V.OP["M"], V.cell_token(2, 2), V.cell_token(0, 2), V.OP["C"], V.cell_token(2, 2),
              V.cell_token(0, 2)]:
        assert st.masks()[0][0, t]
        st.step(np.array([t]))
    assert st.ops[0][-1] == ("C", 2, 0, "=")
    assert st.masks()[0][0, V.EQ]
    assert replay(x, st.ops[0]).well_formed


def test_splits_disjoint_and_deterministic():
    train = {4: {"mode": "all"}, 6: {"mode": "fraction", "train": 0.8},
             8: {"mode": "sample", "train": 500, "heldout": 100}}
    ev = [{"name": "a", "n": 12, "split": "ood", "count": 30}]
    s1, s2 = make_splits(train, ev, 0), make_splits(train, ev, 0)
    assert s1 == s2
    assert len(s1[4]["train"]) == 24 and not s1[4]["heldout"]
    assert len(s1[6]["train"]) == 576 and len(s1[6]["heldout"]) == 144
    for n in (6, 8):
        assert not set(s1[n]["train"]) & set(s1[n]["heldout"])
    assert len(set(s1[12]["ood"])) == 30
    assert len(eval_inputs(s1, {"n": 6, "split": "all"})) == 720
    assert eval_inputs(s1, {"n": 12, "split": "ood", "count": 50}, 0)[:30] == s1[12]["ood"]
    with pytest.raises(ValueError):
        make_splits(train, [{"name": "b", "n": 6, "split": "ood"}], 0)
