"""Tokenizer, legal-move masks and data splits for the neural learners (torch-free).

Kept free of torch so it can be unit-tested anywhere (tests/test_neural_tokens.py).

Token format (docs/environment.md0)
--------------------------------
A trajectory on an n-element machine, placed at cell offset b, is the sequence

    BOS  CELL(0)  CELL(n-1)  SEP   op  CELL(i)  CELL(j)  [LT|GT|EQ]   op ...  STOP

* op is one of C, S, M (compare, swap, move); the outcome token follows every
  comparison and is supplied by the environment (never predicted). EQ occurs
  only when a policy compares an element with its own copy (after a move);
  the previous version recorded it as GT, which replay rejects.
* Each action is three tokens (split tokens) instead of one joint token, so
  the vocabulary does not grow with the number of (op, i, j) triples.
* Index-shift augmentation: the machine has N_ABS main cells and N_ABS buffer
  cells. An n-element array occupies main cells [b, b + n) and buffer cells
  [N_ABS + b, N_ABS + b + n). The prefix CELL(0) CELL(n-1) tells the model where
  the array starts and ends, using cell tokens only (no length token, which
  would be untrained for unseen n). Training samples b uniformly in
  [0, N_ABS - n], so every cell token is trained even though n <= n_max.
  Evaluation uses b = 0 by default. The shift lives only in the tokenizer: the
  environment (sortenv.machine.replay, closure, distances) always sees the
  canonical indices 0..2n-1.
* A shift of b adds b to every cell token, so canonical (b = 0) token arrays
  can be stored once and shifted by an addition at batch time.
"""
from __future__ import annotations

import hashlib
import itertools
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from sortenv.machine import CMP, MOV, SWAP

OP_KINDS = (CMP, SWAP, MOV)
PREFIX_LEN = 4

# stages of the per-sequence decoding automaton
ST_OP, ST_I, ST_J, ST_OUT, ST_DONE = 0, 1, 2, 3, 4


class Vocab:
    def __init__(self, n_abs: int):
        self.n_abs = int(n_abs)
        self.n_cells = 2 * self.n_abs
        self.OP = {CMP: 0, SWAP: 1, MOV: 2}
        self.KIND = {v: k for k, v in self.OP.items()}
        self.STOP = 3
        self.cell0 = 4
        self.LT = self.cell0 + self.n_cells
        self.GT = self.LT + 1
        self.EQ = self.GT + 1        # equal values: only when comparing an element with its own copy
        self.OUTCOME = {"<": self.LT, ">": self.GT, "=": self.EQ}
        self.OUT_STR = {t: o for o, t in self.OUTCOME.items()}
        self.BOS = self.EQ + 1
        self.SEP = self.BOS + 1
        self.PAD = self.SEP + 1
        self.size = self.PAD + 1

    def check(self, n: int, b: int) -> None:
        if not (2 <= n <= self.n_abs and 0 <= b <= self.n_abs - n):
            raise ValueError(f"n={n}, shift b={b} do not fit in N_ABS={self.n_abs}")

    def cell_offsets(self, n: int) -> np.ndarray:
        """Token offsets (relative to cell0, before the shift) of canonical cells 0..2n-1."""
        return np.concatenate([np.arange(n), self.n_abs + np.arange(n)])

    def cell_token(self, c: int, n: int, b: int = 0) -> int:
        return self.cell0 + b + (c if c < n else self.n_abs + c - n)

    def token_cell(self, t: int, n: int, b: int = 0) -> Optional[int]:
        k = t - self.cell0 - b
        if 0 <= k < n:
            return k
        k -= self.n_abs
        if 0 <= k < n:
            return n + k
        return None

    def is_cell(self, t) -> np.ndarray:
        t = np.asarray(t)
        return (t >= self.cell0) & (t < self.LT)

    def prefix(self, n: int, b: int = 0) -> List[int]:
        return [self.BOS, self.cell_token(0, n, b), self.cell_token(n - 1, n, b), self.SEP]

    def encode(self, n: int, ops: Sequence[tuple], b: int = 0) -> List[int]:
        self.check(n, b)
        toks = self.prefix(n, b)
        for op in ops:
            kind, i, j = op[0], op[1], op[2]
            toks += [self.OP[kind], self.cell_token(i, n, b), self.cell_token(j, n, b)]
            if kind == CMP:
                toks.append(self.OUTCOME[op[3]])
        toks.append(self.STOP)
        return toks

    def decode(self, toks: Sequence[int], n: int, b: int = 0) -> List[tuple]:
        """Inverse of encode (canonical operation tuples). Raises on malformed input."""
        toks = list(toks)
        if toks[:PREFIX_LEN] != self.prefix(n, b):
            raise ValueError("bad prefix")
        ops, p = [], PREFIX_LEN
        while p < len(toks):
            t = toks[p]
            if t == self.STOP:
                return ops
            kind = self.KIND[t]
            i, j = self.token_cell(toks[p + 1], n, b), self.token_cell(toks[p + 2], n, b)
            if i is None or j is None:
                raise ValueError("cell outside the machine")
            if kind == CMP:
                ops.append((kind, i, j, self.OUT_STR[toks[p + 3]]))
                p += 4
            else:
                ops.append((kind, i, j))
                p += 3
        raise ValueError("missing STOP")

    def shift(self, toks: np.ndarray, b) -> np.ndarray:
        """Shift canonical (b = 0) token arrays by b (scalar or per-row array)."""
        toks = np.asarray(toks)
        return toks + np.where(self.is_cell(toks), np.asarray(b)[..., None] if np.ndim(b) else b, 0)

    def target_mask(self, toks: np.ndarray) -> np.ndarray:
        """Positions whose token is a model decision: op, STOP and action cells.

        Prefix tokens, outcome tokens (environment) and PAD are not targets.
        """
        toks = np.asarray(toks)
        pos = np.arange(toks.shape[-1])
        return (pos >= PREFIX_LEN) & (toks < self.LT)


def t_max_for(n: int, spec) -> int:
    """Operation budget per episode. spec: {coef, min} or a dict n -> value."""
    if isinstance(spec, dict) and "coef" in spec:
        return max(int(spec.get("min", 0)), int(math.ceil(float(spec["coef"]) * n * n)))
    return int(spec[n])


def max_tokens(t_max: int) -> int:
    """Upper bound on the token length of an episode with t_max operations."""
    return PREFIX_LEN + 4 * t_max + 1


class RolloutState:
    """Lock-step decoding automaton for a batch of episodes on n-element machines.

    Every sequence advances by exactly one token per step, so all sequences in
    the batch have the same length at all times (finished ones are padded).
    At each step, masks() gives the legal tokens and whether the token is a
    model decision; for non-decisions the forced token (outcome or PAD) is the
    only legal token. step(tokens) appends the chosen tokens and updates the
    machines. The model is free to choose any legal token; legality guarantees
    every finished trajectory is well formed under sortenv.machine.replay.
    """

    def __init__(self, vocab: Vocab, xs: Sequence[Sequence[int]], n: int, shifts, t_max: int):
        self.v, self.n, self.t_max = vocab, n, t_max
        self.B = B = len(xs)
        self.shifts = np.broadcast_to(np.asarray(shifts, dtype=np.int64), (B,)).copy()
        for b in set(self.shifts.tolist()):
            vocab.check(n, b)
        self.vals = np.asarray(xs, dtype=np.int64)
        self.cells = np.full((B, 2 * n), -1, dtype=np.int64)
        self.cells[:, :n] = np.arange(n)
        self.ops: List[list] = [[] for _ in range(B)]
        self.stage = np.full(B, ST_OP, dtype=np.int64)
        self.kind = np.zeros(B, dtype=np.int64)          # pending op id
        self.pi = np.zeros(B, dtype=np.int64)            # pending first cell (canonical)
        self.forced = np.full(B, vocab.PAD, dtype=np.int64)
        # token id of each canonical cell, per sequence: (B, 2n)
        self.cell_tok = vocab.cell0 + self.shifts[:, None] + vocab.cell_offsets(n)[None, :]
        self.prefix = np.stack([vocab.prefix(n, int(b)) for b in self.shifts])
        self.steps: List[np.ndarray] = []

    @property
    def done(self) -> bool:
        return bool((self.stage == ST_DONE).all())

    def masks(self):
        v, B, n = self.v, self.B, self.n
        legal = np.zeros((B, v.size), dtype=bool)
        decision = np.isin(self.stage, (ST_OP, ST_I, ST_J))
        rows = np.arange(B)
        # op stage
        s = self.stage == ST_OP
        if s.any():
            budget_left = np.array([len(o) < self.t_max for o in self.ops])
            ops_ok = s & budget_left
            legal[ops_ok, :3] = True
            legal[s, v.STOP] = True
        # cell stages
        nonempty = self.cells >= 0
        for st in (ST_I, ST_J):
            s = self.stage == st
            if not s.any():
                continue
            kinds = self.kind
            allowed = np.ones((B, 2 * n), dtype=bool)
            if st == ST_I:
                # compare: first cell must be non-empty; swap/move-destination: any cell
                allowed &= np.where((kinds == v.OP[CMP])[:, None], nonempty, True)
            else:
                allowed &= np.where((kinds == v.OP[SWAP])[:, None], True, nonempty)
                allowed[rows, self.pi] = False          # j != i
            allowed &= s[:, None]
            r = np.repeat(rows, 2 * n).reshape(B, 2 * n)
            legal[r[allowed], self.cell_tok[allowed]] = True
        # forced tokens
        f = ~decision
        legal[rows[f], self.forced[f]] = True
        return legal, decision

    def step(self, tok: np.ndarray) -> None:
        v, n = self.v, self.n
        tok = np.asarray(tok, dtype=np.int64)
        self.steps.append(tok.copy())
        for r in range(self.B):
            st, t = self.stage[r], int(tok[r])
            if st == ST_DONE:
                continue
            if st == ST_OUT:
                self.stage[r] = ST_OP
                self.forced[r] = v.PAD
            elif st == ST_OP:
                if t == v.STOP:
                    self.stage[r] = ST_DONE
                else:
                    self.kind[r] = t
                    self.stage[r] = ST_I
            elif st == ST_I:
                self.pi[r] = v.token_cell(t, n, int(self.shifts[r]))
                self.stage[r] = ST_J
            elif st == ST_J:
                i, j = int(self.pi[r]), v.token_cell(t, n, int(self.shifts[r]))
                kind = v.KIND[int(self.kind[r])]
                c = self.cells[r]
                if kind == CMP:
                    a, bb = self.vals[r, c[i]], self.vals[r, c[j]]
                    o = "<" if a < bb else (">" if a > bb else "=")   # as sortenv.machine records it
                    self.ops[r].append((CMP, i, j, o))
                    self.forced[r] = v.OUTCOME[o]
                    self.stage[r] = ST_OUT
                else:
                    if kind == SWAP:
                        c[i], c[j] = c[j], c[i]
                    else:
                        c[i] = c[j]
                    self.ops[r].append((kind, i, j))
                    self.stage[r] = ST_OP

    def tokens(self) -> np.ndarray:
        """(B, L) token array: prefix followed by every step so far."""
        if not self.steps:
            return self.prefix.copy()
        return np.concatenate([self.prefix, np.stack(self.steps, axis=1)], axis=1)


def teacher_force(vocab: Vocab, x: Sequence[int], ops: Sequence[tuple], b: int, t_max: int):
    """Replay an expert trajectory through RolloutState; returns (ok, first_illegal_position).

    Used by tests: every expert token must be legal under the masks.
    """
    n = len(x)
    toks = vocab.encode(n, ops, b)
    st = RolloutState(vocab, [x], n, b, t_max)
    for p in range(PREFIX_LEN, len(toks)):
        legal, _ = st.masks()
        if not legal[0, toks[p]]:
            return False, p
        st.step(np.array([toks[p]]))
    return st.done and st.ops[0] == [tuple(o) for o in ops], None


def make_splits(train_spec: Dict, eval_spec: List[dict], seed: int) -> Dict[int, Dict[str, list]]:
    """Disjoint input splits per n.

    train_spec[n]: {mode: all} | {mode: fraction, train: f} | {mode: sample, train: k, heldout: h}
    Lengths in eval_spec with split 'ood' (not in train_spec) get random inputs.
    Inputs are permutations of 1..n (only the order type matters in
    comparison-oracle mode). Returns {n: {"train": [...], "heldout": [...], "ood": [...]}}.
    """
    out: Dict[int, Dict[str, list]] = {}
    for n, spec in sorted(((int(k), v) for k, v in train_spec.items())):
        rng = np.random.default_rng([seed, 7919, n])
        mode = spec["mode"]
        if mode == "all":
            tr = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
            he: list = []
        elif mode == "fraction":
            if n > 9:
                raise ValueError("fraction mode enumerates n!; use mode: sample for n > 9")
            allp = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
            idx = rng.permutation(len(allp))
            k = int(round(float(spec["train"]) * len(allp)))
            tr, he = [allp[i] for i in idx[:k]], [allp[i] for i in idx[k:]]
        elif mode == "sample":
            k, h = int(spec["train"]), int(spec.get("heldout", 0))
            if k + h > math.factorial(n):
                raise ValueError(f"n={n}: {k}+{h} distinct inputs requested, only {math.factorial(n)} exist")
            seen, lst = set(), []
            while len(lst) < k + h:
                p = tuple(int(v) for v in rng.permutation(n) + 1)
                if p not in seen:
                    seen.add(p)
                    lst.append(p)
            tr, he = lst[:k], lst[k:]
        else:
            raise ValueError(f"unknown split mode {mode}")
        out[n] = {"train": tr, "heldout": he, "ood": []}
    for spec in eval_spec:
        n = int(spec["n"])
        if spec.get("split") == "ood":
            if n in out and out[n]["train"]:
                raise ValueError(f"n={n} is a training length; use split heldout, not ood")
            cnt = int(spec.get("count", 1000))
            if len(out.get(n, {}).get("ood", [])) < cnt:
                out.setdefault(n, {"train": [], "heldout": [], "ood": []})["ood"] = ood_inputs(seed, n, cnt)
    return out


def ood_inputs(seed: int, n: int, count: int) -> list:
    """Deterministic distinct random inputs of an unseen length (prefix-stable in count)."""
    rng = np.random.default_rng([seed, 104729, n])
    seen, lst = set(), []
    while len(lst) < min(count, math.factorial(n)):
        p = tuple(int(v) for v in rng.permutation(n) + 1)
        if p not in seen:
            seen.add(p)
            lst.append(p)
    return lst


def eval_inputs(splits: Dict[int, Dict[str, list]], spec: dict, seed: int = 0) -> list:
    """Inputs of one evaluation set: split 'all' = train + heldout (all of n! for n <= 6).

    An 'ood' set missing from the saved splits is generated with ood_inputs(seed, ...).
    """
    n = int(spec["n"])
    if spec["split"] == "ood" and len(splits.get(n, {}).get("ood", [])) < int(spec.get("count", 1000)):
        return ood_inputs(seed, n, int(spec.get("count", 1000)))
    s = splits[n]
    xs = s["train"] + s["heldout"] if spec["split"] == "all" else list(s[spec["split"]])
    if spec["split"] == "all":
        xs = sorted(xs)
    if "count" in spec and spec["split"] != "all":
        xs = xs[: int(spec["count"])]
    return xs


def splits_to_json(splits) -> dict:
    return {str(n): {k: [list(x) for x in v] for k, v in d.items()} for n, d in splits.items()}


def splits_from_json(d) -> Dict[int, Dict[str, list]]:
    return {int(n): {k: [tuple(x) for x in v] for k, v in s.items()} for n, s in d.items()}


def array_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]
