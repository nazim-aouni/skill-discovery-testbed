"""Tabular policy-gradient learner in comparison-oracle mode (Tier T3).

The policy is a table of logits over operations, indexed by the full history
(operations and observed comparison outcomes). It is initialised at a smoothed
imitation policy of the experts (or at the uniform legal policy), and trained
with REINFORCE on r(x, y) minus a KL penalty to the reference (imitation)
policy. Exploration uses temperature tau on the logits; evaluation is greedy.
The learner never sees x: only n and outcomes (D12).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import algorithms as A
from .machine import CMP, MOV, SWAP, Machine, replay
from .reward import COST_MODELS, PHIS

STOP = ("STOP",)


class ActionSpace:
    def __init__(self, n: int):
        self.n = n
        cells = range(2 * n)
        self.actions: List[tuple] = []
        for kind in (CMP, SWAP, MOV):
            for i, j in itertools.permutations(cells, 2):
                self.actions.append((kind, i, j))
        self.actions.append(STOP)
        self.index = {a: k for k, a in enumerate(self.actions)}
        self.kind = np.array([a[0] for a in self.actions])
        self.i = np.array([a[1] if len(a) > 1 else -1 for a in self.actions])
        self.j = np.array([a[2] if len(a) > 1 else -1 for a in self.actions])
        self.size = len(self.actions)

    def legal(self, nonempty: np.ndarray) -> np.ndarray:
        ok_i = np.where(self.i >= 0, nonempty[np.clip(self.i, 0, None)], True)
        ok_j = np.where(self.j >= 0, nonempty[np.clip(self.j, 0, None)], True)
        mask = np.ones(self.size, dtype=bool)
        mask[self.kind == CMP] = (ok_i & ok_j)[self.kind == CMP]
        mask[self.kind == MOV] = ok_j[self.kind == MOV]
        return mask


def history_key(ops: Sequence[tuple]) -> tuple:
    return tuple(ops)


def knowledge_key(ops: Sequence[tuple], n: int) -> tuple:
    """Sufficient statistic observable by a comparison-oracle learner:
    the element identity in each cell (tracked from its own operations) and the
    transitive closure of the observed order relations between elements."""
    cells = list(range(n)) + [None] * n
    less = set()
    for op in ops:
        if op[0] == CMP:
            a, b = cells[op[1]], cells[op[2]]
            less.add((a, b) if op[3] == "<" else (b, a))
        elif op[0] == SWAP:
            cells[op[1]], cells[op[2]] = cells[op[2]], cells[op[1]]
        else:
            cells[op[1]] = cells[op[2]]
    changed = True
    while changed:  # transitive closure (n <= 6)
        changed = False
        for (a, b) in list(less):
            for (c, d) in list(less):
                if b == c and (a, d) not in less:
                    less.add((a, d))
                    changed = True
    return (tuple(cells), frozenset(less))


def make_key(state: str, n: int):
    if state == "history":
        return history_key
    if state == "knowledge":
        return lambda ops: knowledge_key(ops, n)
    raise ValueError(state)


def op_to_action(op: tuple) -> tuple:
    return op[:3]


def imitation_counts(n: int, experts: Sequence[str], state: str = "history") -> Dict[tuple, Dict[tuple, int]]:
    """Counts N(s, a) from all order types and the given experts (uniform assignment)."""
    key = make_key(state, n)
    counts: Dict[tuple, Dict[tuple, int]] = {}
    for p in itertools.permutations(range(1, n + 1)):
        for e in experts:
            ops = A.run(A.EXPERTS[e], p)
            for t in range(len(ops) + 1):
                h = key(ops[:t])
                a = op_to_action(ops[t]) if t < len(ops) else STOP
                counts.setdefault(h, {}).setdefault(a, 0)
                counts[h][a] += 1
    return counts


@dataclass
class TabularPolicy:
    space: ActionSpace
    counts: Optional[Dict[tuple, Dict[tuple, int]]]
    smoothing: float
    init: str  # "imitation" or "uniform"
    state: str = "history"  # "history" or "knowledge"
    theta: Dict[tuple, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        self.key = make_key(self.state, self.space.n)

    def ref_logprobs(self, h: tuple, mask: np.ndarray) -> np.ndarray:
        """log pi_ref(.|h): smoothed imitation where h was seen, uniform-legal otherwise."""
        legal = mask.sum()
        p = np.where(mask, 1.0 / legal, 0.0)
        if self.counts is not None and h in self.counts:
            c = self.counts[h]
            tot = sum(c.values())
            emp = np.zeros(self.space.size)
            for a, k in c.items():
                emp[self.space.index[a]] = k / tot
            p = (1 - self.smoothing) * emp + self.smoothing * p
        with np.errstate(divide="ignore"):
            return np.where(mask, np.log(np.maximum(p, 1e-300)), -np.inf)

    def logits(self, h: tuple, mask: np.ndarray) -> np.ndarray:
        th = self.theta.get(h)
        if th is None:
            if self.init == "imitation":
                th = self.ref_logprobs(h, mask).copy()
            else:
                th = np.where(mask, 0.0, -np.inf)
            self.theta[h] = th
        return th


def softmax(z: np.ndarray, tau: float) -> np.ndarray:
    z = z / tau
    z = z - z[np.isfinite(z)].max()
    e = np.where(np.isfinite(z), np.exp(z), 0.0)
    return e / e.sum()


def rollout(policy: TabularPolicy, x: tuple, tau: float, rng: np.random.Generator,
            t_max: int, greedy: bool = False):
    space = policy.space
    m = Machine(x)
    steps = []  # (h, action index, probs, ref_logprob of chosen)
    for _ in range(t_max):
        h = policy.key(m.ops)
        nonempty = np.array([c is not None for c in m.cells])
        mask = space.legal(nonempty)
        z = policy.logits(h, mask)
        if greedy:
            k = int(np.argmax(z))
            probs = None
        else:
            probs = softmax(z, tau)
            k = int(rng.choice(space.size, p=probs))
        a = space.actions[k]
        steps.append((h, k, probs, mask))
        if a == STOP:
            break
        kind, i, j = a
        if kind == CMP:
            m.less(i, j)
        elif kind == SWAP:
            m.swap(i, j)
        else:
            m.move(i, j)
    return m.ops, steps


def episode_reward(x, ops, cost_model: str, phi: str) -> float:
    res = replay(x, ops)
    if not res.valid:
        return 0.0
    return PHIS[phi](COST_MODELS[cost_model](res.comparisons, res.writes))


def train(policy: TabularPolicy, n: int, episodes: int, tau: float, beta: float, lr: float,
          cost_model: str, phi: str, t_max: int, rng: np.random.Generator,
          target_reward=None, log_every: int = 0, log=None) -> List[dict]:
    """REINFORCE with running-mean baseline and running-std normalisation.

    target_reward(x, ops) overrides the task reward (composition control).
    Return per-log-interval statistics.
    """
    perms = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
    base, var = 0.0, 1e-4
    hist = []
    acc_r, acc_n = 0.0, 0
    for ep in range(1, episodes + 1):
        x = perms[rng.integers(len(perms))]
        ops, steps = rollout(policy, x, tau, rng, t_max)
        r = target_reward(x, ops) if target_reward else episode_reward(x, ops, cost_model, phi)
        kl = 0.0
        if beta > 0:
            for h, k, probs, mask in steps:
                lp = math.log(max(probs[k], 1e-300))
                kl += lp - policy.ref_logprobs(h, mask)[k]
        ret = r - beta * kl
        base = 0.99 * base + 0.01 * ret
        var = 0.99 * var + 0.01 * (ret - base) ** 2
        adv = (ret - base) / math.sqrt(var + 1e-8)
        for h, k, probs, mask in steps:
            g = -probs.copy()
            g[k] += 1.0
            th = policy.theta[h]
            upd = lr * adv * g / tau
            th[mask] += upd[mask]
        acc_r += r
        acc_n += 1
        if log_every and ep % log_every == 0:
            hist.append({"episode": ep, "mean_reward": acc_r / acc_n, "table_size": len(policy.theta)})
            if log:
                log(f"  ep {ep}: mean r {acc_r / acc_n:.5f}, table {len(policy.theta)}")
            acc_r, acc_n = 0.0, 0
    return hist


def greedy_trajectories(policy: TabularPolicy, n: int, t_max: int) -> Dict[tuple, list]:
    rng = np.random.default_rng(0)
    return {tuple(p): rollout(policy, tuple(p), 1.0, rng, t_max, greedy=True)[0]
            for p in itertools.permutations(range(1, n + 1))}
