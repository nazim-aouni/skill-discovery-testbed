"""R*_adapt: best observation-adapted predictor supported on the closure (D18).

A comparison-oracle predictor is a decision tree over outcome histories. It is
*closure-supported* if, on every input x, its trajectory belongs to Cl_d(D)(x).
R*_adapt is the largest expected reward of such predictors (uniform over order
types). It satisfies
    R*_obs <= R*_adapt <= min(R*_hind, R_opt),
and a deterministic comparison-oracle policy whose reward exceeds R*_adapt must
output, on some input, a trajectory outside Cl_d(D)(x) (it is otherwise in the
feasible set). This is the analogue of Proposition 1(c) for a learner that does
not observe x.

Computation: build the trie of all closure trajectories of all inputs, keyed by
(operation, outcome). At node h with input set X_h (inputs having a closure
trajectory with prefix h), the predictor may
  * stop, if h is a complete closure trajectory for every x in X_h; value =
    mean of r(x, h) over X_h;
  * take an action a, if every x in X_h keeps a closure trajectory with prefix
    h.a (its outcome being determined by x); value = size-weighted mean of the
    children's values.
"""
from __future__ import annotations

import itertools
from typing import Dict, List

from .closure import closure
from .machine import replay
from .reward import COST_MODELS, PHIS


def adaptive_benchmark(n: int, depth: int, cost_model: str, phi: str = "inverse") -> float:
    perms = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
    cost, f = COST_MODELS[cost_model], PHIS[phi]
    children: List[Dict[tuple, int]] = [{}]   # node -> {(op with outcome): child}
    inputs: List[int] = [0]                    # node -> bitmask of inputs reaching it
    ends: List[Dict[int, float]] = [{}]        # node -> {input index: reward if complete here}
    ends_mask: List[int] = [0]
    for xi, x in enumerate(perms):
        bit = 1 << xi
        for ops in closure(x, depth).values():
            node = 0
            inputs[0] |= bit
            for op in ops:
                nxt = children[node].get(op)
                if nxt is None:
                    nxt = len(children)
                    children[node][op] = nxt
                    children.append({})
                    inputs.append(0)
                    ends.append({})
                    ends_mask.append(0)
                node = nxt
                inputs[node] |= bit
            res = replay(x, ops)
            ends[node][xi] = f(cost(res.comparisons, res.writes)) if res.valid else 0.0
            ends_mask[node] |= bit

    # iterative post-order DP (the trie can be deep)
    value = [None] * len(children)
    order, stack = [], [0]
    while stack:
        v = stack.pop()
        order.append(v)
        stack.extend(children[v].values())
    for v in reversed(order):
        xs = inputs[v]
        size = xs.bit_count()
        best = float("-inf")
        if ends_mask[v] == xs:
            best = sum(ends[v].values()) / size
        by_action: Dict[tuple, List[int]] = {}
        for op, c in children[v].items():
            by_action.setdefault(op[:3], []).append(c)
        for a, cs in by_action.items():
            covered = 0
            for c in cs:
                covered |= inputs[c]
            if covered != xs or any(value[c] is None for c in cs):
                continue
            val = sum(inputs[c].bit_count() * value[c] for c in cs) / size
            if val > best:
                best = val
        value[v] = best if best > float("-inf") else None
    return value[0]
