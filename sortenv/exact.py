"""Exact evaluation over all order types for small n (D15).

Closure behaviours are enumerated by name (no de-duplication), so that each
behaviour b is a fixed procedure whose value R(b) = mean over all n! inputs can
be computed. This gives both benchmarks of D14:
  R*_hind = mean over inputs of max over behaviours of r     (Definition 4, hindsight selector)
  R*_obs  = max over behaviours of mean over inputs of r     (selector sees only n)
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Tuple

import numpy as np

from . import algorithms as A
from .closure import nest_merge, seq
from .machine import replay
from .reward import COST_MODELS, PHIS

Behaviour = Callable[[tuple], list]


def named_behaviours(n: int, depth: int) -> Dict[str, Behaviour]:
    perms = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
    out: Dict[str, Behaviour] = {}
    for name, alg in A.EXPERTS.items():
        out[name] = (lambda alg: (lambda x: A.run(alg, x)))(alg)
    if depth == 0:
        return out
    tmax = {name: max(len(A.run(alg, x)) for x in perms) for name, alg in A.EXPERTS.items()}
    for a_name, a_alg in A.EXPERTS.items():
        for b_name, b_alg in A.EXPERTS.items():
            for m in range(0, tmax[a_name] + 1):
                out[f"seq[{a_name}>{b_name}@{m}]"] = (
                    lambda a, b, m: (lambda x: seq(a, b, m, x)))(a_alg, b_alg, m)
    for a_name, a_alg in A.EXPERTS.items():
        if a_name == "merge":
            continue
        for block in range(2, n):
            out[f"nest[merge|{a_name},b={block}]"] = (
                lambda a, b: (lambda x: nest_merge(a, b, x)))(a_alg, block)
    return out


def evaluate(behaviours: Dict[str, Behaviour], n: int) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Return names, valid[b, x], comparisons[b, x], writes[b, x] over all inputs."""
    perms = [tuple(p) for p in itertools.permutations(range(1, n + 1))]
    names = list(behaviours)
    valid = np.zeros((len(names), len(perms)), dtype=bool)
    comps = np.zeros((len(names), len(perms)), dtype=np.int32)
    writes = np.zeros((len(names), len(perms)), dtype=np.int32)
    for bi, name in enumerate(names):
        for xi, x in enumerate(perms):
            res = replay(x, behaviours[name](x))
            valid[bi, xi], comps[bi, xi], writes[bi, xi] = res.valid, res.comparisons, res.writes
    return names, valid, comps, writes


def rewards(valid: np.ndarray, comps: np.ndarray, writes: np.ndarray, cost_model: str,
            phi: str = "inverse") -> np.ndarray:
    c = np.vectorize(COST_MODELS[cost_model])(comps, writes).astype(float)
    r = np.vectorize(PHIS[phi])(c)
    return np.where(valid, r, 0.0)
