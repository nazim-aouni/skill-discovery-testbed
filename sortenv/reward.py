"""Cost models and reward (prop_enh.tex, Section 4, item 1).

r(x, y) = 0 if y is not valid on x, and phi(c(y)) otherwise, with phi
decreasing and positive. The default phi(c) = 1 / (1 + c). Whether a hidden
algorithm can produce surplus depends only on the cost ordering, not on phi
(phi is monotone); the magnitude of surplus in reward units depends on phi.
"""
from __future__ import annotations

from typing import Callable, Dict, Sequence

from .machine import ReplayResult, replay

COST_MODELS: Dict[str, Callable[[int, int], float]] = {
    "comparisons": lambda c, w: float(c),
    "writes": lambda c, w: float(w),
    "cmp+writes": lambda c, w: float(c + w),
}

PHIS: Dict[str, Callable[[float], float]] = {
    "inverse": lambda c: 1.0 / (1.0 + c),
}


def cost(res: ReplayResult, model: str) -> float:
    return COST_MODELS[model](res.comparisons, res.writes)


def reward(x: Sequence, ops: Sequence[tuple], model: str, phi: str = "inverse",
           validity: str = "certified") -> float:
    res = replay(x, ops)
    ok = res.valid if validity == "certified" else (res.well_formed and res.sorted_permutation)
    if not ok:
        return 0.0
    return PHIS[phi](cost(res, model))
