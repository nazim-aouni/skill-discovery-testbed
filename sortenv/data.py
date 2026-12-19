"""Input distributions.

Inputs are vectors of distinct integers in {1, ..., V} (prop_enh.tex, Sec. 4,
item 1). Distinct values make comparison outcomes binary, which the
certificate argument and the comparison lower bound assume (docs/environment.md).
"""
from __future__ import annotations

from typing import List

import numpy as np


def random_inputs(n: int, count: int, rng: np.random.Generator, vmax: int = 1000) -> List[tuple]:
    if n > vmax:
        raise ValueError("n must not exceed vmax for distinct values")
    return [tuple(int(v) for v in rng.choice(np.arange(1, vmax + 1), size=n, replace=False))
            for _ in range(count)]
