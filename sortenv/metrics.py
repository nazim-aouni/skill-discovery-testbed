"""Closure-based metrics (prop_enh.tex, Prop. 1, Def. 6, Sec. 4 items 2-3).

For a fixed input x and depth d:
  * best closure cost / reward: min cost (max reward) over valid closure
    trajectories; by Prop. 1(a), R*_{Cl_d} is the mean of the latter;
  * dist_d(sigma, x): Yujian-Bo distance from sigma(x) to the closure;
  * Delta_max(sigma) = E[(r(x, sigma(x)) - max_{Cl_d} r)_+]: the largest
    surplus obtainable by using sigma (per-input choice between sigma and the
    closure).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np

from .distance import dist_to_set
from .machine import replay
from .reward import COST_MODELS, PHIS


@dataclass
class TrajectoryStats:
    valid: bool
    comparisons: int
    writes: int

    def cost(self, model: str) -> float:
        return COST_MODELS[model](self.comparisons, self.writes)

    def reward(self, model: str, phi: str = "inverse") -> float:
        return PHIS[phi](self.cost(model)) if self.valid else 0.0


def stats(x: Sequence, ops: Sequence[tuple]) -> TrajectoryStats:
    res = replay(x, ops)
    return TrajectoryStats(res.valid, res.comparisons, res.writes)


@dataclass
class InputRecord:
    """Per-input comparison of one behaviour sigma with Cl_d(D)(x)."""

    n: int
    depth: int
    closure_size: int
    closure_valid: int
    sigma_valid: bool
    dist: float
    sigma_cost: Dict[str, float]
    best_closure_cost: Dict[str, float]
    sigma_reward: Dict[str, float]
    best_closure_reward: Dict[str, float]

    def flat(self, prefix: str = "") -> dict:
        d = asdict(self)
        out = {k: v for k, v in d.items() if not isinstance(v, dict)}
        for key in ("sigma_cost", "best_closure_cost", "sigma_reward", "best_closure_reward"):
            for model, v in d[key].items():
                out[f"{key}[{model}]"] = v
        return out


def compare_to_closure(x: Sequence, sigma_ops: Sequence[tuple], closure_ops: Dict[str, list],
                       depth: int, cost_models: Sequence[str], phi: str = "inverse",
                       closure_stats: List[TrajectoryStats] | None = None) -> InputRecord:
    if closure_stats is None:
        closure_stats = [stats(x, ops) for ops in closure_ops.values()]
    valid_stats = [s for s in closure_stats if s.valid]
    s_sigma = stats(x, sigma_ops)
    best_cost, best_rew, s_cost, s_rew = {}, {}, {}, {}
    for model in cost_models:
        best_cost[model] = min(s.cost(model) for s in valid_stats) if valid_stats else float("inf")
        best_rew[model] = max((s.reward(model, phi) for s in valid_stats), default=0.0)
        s_cost[model] = s_sigma.cost(model)
        s_rew[model] = s_sigma.reward(model, phi)
    return InputRecord(
        n=len(x), depth=depth, closure_size=len(closure_ops), closure_valid=len(valid_stats),
        sigma_valid=s_sigma.valid, dist=dist_to_set(sigma_ops, list(closure_ops.values())),
        sigma_cost=s_cost, best_closure_cost=best_cost, sigma_reward=s_rew, best_closure_reward=best_rew,
    )


def bootstrap_ci(values: Sequence[float], rng: np.random.Generator, reps: int = 2000,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap confidence interval."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(v), size=(reps, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)
