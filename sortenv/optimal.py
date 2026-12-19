"""Exact optimum over all comparison-oracle policies (Tier T1).

With distinct values, an input is an order type (a permutation p of 0..n-1,
p[i] = rank of the element initially in cell i), uniform over n!.

A comparison-oracle policy chooses operations from the outcome history. Its
knowledge is the set S of order types consistent with the outcomes so far.
Facts used (docs/environment.md):
  * a trajectory is valid iff the main array ends sorted and certified; the
    certificate holds iff S has shrunk to a single order type (an uncompared
    adjacent pair could be exchanged without changing any outcome);
  * moves and swaps give no information, so an optimal policy compares first
    and then permutes the array with the fewest writes. For a cycle of length
    L >= 2 of the sorting permutation, the fewest writes is min(2(L-1), L+1)
    (swaps, or moves through one buffer cell); each misplaced element needs one
    write and each cycle one extra write unless it is a 2-cycle swapped
    directly (2 writes).
Hence the optimal expected reward is a dynamic program over (S, k), with k
comparisons spent: V(S, k) = phi(k + w(p)) if S = {p}, else the max over cell
pairs (i, j) splitting S of the size-weighted mean of V(S1, k+1), V(S2, k+1).
The same recursion without k gives the minimum mean number of comparisons
(used as a correctness check against known values: 4.667, 6.933, 9.578 for
n = 4, 5, 6).
"""
from __future__ import annotations

import itertools
import sys
from functools import lru_cache
from typing import Callable, Dict, List

from .reward import COST_MODELS, PHIS


def min_writes(p) -> int:
    n, seen, w = len(p), [False] * len(p), 0
    for s in range(n):
        if seen[s]:
            continue
        length, c = 0, s
        while not seen[c]:
            seen[c] = True
            c = p[c]
            length += 1
        if length >= 2:
            w += min(2 * (length - 1), length + 1)
    return w


class OptimalPolicyDP:
    def __init__(self, n: int):
        self.n = n
        self.perms = list(itertools.permutations(range(n)))
        self.full = (1 << len(self.perms)) - 1
        self.pair_masks = []
        for i, j in itertools.combinations(range(n), 2):
            m = 0
            for idx, p in enumerate(self.perms):
                if p[i] < p[j]:
                    m |= 1 << idx
            self.pair_masks.append(m)
        self.writes = [min_writes(p) for p in self.perms]
        sys.setrecursionlimit(10000)

    def min_mean_comparisons(self) -> float:
        masks = self.pair_masks

        @lru_cache(maxsize=None)
        def c(s: int) -> float:
            size = s.bit_count()
            if size == 1:
                return 0.0
            best = float("inf")
            for m in masks:
                s1 = s & m
                s2 = s & ~m
                n1 = s1.bit_count()
                if n1 == 0 or n1 == size:
                    continue
                v = 1.0 + (n1 * c(s1) + (size - n1) * c(s2)) / size
                if v < best:
                    best = v
            return best

        return c(self.full)

    def optimal_reward(self, cost_model: str, phi: str = "inverse") -> float:
        """Max over comparison-oracle policies of E[r] under the cost model."""
        masks, writes = self.pair_masks, self.writes
        cost = COST_MODELS[cost_model]
        f = PHIS[phi]

        @lru_cache(maxsize=None)
        def v(s: int, k: int) -> float:
            size = s.bit_count()
            if size == 1:
                idx = s.bit_length() - 1
                return f(cost(k, writes[idx]))
            best = 0.0
            for m in masks:
                s1 = s & m
                s2 = s & ~m
                n1 = s1.bit_count()
                if n1 == 0 or n1 == size:
                    continue
                val = (n1 * v(s1, k + 1) + (size - n1) * v(s2, k + 1)) / size
                if val > best:
                    best = val
            return best

        out = v(self.full, 0)
        v.cache_clear()
        return out
