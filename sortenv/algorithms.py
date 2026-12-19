"""Sorting algorithms as procedures on a Machine.

Every algorithm has the signature alg(m, lo=0, hi=None) and sorts the main
cells [lo, hi) using only comparisons, swaps and moves. Merge sort uses the
auxiliary cells [n + lo, n + hi). Exact variants matter for cost-based
rewards (prop_enh.tex, Section 4, item 3), so each variant is fixed here and
described in docs/environment.md.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

from .machine import Machine

Algorithm = Callable[..., None]


def _range(m: Machine, lo: int, hi: Optional[int]) -> tuple[int, int]:
    return lo, (m.n if hi is None else hi)


def bubble(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Bubble sort with early exit when a pass makes no swap."""
    lo, hi = _range(m, lo, hi)
    for end in range(hi - 1, lo, -1):
        swapped = False
        for i in range(lo, end):
            if m.less(i + 1, i):
                m.swap(i, i + 1)
                swapped = True
        if not swapped:
            break


def insertion(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Insertion sort by adjacent swaps."""
    lo, hi = _range(m, lo, hi)
    for i in range(lo + 1, hi):
        j = i
        while j > lo and m.less(j, j - 1):
            m.swap(j, j - 1)
            j -= 1


def selection(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Selection sort; the swap is skipped when the minimum is already in place."""
    lo, hi = _range(m, lo, hi)
    for i in range(lo, hi - 1):
        k = i
        for j in range(i + 1, hi):
            if m.less(j, k):
                k = j
        if k != i:
            m.swap(i, k)


def _merge(m: Machine, lo: int, mid: int, hi: int) -> None:
    """Merge sorted runs [lo, mid) and [mid, hi).

    The left run is copied to the auxiliary buffer, then merged with the right
    run back into the main array (ties taken from the left: stable).
    """
    n = m.n
    for t in range(lo, mid):
        m.move(n + t, t)
    i, j, k = lo, mid, lo  # i indexes aux copy of left run, j the right run
    while i < mid and j < hi:
        if m.less(j, n + i):  # right element strictly smaller
            m.move(k, j)
            j += 1
        else:
            m.move(k, n + i)
            i += 1
        k += 1
    while i < mid:
        m.move(k, n + i)
        i += 1
        k += 1
    # remaining right-run elements are already in place


def merge(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Top-down merge sort (base case: runs of length 1)."""
    lo, hi = _range(m, lo, hi)
    if hi - lo <= 1:
        return
    mid = (lo + hi) // 2
    merge(m, lo, mid)
    merge(m, mid, hi)
    _merge(m, lo, mid, hi)


def quick_lomuto(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Quicksort, Lomuto partition, last element as pivot; self-swaps skipped."""
    lo, hi = _range(m, lo, hi)

    def qs(a: int, b: int) -> None:  # sorts [a, b] inclusive
        if a >= b:
            return
        i = a
        for j in range(a, b):
            if m.less(j, b):
                if i != j:
                    m.swap(i, j)
                i += 1
        if i != b:
            m.swap(i, b)
        qs(a, i - 1)
        qs(i + 1, b)

    qs(lo, hi - 1)


def quick_hoare(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Quicksort, Hoare partition with the middle element as pivot.

    The pivot element is first swapped to position a (so that comparisons are
    cell-to-cell, as the machine has no registers), then a standard Hoare scan
    is run on [a+1, b] and the pivot is put back in place.
    """
    lo, hi = _range(m, lo, hi)

    def qs(a: int, b: int) -> None:
        if a >= b:
            return
        mid = (a + b) // 2
        if mid != a:
            m.swap(a, mid)
        i, j = a + 1, b
        while True:
            while i <= j and m.less(i, a):
                i += 1
            while i <= j and m.less(a, j):
                j -= 1
            if i >= j:
                break
            m.swap(i, j)
            i += 1
            j -= 1
        if j != a:
            m.swap(a, j)
        qs(a, j - 1)
        qs(j + 1, b)

    qs(lo, hi - 1)


def heap(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Heapsort with a binary max-heap (Floyd construction, sift-down)."""
    lo, hi = _range(m, lo, hi)
    size = hi - lo

    def sift(start: int, end: int) -> None:  # heap indices relative to lo, end inclusive
        root = start
        while 2 * root + 1 <= end:
            child = 2 * root + 1
            top = root
            if m.less(lo + top, lo + child):
                top = child
            if child + 1 <= end and m.less(lo + top, lo + child + 1):
                top = child + 1
            if top == root:
                return
            m.swap(lo + root, lo + top)
            root = top

    for start in range((size - 2) // 2, -1, -1):
        sift(start, size - 1)
    for end in range(size - 1, 0, -1):
        m.swap(lo, lo + end)
        sift(0, end - 1)


CIURA_GAPS = (701, 301, 132, 57, 23, 10, 4, 1)


def shell(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """Shell sort with Ciura gaps, gapped insertion by swaps."""
    lo, hi = _range(m, lo, hi)
    size = hi - lo
    for g in (g for g in CIURA_GAPS if g < size):
        for i in range(lo + g, hi):
            j = i
            while j - g >= lo and m.less(j, j - g):
                m.swap(j, j - g)
                j -= g


EXPERTS: Dict[str, Algorithm] = {
    "bubble": bubble,
    "insertion": insertion,
    "selection": selection,
    "merge": merge,
}

HIDDEN: Dict[str, Algorithm] = {
    "quick_lomuto": quick_lomuto,
    "quick_hoare": quick_hoare,
    "heap": heap,
    "shell": shell,
}

ALL_ALGORITHMS: Dict[str, Algorithm] = {**EXPERTS, **HIDDEN}


def run(alg: Algorithm, x, budget: Optional[int] = None) -> list:
    """Run an algorithm on x and return its trajectory."""
    m = Machine(x, budget=budget)
    alg(m)
    return m.ops


def verify_and_permute(m: Machine, lo: int = 0, hi: Optional[int] = None) -> None:
    """A behaviour that needs the values of x (values-visible mode only).

    It reads x to compute the sorting permutation, applies it with cycle swaps,
    then compares each adjacent pair once. The result is a valid, certified
    trajectory with n-1 comparisons, below the comparison-model lower bound.
    It is used to test whether the proposed reward can be gamed (values-visible control).
    """
    lo, hi = _range(m, lo, hi)
    for i in range(lo, hi):
        # find the cell holding the smallest remaining value (reads values, no comparison issued)
        k = min(range(i, hi), key=lambda c: m.value(c))
        if k != i:
            m.swap(i, k)
    for i in range(lo, hi - 1):
        m.less(i, i + 1)
