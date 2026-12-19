"""Instrumented array machine for sorting trajectories.

Cells 0..n-1 form the main array; cells n..2n-1 form an auxiliary buffer
(used by merge sort). Each cell holds an element identity (an index into the
input vector x) or None. A trajectory is the sequence of primitive operations
issued on the machine:

    ("C", i, j, outcome)   compare cells i and j; outcome in {"<", ">", "="}
    ("S", i, j)            swap the contents of cells i and j
    ("M", i, j)            move (copy) the element of cell j into cell i

Operations refer to cell indices only, never to values. This is a documented
deviation from prop_enh.tex, which listed write(i, v): a value-carrying write
lets a trajectory place sorted(x) directly and is not a comparison-based
operation (see docs/environment.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

CMP, SWAP, MOV = "C", "S", "M"


class OpBudgetExceeded(Exception):
    """Raised when an algorithm tries to issue more operations than allowed.

    Used to stop an algorithm after m operations (sequencing composition).
    """


class InvalidOperation(Exception):
    """Raised when an operation is ill-formed (index out of range, empty cell)."""


class Machine:
    """Array machine that records every primitive operation."""

    def __init__(self, x: Sequence, budget: Optional[int] = None):
        self.x = tuple(x)
        self.n = len(self.x)
        self.cells: list = list(range(self.n)) + [None] * self.n
        self.ops: list = []
        self.budget = budget

    # -- helpers ---------------------------------------------------------
    def _charge(self) -> None:
        if self.budget is not None and len(self.ops) >= self.budget:
            raise OpBudgetExceeded

    def _check(self, i: int) -> None:
        if not (0 <= i < 2 * self.n):
            raise InvalidOperation(f"cell {i} out of range")

    def value(self, i: int):
        self._check(i)
        e = self.cells[i]
        if e is None:
            raise InvalidOperation(f"cell {i} is empty")
        return self.x[e]

    # -- primitive operations ---------------------------------------------
    def less(self, i: int, j: int) -> bool:
        """Compare cells i and j; return True iff value(i) < value(j)."""
        self._charge()
        a, b = self.value(i), self.value(j)
        out = "<" if a < b else (">" if a > b else "=")
        self.ops.append((CMP, i, j, out))
        return a < b

    def swap(self, i: int, j: int) -> None:
        self._charge()
        self._check(i)
        self._check(j)
        self.cells[i], self.cells[j] = self.cells[j], self.cells[i]
        self.ops.append((SWAP, i, j))

    def move(self, dst: int, src: int) -> None:
        self._charge()
        self._check(dst)
        self._check(src)
        if self.cells[src] is None:
            raise InvalidOperation(f"move from empty cell {src}")
        self.cells[dst] = self.cells[src]
        self.ops.append((MOV, dst, src))


@dataclass
class ReplayResult:
    """Outcome of replaying a trajectory on an input."""

    well_formed: bool
    sorted_permutation: bool
    certified: bool
    comparisons: int
    writes: int
    error: Optional[str] = None
    missing_certificate_pairs: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        """Default validity: well formed, sorted permutation, certified."""
        return self.well_formed and self.sorted_permutation and self.certified


def replay(x: Sequence, ops: Sequence[tuple]) -> ReplayResult:
    """Replay a trajectory on x and check validity.

    Validity (docs/environment.md) requires:
      1. every operation is well formed and every recorded comparison outcome
         matches the true outcome on x;
      2. the main array ends as a permutation of the input elements, in
         non-decreasing order;
      3. certificate: every pair of elements adjacent in the final order was
         compared directly. Any correct comparison sort must compare these
         pairs (otherwise exchanging their values yields the same outcomes
         and a wrong output), so this is necessary for an always-correct
         comparison-based procedure.
    """
    n = len(x)
    cells: list = list(range(n)) + [None] * n
    comparisons = writes = 0
    compared: set = set()

    def bad(msg: str) -> ReplayResult:
        return ReplayResult(False, False, False, comparisons, writes, msg)

    for op in ops:
        kind = op[0]
        if kind == CMP:
            if len(op) != 4:
                return bad(f"malformed comparison {op}")
            _, i, j, out = op
            if not (0 <= i < 2 * n and 0 <= j < 2 * n):
                return bad(f"index out of range in {op}")
            if cells[i] is None or cells[j] is None:
                return bad(f"comparison with empty cell in {op}")
            a, b = x[cells[i]], x[cells[j]]
            true_out = "<" if a < b else (">" if a > b else "=")
            if out != true_out:
                return bad(f"wrong outcome in {op}")
            compared.add(frozenset((cells[i], cells[j])))
            comparisons += 1
        elif kind == SWAP:
            if len(op) != 3:
                return bad(f"malformed swap {op}")
            _, i, j = op
            if not (0 <= i < 2 * n and 0 <= j < 2 * n):
                return bad(f"index out of range in {op}")
            cells[i], cells[j] = cells[j], cells[i]
            writes += 2
        elif kind == MOV:
            if len(op) != 3:
                return bad(f"malformed move {op}")
            _, i, j = op
            if not (0 <= i < 2 * n and 0 <= j < 2 * n):
                return bad(f"index out of range in {op}")
            if cells[j] is None:
                return bad(f"move from empty cell in {op}")
            cells[i] = cells[j]
            writes += 1
        else:
            return bad(f"unknown operation {op}")

    main = cells[:n]
    is_perm = sorted(e for e in main if e is not None) == list(range(n)) and None not in main
    is_sorted = is_perm and all(x[main[k]] <= x[main[k + 1]] for k in range(n - 1))
    missing = []
    if is_sorted:
        for k in range(n - 1):
            if frozenset((main[k], main[k + 1])) not in compared:
                missing.append((main[k], main[k + 1]))
    return ReplayResult(
        well_formed=True,
        sorted_permutation=is_sorted,
        certified=is_sorted and not missing,
        comparisons=comparisons,
        writes=writes,
        missing_certificate_pairs=missing,
    )


def cost_counts(ops: Sequence[tuple]) -> tuple[int, int]:
    """Return (comparisons, writes) of a trajectory (swap = 2 writes, move = 1)."""
    c = sum(1 for op in ops if op[0] == CMP)
    w = sum(2 if op[0] == SWAP else 1 for op in ops if op[0] in (SWAP, MOV))
    return c, w
