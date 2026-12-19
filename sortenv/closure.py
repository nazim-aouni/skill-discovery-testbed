"""Expert closure Cl_d(D)(x) for the sorting environment (prop_enh.tex, Def. 4).

Instantiation (docs/environment.md):
  * S(D): the experts are deterministic, so each expert has one skill.
  * Denoising and selection act across contexts; on a fixed input x they add
    no new output, because every skill outputs one trajectory at x.
  * E: each expert's canonical extension (its algorithm run on any length).
    Hence Cl_0(D)(x) = {A(x) : A expert}.
  * C (composition operators, depth 1):
      - seq_m(A, B): run A for its first m operations, then run B from the
        resulting machine state (m = 0..T_A, A and B experts, A = B allowed);
      - nest_b(merge, A): merge sort whose recursion stops at runs of length
        <= b, which are sorted by expert A (b = 2..n-1).
    Strided nesting (insertion sort on gapped subsequences) is NOT included,
    so shell sort is not in this closure (prop_enh.tex, Section 4, item 1).
Depth 2 and beyond are not enumerated (size grows like T^d); see docs/environment.md.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

from .algorithms import EXPERTS, Algorithm, _merge, run
from .machine import Machine, OpBudgetExceeded


def seq(first: Algorithm, second: Algorithm, m_steps: int, x) -> list:
    """seq_m(A, B)(x): first m operations of A, then B from the reached state."""
    mach = Machine(x, budget=m_steps)
    try:
        first(mach)
    except OpBudgetExceeded:
        pass
    mach.budget = None
    second(mach)
    return mach.ops


def nest_merge(base: Algorithm, block: int, x) -> list:
    """nest_b(merge, A)(x): merge sort with base case 'runs of length <= b sorted by A'."""
    mach = Machine(x)

    def ms(lo: int, hi: int) -> None:
        if hi - lo <= block:
            base(mach, lo, hi)
            return
        mid = (lo + hi) // 2
        ms(lo, mid)
        ms(mid, hi)
        _merge(mach, lo, mid, hi)

    ms(0, len(x))
    return mach.ops


def closure(x: Sequence, depth: int, experts: Optional[Dict[str, Algorithm]] = None,
            include_nesting: bool = True) -> Dict[str, list]:
    """Enumerate Cl_depth(D)(x) as a dict name -> trajectory (duplicates removed).

    depth must be 0 or 1.
    """
    if depth not in (0, 1):
        raise ValueError("only depths 0 and 1 are enumerated")
    experts = EXPERTS if experts is None else experts
    out: Dict[str, list] = {}
    seen = set()

    def add(name: str, ops: list) -> None:
        key = tuple(ops)
        if key not in seen:
            seen.add(key)
            out[name] = ops

    base = {name: run(alg, x) for name, alg in experts.items()}
    for name, ops in base.items():
        add(name, ops)
    if depth == 0:
        return out

    for a_name, a_alg in experts.items():
        t_a = len(base[a_name])
        for b_name, b_alg in experts.items():
            for m_steps in range(0, t_a + 1):
                add(f"seq[{a_name}>{b_name}@{m_steps}]", seq(a_alg, b_alg, m_steps, x))
    if include_nesting and "merge" in experts:
        n = len(x)
        for a_name, a_alg in experts.items():
            if a_name == "merge":
                continue
            for block in range(2, n):
                add(f"nest[merge|{a_name},b={block}]", nest_merge(a_alg, block, x))
    return out


def closure_sizes(xs: Iterable[Sequence], depth: int) -> list:
    return [len(closure(x, depth)) for x in xs]
