"""Edit distances between trajectories.

Trajectories are compared at the level of operations: each operation tuple is
one symbol. rho is the Yujian-Bo normalized Levenshtein metric
(prop_enh.tex, Definition 5):

    rho(y, y') = 2 ed(y, y') / (|y| + |y'| + ed(y, y')),  with 0/0 = 0.

A C implementation of Levenshtein is compiled on first use when a C compiler
is available; otherwise a vectorized numpy implementation is used. Both are
tested against each other.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Hashable, Iterable, List, Sequence

import numpy as np

_C_SRC = r"""
#include <stdlib.h>
int lev(const int* a, int n, const int* b, int m) {
    int *prev = (int*)malloc((m + 1) * sizeof(int));
    int *cur = (int*)malloc((m + 1) * sizeof(int));
    for (int j = 0; j <= m; j++) prev[j] = j;
    for (int i = 1; i <= n; i++) {
        cur[0] = i;
        int ai = a[i - 1];
        for (int j = 1; j <= m; j++) {
            int s = prev[j - 1] + (ai != b[j - 1]);
            int d = prev[j] + 1;
            int ins = cur[j - 1] + 1;
            int v = s < d ? s : d;
            cur[j] = v < ins ? v : ins;
        }
        int *t = prev; prev = cur; cur = t;
    }
    int r = prev[m];
    free(prev); free(cur);
    return r;
}
"""

_LIB = None
_LIB_TRIED = False


def _load_c() -> "ctypes.CDLL | None":
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True
    if os.environ.get("SORTENV_NO_C") == "1":
        return None
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        return None
    build = Path(tempfile.gettempdir()) / "sortenv_build"
    build.mkdir(exist_ok=True)
    src, lib = build / "lev.c", build / "liblev.so"
    try:
        if not lib.exists():
            src.write_text(_C_SRC)
            subprocess.run([cc, "-O2", "-shared", "-fPIC", str(src), "-o", str(lib)],
                           check=True, capture_output=True)
        _LIB = ctypes.CDLL(str(lib))
        _LIB.lev.restype = ctypes.c_int
        _LIB.lev.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                             ctypes.POINTER(ctypes.c_int), ctypes.c_int]
    except Exception:
        _LIB = None
    return _LIB


def backend() -> str:
    return "c" if _load_c() is not None else "numpy"


def levenshtein_numpy(a: Sequence[int], b: Sequence[int]) -> int:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    if len(a) < len(b):
        a, b = b, a
    m = len(b)
    idx = np.arange(m + 1)
    prev = idx.copy()
    t = np.empty(m + 1, dtype=np.int64)
    for i, ai in enumerate(a, 1):
        t[0] = i
        np.minimum(prev[:-1] + (b != ai), prev[1:] + 1, out=t[1:])
        # insertions: cur[j] = min_{k<=j} t[k] + (j - k)
        prev = np.minimum.accumulate(t - idx) + idx
    return int(prev[-1])


def levenshtein(a: Sequence[int], b: Sequence[int]) -> int:
    lib = _load_c()
    if lib is None:
        return levenshtein_numpy(a, b)
    aa = np.ascontiguousarray(a, dtype=np.int32)
    bb = np.ascontiguousarray(b, dtype=np.int32)
    pa = aa.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    pb = bb.ctypes.data_as(ctypes.POINTER(ctypes.c_int))
    return int(lib.lev(pa, len(aa), pb, len(bb)))


def yujian_bo(a: Sequence[int], b: Sequence[int]) -> float:
    e = levenshtein(a, b)
    if e == 0:
        return 0.0
    return 2.0 * e / (len(a) + len(b) + e)


class Tokenizer:
    """Maps operation tuples to integer symbols (shared within one comparison)."""

    def __init__(self) -> None:
        self.vocab: Dict[Hashable, int] = {}

    def encode(self, ops: Iterable[tuple]) -> np.ndarray:
        v = self.vocab
        return np.fromiter((v.setdefault(op, len(v)) for op in ops), dtype=np.int32)


def dist_to_set(sigma_ops: Sequence[tuple], closure_ops: List[Sequence[tuple]]) -> float:
    """dist(sigma, x) = min over closure trajectories of rho (Definition 5)."""
    tok = Tokenizer()
    s = tok.encode(sigma_ops)
    best = 1.0
    for ops in closure_ops:
        d = yujian_bo(s, tok.encode(ops))
        if d < best:
            best = d
            if best == 0.0:
                break
    return best
