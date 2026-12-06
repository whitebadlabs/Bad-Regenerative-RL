"""Character-sum metric M(S) for a training set S of pairs (a, b).

M(S) = max over pairs of Dirichlet characters (chi, psi) modulo p, not both
trivial, of | sum over (a, b) in S of chi(a) * psi(b) | / |S|.

In discrete-logarithm coordinates the characters are the Fourier basis of the
cyclic group of order p-1, so M(S) is the largest non-constant coefficient of
the two-dimensional discrete Fourier transform of the indicator of S.
"""
from __future__ import annotations

import numpy as np

from .numtheory import dlog_table


def indicator(p: int, pairs) -> np.ndarray:
    _, log = dlog_table(p)
    ind = np.zeros((p - 1, p - 1), dtype=np.float64)
    for a, b in pairs:
        ind[log[a], log[b]] = 1.0
    return ind


def charsum_metric(p: int, pairs) -> dict:
    ind = indicator(p, pairs)
    size = int(ind.sum())
    mag = np.abs(np.fft.fft2(ind))
    mag[0, 0] = 0.0
    j, k = np.unravel_index(int(np.argmax(mag)), mag.shape)
    return {"M": float(mag[j, k] / size), "size": size, "argmax_chi": int(j), "argmax_psi": int(k)}


def random_reference(p: int, size: int) -> float:
    """Approximate M(S) for a uniform random set of the given size."""
    total = (p - 1) ** 2
    density = size / total
    return float(np.sqrt((1.0 - density) * np.log(total) / size))
