"""Project the token embedding onto the Dirichlet character basis.

Order the nonzero residues by discrete logarithm. The discrete Fourier
transform along that axis is the projection onto the characters modulo p.
Frequencies k and (p-1-k) are complex conjugates and are counted together.
"""
from __future__ import annotations

import numpy as np

from .numtheory import dlog_table


def embedding_spectrum(p: int, embed: np.ndarray) -> dict:
    exp, _ = dlog_table(p)
    e = embed[np.array(exp)]                      # (p-1, d), row x is token g^x
    e = e - e.mean(axis=0, keepdims=True)         # drop the trivial character
    power = (np.abs(np.fft.fft(e, axis=0)) ** 2).sum(axis=1)
    n = p - 1
    classes = {}
    for k in range(1, n):
        key = min(k, n - k)
        classes[key] = classes.get(key, 0.0) + float(power[k])
    total = sum(classes.values())
    share = {k: v / total for k, v in classes.items()}
    top = sorted(share.items(), key=lambda kv: -kv[1])
    return {
        "n_classes": len(share),
        "n_above_1pct": sum(1 for v in share.values() if v > 0.01),
        "n_above_5pct": sum(1 for v in share.values() if v > 0.05),
        "top5": [(int(k), round(v, 4)) for k, v in top[:5]],
        "top5_share": round(sum(v for _, v in top[:5]), 4),
    }
