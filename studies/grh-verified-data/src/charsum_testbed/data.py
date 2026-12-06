"""Training-set families for the task c = a * b mod p, with a, b in 1..p-1.

Every family returns a sorted list of (a, b) pairs. The held-out set is the
complement inside all (p-1)^2 pairs.
"""
from __future__ import annotations

import random as _random

from .numtheory import dlog_table


def all_pairs(p: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(1, p) for b in range(1, p)]


def random_set(p: int, size: int, seed: int) -> list[tuple[int, int]]:
    rng = _random.Random(seed)
    return sorted(rng.sample(all_pairs(p), size))


def interval_rows(p: int, n: int, offset: int = 0) -> list[tuple[int, int]]:
    """a in offset+1..offset+n, every b."""
    assert offset + n <= p - 1
    return [(a, b) for a in range(offset + 1, offset + n + 1) for b in range(1, p)]


def random_rows(p: int, n: int, seed: int) -> list[tuple[int, int]]:
    """a in a uniform random set of n residues, every b."""
    rng = _random.Random(seed)
    rows = sorted(rng.sample(range(1, p), n))
    return [(a, b) for a in rows for b in range(1, p)]


def subgroup(p: int, index: int) -> list[int]:
    """The subgroup of index `index` in the nonzero residues modulo p."""
    assert (p - 1) % index == 0
    exp, _ = dlog_table(p)
    return sorted(exp[x] for x in range(0, p - 1, index))


def subgroup_rows(p: int, index: int, coset: int = 0) -> list[tuple[int, int]]:
    """a in one coset of the subgroup of the given index, every b.

    coset=0 is the subgroup itself; coset=j is g^j times the subgroup."""
    exp, _ = dlog_table(p)
    rows = sorted(exp[coset] * h % p for h in subgroup(p, index))
    return [(a, b) for a in rows for b in range(1, p)]


def mixed(p: int, index: int, swap_frac: float, seed: int) -> list[tuple[int, int]]:
    """Subgroup rows with a fraction of pairs swapped for random outside pairs.

    The size is unchanged, so the set can be compared with the other families
    at equal size."""
    rng = _random.Random(seed)
    inside = subgroup_rows(p, index)
    inside_set = set(inside)
    outside = [q for q in all_pairs(p) if q not in inside_set]
    k = round(swap_frac * len(inside))
    drop = set(rng.sample(inside, k))
    add = rng.sample(outside, k)
    return sorted([q for q in inside if q not in drop] + add)


def heldout(p: int, train: list[tuple[int, int]]) -> list[tuple[int, int]]:
    s = set(train)
    return [q for q in all_pairs(p) if q not in s]


def build(p: int, family: str, seed: int = 0, **kw) -> list[tuple[int, int]]:
    if family == "random":
        return random_set(p, kw["size"], seed)
    if family == "interval_rows":
        return interval_rows(p, kw["n"], kw.get("offset", 0))
    if family == "random_rows":
        return random_rows(p, kw["n"], seed)
    if family == "subgroup_rows":
        return subgroup_rows(p, kw["index"], kw.get("coset", 0))
    if family == "mixed":
        return mixed(p, kw["index"], kw["swap_frac"], seed)
    raise ValueError(family)
