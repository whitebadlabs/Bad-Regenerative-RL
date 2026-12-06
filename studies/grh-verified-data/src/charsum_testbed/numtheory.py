"""Small number-theory helpers for the multiplicative group modulo a prime p."""
from __future__ import annotations


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def prime_factors(n: int) -> list[int]:
    out, d = [], 2
    while d * d <= n:
        if n % d == 0:
            out.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def primitive_root(p: int) -> int:
    """Smallest generator of the nonzero residues modulo the prime p."""
    assert is_prime(p)
    factors = prime_factors(p - 1)
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in factors):
            return g
    raise ValueError("no primitive root found")


def dlog_table(p: int) -> tuple[list[int], list[int]]:
    """Return (exp, log): exp[x] = g^x mod p for x in 0..p-2, and log[a] = x
    with g^x = a for a in 1..p-1 (log[0] is unused and set to -1)."""
    g = primitive_root(p)
    exp = [1] * (p - 1)
    for x in range(1, p - 1):
        exp[x] = exp[x - 1] * g % p
    log = [-1] * p
    for x, a in enumerate(exp):
        log[a] = x
    return exp, log
