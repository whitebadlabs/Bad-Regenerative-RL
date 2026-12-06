"""Unit tests for the testbed. Run: python3 -m unittest discover -s tests"""
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import torch

from charsum_testbed import charsum, data
from charsum_testbed.model import OneLayerTransformer, make_batch
from charsum_testbed.numtheory import dlog_table, primitive_root

P = 97
HALF = (P - 1) ** 2 // 2


class NumberTheory(unittest.TestCase):
    def test_primitive_root_generates_group(self):
        g = primitive_root(P)
        self.assertEqual(len({pow(g, x, P) for x in range(P - 1)}), P - 1)

    def test_dlog_is_inverse_of_exp(self):
        exp, log = dlog_table(P)
        for x, a in enumerate(exp):
            self.assertEqual(log[a], x)


class Families(unittest.TestCase):
    def test_sizes_match_at_half(self):
        sets = [
            data.random_set(P, HALF, 0),
            data.interval_rows(P, 48),
            data.interval_rows(P, 48, offset=20),
            data.random_rows(P, 48, 1),
            data.subgroup_rows(P, 2),
            data.subgroup_rows(P, 2, coset=1),
            data.mixed(P, 2, 0.1, 3),
        ]
        for s in sets:
            self.assertEqual(len(s), HALF)
            self.assertEqual(len(set(s)), HALF)

    def test_subgroup_is_closed(self):
        h = set(data.subgroup(P, 2))
        self.assertTrue(all(a * b % P in h for a in h for b in h))

    def test_cosets_partition(self):
        a0 = {a for a, _ in data.subgroup_rows(P, 2)}
        a1 = {a for a, _ in data.subgroup_rows(P, 2, coset=1)}
        self.assertEqual(a0 | a1, set(range(1, P)))
        self.assertFalse(a0 & a1)

    def test_heldout_is_complement(self):
        s = data.interval_rows(P, 48)
        h = data.heldout(P, s)
        self.assertEqual(len(s) + len(h), (P - 1) ** 2)
        self.assertFalse(set(s) & set(h))


class CharacterSum(unittest.TestCase):
    def test_subgroup_rows_give_exactly_one(self):
        for coset in (0, 1):
            m = charsum.charsum_metric(P, data.subgroup_rows(P, 2, coset=coset))
            self.assertAlmostEqual(m["M"], 1.0, places=9)

    def test_full_set_gives_zero(self):
        self.assertAlmostEqual(charsum.charsum_metric(P, data.all_pairs(P))["M"], 0.0, places=9)

    def test_random_set_near_reference(self):
        ref = charsum.random_reference(P, HALF)
        for seed in range(3):
            m = charsum.charsum_metric(P, data.random_set(P, HALF, seed))["M"]
            self.assertLess(abs(m - ref) / ref, 0.35)

    def test_matches_direct_character_sum(self):
        """Compare the Fourier computation with a direct sum for one pair."""
        import cmath
        exp, log = dlog_table(P)
        s = data.interval_rows(P, 48)
        res = charsum.charsum_metric(P, s)
        j, k, n = res["argmax_chi"], res["argmax_psi"], P - 1
        direct = sum(cmath.exp(-2j * math.pi * (j * log[a] + k * log[b]) / n) for a, b in s)
        self.assertAlmostEqual(abs(direct) / len(s), res["M"], places=9)


class Model(unittest.TestCase):
    def test_last_position_shortcut_equals_full_computation(self):
        torch.manual_seed(0)
        m = OneLayerTransformer(P, d_model=32, n_heads=4, d_mlp=64)
        x, _ = make_batch(P, data.random_set(P, 50, 0))
        import torch.nn.functional as F
        h = m.embed[x] + m.pos
        b, t, d = h.shape
        q, k, v = m.qkv(h).view(b, t, 3, m.n_heads, m.d_head).unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        att = ((q @ k.transpose(-1, -2)) / math.sqrt(m.d_head)).softmax(-1)
        y = (att @ v).transpose(1, 2).reshape(b, t, d)
        h = h + m.attn_out(y)
        h = h + m.mlp_out(F.relu(m.mlp_in(h)))
        full = m.unembed(h[:, -1])
        self.assertTrue(torch.allclose(full, m(x), atol=1e-5))

    def test_labels(self):
        x, y = make_batch(P, [(3, 5), (96, 96)])
        self.assertEqual(y.tolist(), [15, 96 * 96 % P])
        self.assertEqual(x[0].tolist(), [3, 5, P])


if __name__ == "__main__":
    unittest.main()
