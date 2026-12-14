"""PPD mathematical and boundary tests. Requires only PyTorch."""
import sys
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DSKDv2/code"))
from ppd import prefix_layout, prefix_terms, response_boundaries, shared_indices


class PrefixTests(unittest.TestCase):
    def test_offset_intersection_and_shift(self):
        # Last prompt tokens are the response anchors, independently for each LM.
        s = response_boundaries([(0, 1), (1, 3), (3, 5), (5, 6), (6, 8)], 4, 12)
        t = response_boundaries([(0, 3), (3, 5), (5, 8)], 2, 12)
        self.assertEqual(shared_indices(s, t).tolist(), [[3, 1], [5, 2], [6, 3], [8, 4]])

    def test_unicode_and_truncation(self):
        # One character is split into two tokens. A cut inside it is not a prefix.
        offsets = [(0, 1), (0, 1), (1, 2), (2, 2)]
        self.assertEqual(response_boundaries(offsets, 2, 4), {0: 1})
        self.assertEqual(response_boundaries(offsets, 2, 5), {0: 1, 1: 3})
        self.assertEqual(response_boundaries(offsets, 2, 8), {0: 1, 1: 3, 2: 4})
        self.assertEqual(shared_indices({}, {}).shape, (0, 2))

    def test_direct_cosine_and_gradient(self):
        torch.manual_seed(123)
        s = torch.randn(3, 7, 5, requires_grad=True)
        t = torch.randn_like(s)
        lengths = [7, 4, 2]
        valid = torch.arange(7) < torch.tensor(lengths)[:, None]
        for mode, stride in [("paired", 1), ("multiscale", 2), ("single", 1), ("separate", 1)]:
            with self.subTest(mode=mode):
                previous, usable = prefix_layout(valid, mode, stride)
                sums, counts = prefix_terms(s, t, previous, usable, mode)
                expected = []
                for i, length in enumerate(lengths):
                    h = stride if length >= 2 * stride + 1 else 1
                    ds = s[i, h:length] - s[i, :length-h]
                    dt = t[i, h:length] - t[i, :length-h]
                    if mode in ("paired", "multiscale"):
                        ds = torch.cat((ds[:-h], ds[h:]), dim=-1)
                        dt = torch.cat((dt[:-h], dt[h:]), dim=-1)
                    cost = 1 - F.cosine_similarity(ds, dt, dim=-1)
                    if mode == "separate":
                        cost = (cost[:-h] + cost[h:]) / 2
                    self.assertEqual(counts[i].item(), len(cost))
                    expected.append(cost.sum())
                expected = torch.stack(expected)
                torch.testing.assert_close(sums, expected)
                grad = torch.autograd.grad(sums.sum(), s)[0]
                torch.testing.assert_close(grad, torch.autograd.grad(expected.sum(), s)[0])
                self.assertEqual(grad[~valid].count_nonzero(), 0)

    def test_relative_magnitude_and_scale(self):
        s = torch.tensor([[[0.], [3.], [4.]]])
        t = torch.tensor([[[0.], [1.], [4.]]])
        previous, usable = prefix_layout(torch.ones(1, 3, dtype=torch.bool), "paired", 1)
        separate = prefix_terms(s, t, previous, usable, "separate")[0]
        paired = prefix_terms(s, t, previous, usable)[0]
        self.assertAlmostEqual(separate.item(), 0)
        self.assertAlmostEqual(paired.item(), .4, places=6)
        torch.testing.assert_close(paired, prefix_terms(2 * s + 1, t, previous, usable)[0])

    def test_short_zero_and_empty_are_finite(self):
        for n in (0, 1, 2, 5):
            valid = torch.ones(2, n, dtype=torch.bool)
            s = torch.zeros(2, n, 3, dtype=torch.bfloat16, requires_grad=True)
            t = torch.zeros_like(s)
            previous, usable = prefix_layout(valid, "paired", 1)
            sums, counts = prefix_terms(s, t, previous, usable)
            self.assertEqual(counts.sum(), 0)
            self.assertEqual(sums.sum(), 0)
            self.assertTrue(torch.isfinite(torch.autograd.grad(sums.sum(), s)[0]).all())


if __name__ == "__main__":
    unittest.main()
