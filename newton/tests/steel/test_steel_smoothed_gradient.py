# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check randomized gradient estimates against analytic expectations."""

import math
import unittest

import numpy as np

from newton.solvers import steel


class TestSmoothedGradient(unittest.TestCase):
    """:func:`steel.smoothed_gradient` on losses with known smoothed gradients (host only)."""

    def test_kink_both_estimators_match(self):
        """``|theta|`` is continuous: both estimators give ``erf(theta / (sigma sqrt 2))``, no bias."""
        sigma = 0.3
        for theta in (-0.2, 0.05, 0.4):
            result = steel.smoothed_gradient(
                lambda x: (float(abs(x[0])), np.sign(x)), np.array([theta]), sigma, 400, estimator="both", rng=1
            )
            expected = math.erf(theta / (sigma * math.sqrt(2.0)))
            with self.subTest(theta=theta):
                self.assertEqual(result.samples, 800)
                self.assertLess(abs(result.first_order[0] - expected), 4.0 * result.standard_error[0] + 1.0e-12)
                self.assertLess(abs(result.zeroth_order[0] - expected), 4.0 * result.zeroth_order_error[0])
                # One component: |N(0, 1)| exceeds 4 with probability 6e-5.
                self.assertLess(result.bias_score, 4.0)
                np.testing.assert_array_equal(result.gradient, result.first_order)

    def test_jump_biases_first_order(self):
        """A unit step has zero tape gradient; the smoothed gradient is the normal density ``phi(theta/sigma)/sigma``."""
        sigma = 0.5
        theta = np.array([0.1, -0.3])
        expected = np.exp(-0.5 * (theta / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))

        def step(x):
            return float(np.sum(x > 0.0)), np.zeros_like(x)

        result = steel.smoothed_gradient(step, theta, sigma, 2000, estimator="both", rng=3)
        np.testing.assert_array_equal(result.first_order, 0.0)
        np.testing.assert_array_less(np.abs(result.zeroth_order - expected), 4.0 * result.zeroth_order_error)
        self.assertGreater(result.bias_score, 10.0)
        zeroth = steel.smoothed_gradient(lambda x: step(x)[0], theta, sigma, 2000, estimator="zeroth_order", rng=3)
        np.testing.assert_array_equal(zeroth.gradient, result.zeroth_order)
        self.assertIsNone(zeroth.first_order)
        self.assertIsNone(zeroth.bias_score)

    def test_arguments(self):
        def fn(x):
            return float(x[0] ** 2)

        for kwargs, message in (
            ({"pairs": 1}, "pairs"),
            ({"pairs": 2.5}, "pairs"),
            ({"pairs": 4, "estimator": "second_order"}, "estimator"),
            ({"pairs": 4, "sigma": 0.0}, "sigma"),
            ({"pairs": 4, "sigma": math.nan}, "sigma"),
            ({"pairs": 4}, "gradient"),
        ):
            args = {"sigma": 0.1, **kwargs}
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, message):
                steel.smoothed_gradient(fn, np.array([0.0]), args.pop("sigma"), args.pop("pairs"), **args)
        # Same seed, same samples: common random numbers across calls.
        a = steel.smoothed_gradient(fn, np.array([0.3]), 0.1, 4, estimator="zeroth_order", rng=7)
        b = steel.smoothed_gradient(fn, np.array([0.3]), 0.1, 4, estimator="zeroth_order", rng=7)
        np.testing.assert_array_equal(a.gradient, b.gradient)
