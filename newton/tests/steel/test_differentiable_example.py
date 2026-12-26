# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The ``steel_diff_push`` example: tape gradients of a pusher force sequence through contact.

A sphere on a prismatic joint pushes a free box that slides on the ground. The tests compare the tape gradient of
the example's loss along its own direction with a central difference of the forward rollout.
"""

import contextlib
import itertools
import logging
import types
import unittest

import numpy as np
import warp as wp

from newton.examples.steel import example_steel_diff_push as push
from newton.tests.unittest_utils import add_function_test, get_test_devices
from newton.viewer import ViewerNull

# Central-difference step [N] along the unit gradient direction of the 30 forces. With the unrolled adjoint the
# relative error is 2e-4 to 4e-4 at steps of 1e-1, 1e-2 and 3e-3 on CPU (float32 rollout), so 1e-2 is a margin of
# about 25 times over the measured error, and far below the 0.09 to 0.12 error of the implicit adjoint here.
_EPS = 1.0e-2
_RTOL = 1.0e-2


@contextlib.contextmanager
def _quiet_example():
    """Hide the example's progress log, which the test harness reports as unexpected output."""
    level = push.logger.level
    push.logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        push.logger.setLevel(level)


def _example(device, adjoint):
    with wp.ScopedDevice(device):
        return push.Example(ViewerNull(), types.SimpleNamespace(adjoint=adjoint))


def _check_gradient(test, device, adjoint):
    with wp.ScopedDevice(device), _quiet_example():
        example = _example(device, adjoint)
        analytic, fd = example.check_grad(_EPS)
    test.assertTrue(np.isfinite(analytic) and np.isfinite(fd))
    # The box must move: a gradient near zero would pass any relative bound.
    test.assertGreater(abs(fd), 1.0e-3)
    test.assertLess(abs(analytic - fd), _RTOL * abs(fd), f"tape {analytic:.6e} central difference {fd:.6e}")


def test_example_unrolled_gradient(test, device):
    """The recommended unrolled adjoint agrees with central differences of the default step."""
    _check_gradient(test, device, "unrolled")


def test_example_implicit_gradient(test, device):
    """Known issue: the implicit adjoint cannot set how the pusher's friction and the ground share the box's load.

    The split sets the sliding box's friction budget, and the forward's split comes from the path of its sweeps.
    The gradient is about 10 % too small on a converged forward; world diagnostics flag it with
    ``DifferentiableDiagnostics.IMPLICIT_UNDETERMINED`` (test_differentiable_load_coupling).
    """
    _check_gradient(test, device, "implicit")


def test_example_training_reduces_loss(test, device):
    """Three Adam steps on the tape gradient reduce the loss and move the box toward the target."""
    with wp.ScopedDevice(device), _quiet_example():
        example = _example(device, "unrolled")
        for _ in range(3):
            example.step()
        final_x = float(example.states[-1].joint_q.numpy()[push.BOX_X_COORD])
    losses = example.loss_history
    test.assertTrue(all(b < a for a, b in itertools.pairwise(losses)), losses)
    test.assertGreater(final_x, 0.03)


def test_example_taped_forward_is_default_step(test, device):
    """The taped production forward gives the same final state, bitwise, as the untaped default step."""
    for adjoint in ("unrolled", "implicit"):
        with wp.ScopedDevice(device):
            example = _example(device, adjoint)
            example.gradient()
            taped = example.states[-1].joint_q.numpy().copy()
            example.forward()
            untaped = example.states[-1].joint_q.numpy()
        np.testing.assert_array_equal(taped, untaped, err_msg=adjoint)


class TestSteelDifferentiableExample(unittest.TestCase):
    pass


devices = get_test_devices()
for _test in (
    test_example_unrolled_gradient,
    test_example_implicit_gradient,
    test_example_training_reduces_loss,
    test_example_taped_forward_is_default_step,
):
    add_function_test(TestSteelDifferentiableExample, _test.__name__, _test, devices=devices)

# Track the implicit adjoint's load-coupling error: an unexpected success means it was fixed.
for _name, _method in list(vars(TestSteelDifferentiableExample).items()):
    if _name.startswith("test_example_implicit_gradient"):
        setattr(TestSteelDifferentiableExample, _name, unittest.expectedFailure(_method))


if __name__ == "__main__":
    unittest.main()
