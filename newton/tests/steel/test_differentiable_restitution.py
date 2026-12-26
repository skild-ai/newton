# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Restitution-coefficient gradients of the differentiable Steel step (``restitution_gradients``)."""

import contextlib
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 240.0
_STEPS = 20


def _build_bouncer(device, worlds=1):
    """A free sphere per world falling onto a shared plane; it bounces once in the rollout."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, restitution=0.5)
    body = world.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()))
    world.add_shape_sphere(body, radius=0.1, cfg=cfg)
    world.add_articulation([world.add_joint_free(parent=-1, child=body)])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


def _bounce(device, restitution, adjoint, *, combine="average", worlds=1, seed=None, options=None, taped=False):
    """Roll a bounce out; return the loss ``q_z + qd_z`` per world and, when taped, the restitution gradient.

    ``seed`` scales each world's loss adjoint (NaN makes a world's backward non-finite).
    """
    model = _build_bouncer(device, worlds)
    model.shape_material_restitution.assign(np.asarray(restitution, dtype=np.float32))
    differentiable_options = steel.DifferentiableOptions(
        pgs_adjoint=adjoint, restitution_gradients=True, implicit_regularization=1.0e-6, **(options or {})
    )
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=differentiable_options,
        iterations=16,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
        enable_restitution=True,
        restitution_combine=combine,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8 * worlds)
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    states[0].joint_qd.assign(np.tile(np.array([0.3, 0.0, -2.0, 0.0, 0.0, 0.0], np.float32), worlds))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    contacts = pipeline.contacts()
    for k in range(_STEPS):
        pipeline.collide(states[k], contacts)
        with tape if (taped) else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], None, contacts, _DT)
    q = states[-1].joint_q.numpy().reshape(worlds, 7)
    qd = states[-1].joint_qd.numpy().reshape(worlds, 6)
    loss = q[:, 2].astype(np.float64) + qd[:, 2]
    if not taped:
        return loss, None
    seeds = np.ones(worlds, np.float32) if seed is None else np.asarray(seed, np.float32)
    seed_q = np.zeros((worlds, 7), np.float32)
    seed_qd = np.zeros((worlds, 6), np.float32)
    seed_q[:, 2] = seeds
    seed_qd[:, 2] = seeds
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(seed_q.reshape(-1), dtype=float, device=device),
            states[-1].joint_qd: wp.array(seed_qd.reshape(-1), dtype=float, device=device),
        }
    )
    return loss, model.shape_material_restitution.grad.numpy().copy()


def test_restitution_coefficient_gradient_matches_finite_difference(test, device):
    """A bouncing sphere's loss gradient in each shape's restitution matches central differences, per combine mode.

    The rebound target ``-e * u_start`` is linear in ``e``, and a shift of 1e-3 does not move the bounce step, so the
    difference is exact up to float32 roundoff of a loss near 1: about 1e-7 / 2e-3 = 5e-5 per sample, a few 1e-4 over
    the rollout. The bound 5e-4 is below 0.05 % of the gradient (about 1.2 to 2.3); before the option the gradient was
    zero. The implicit adjoint uses ``implicit_regularization=1e-6``; the default 1e-2 biases it by about 1 %.
    """
    eps = 1.0e-3
    restitution = [0.4, 0.7]
    for combine in ("average", "min", "max", "multiply"):
        for adjoint in ("unrolled", "truncated", "implicit"):
            _, gradient = _bounce(device, restitution, adjoint, combine=combine, taped=True)
            fd = np.zeros(2)
            for shape in range(2):
                plus, minus = list(restitution), list(restitution)
                plus[shape] += eps
                minus[shape] -= eps
                fd[shape] = (
                    _bounce(device, plus, adjoint, combine=combine)[0][0]
                    - _bounce(device, minus, adjoint, combine=combine)[0][0]
                ) / (2.0 * eps)
            with test.subTest(combine=combine, adjoint=adjoint):
                test.assertGreater(np.abs(fd).max(), 0.9)
                np.testing.assert_allclose(gradient, fd, rtol=0.0, atol=5.0e-4)


def test_restitution_gradient_off_and_clamped(test, device):
    """Without the option the gradient stays zero; a coefficient clamped at one gets none, as differences show."""
    model = _build_bouncer(device)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(pgs_adjoint="unrolled"),
        iterations=16,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    states[0].joint_qd.assign(np.array([0.3, 0.0, -2.0, 0.0, 0.0, 0.0], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    contacts = pipeline.contacts()
    # Without the option the restitution coefficients (they require grad) get no gradient: the first taped step says so.
    with test.assertWarnsRegex(
        newton.NewtonWarning, r"requires_grad: shape_material_restitution \(restitution_gradients=False\)"
    ):
        for k in range(_STEPS):
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], None, contacts, _DT)
    tape.backward(grads={states[-1].joint_qd: wp.array(np.ones(6, np.float32), dtype=float, device=device)})
    test.assertGreater(np.abs(states[0].joint_qd.grad.numpy()).max(), 0.0)
    np.testing.assert_array_equal(model.shape_material_restitution.grad.numpy(), np.zeros(2, np.float32))

    _, gradient = _bounce(device, [1.5, 0.5], "unrolled", combine="min", taped=True)
    test.assertEqual(gradient[0], 0.0)
    test.assertGreater(gradient[1], 0.9)


def test_rejected_world_drops_restitution_gradient(test, device):
    """``zero_nonfinite_adjoints`` drops a diverged world's restitution gradient, also from the shared ground.

    The deferred scatter gives the same values as the scatter without diagnostics. Without the drop, world 1's NaN
    seed would make its sphere's and the ground's gradients NaN.
    """
    options = {"world_diagnostics": True, "zero_nonfinite_adjoints": True}
    restitution = [0.4, 0.6, 0.7]
    for adjoint in ("unrolled", "implicit"):
        _, reference = _bounce(device, restitution, adjoint, worlds=2, seed=[1.0, 1.0], taped=True)
        _, alone = _bounce(device, restitution, adjoint, worlds=2, seed=[1.0, 0.0], taped=True)
        _, deferred = _bounce(device, restitution, adjoint, worlds=2, seed=[1.0, 1.0], options=options, taped=True)
        _, rejected = _bounce(device, restitution, adjoint, worlds=2, seed=[1.0, np.nan], options=options, taped=True)
        with test.subTest(adjoint=adjoint):
            test.assertGreater(reference[0], 0.5)
            test.assertGreater(reference[1], 0.5)
            test.assertEqual(alone[1], 0.0)
            np.testing.assert_allclose(deferred, reference, rtol=1.0e-6, atol=1.0e-9)
            test.assertTrue(np.isfinite(rejected).all(), rejected)
            np.testing.assert_allclose(rejected, alone, rtol=1.0e-6, atol=1.0e-9)


_CHECK_MESSAGE = "writes no complete gradient"
_CHECKED_ARRAYS = ("shape_material_restitution", "shape_material_mu", "body_mass", "body_inertia", "body_com")


def _checked_bounce(device, restitution, options, *, notify=None, raise_on_notify=False, **solver_kwargs):
    """Roll a taped unrolled bounce with the parameter check; return its warnings and the gradients.

    ``notify`` assigns new coefficients after the first taped step and calls ``notify_model_changed``.
    """
    model = _build_bouncer(device)
    model.shape_material_restitution.assign(np.asarray(restitution, dtype=np.float32))
    kwargs = {"iterations": 16, "nesterov_momentum": False, "velocity_limit_mode": "stateless"}
    kwargs.update(friction_anchor_beta=0.0, **solver_kwargs)
    differentiable_options = steel.DifferentiableOptions(pgs_adjoint="unrolled", **options)
    solver = SolverSteel(model, differentiable=True, differentiable_options=differentiable_options, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
    states = [model.state(requires_grad=True) for _ in range(_STEPS + 1)]
    states[0].joint_qd.assign(np.array([0.3, 0.0, -2.0, 0.0, 0.0, 0.0], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    contacts = pipeline.contacts()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for k in range(_STEPS):
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], None, contacts, _DT)
            if k == 0 and notify is not None:
                model.shape_material_restitution.assign(np.asarray(notify, dtype=np.float32))
                if raise_on_notify:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                        except ValueError as error:
                            return [str(error)], None
                    return [], None
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    messages = [str(w.message) for w in caught if _CHECK_MESSAGE in str(w.message)]
    tape.backward(grads={states[-1].joint_qd: wp.array(np.ones(6, np.float32), dtype=float, device=device)})
    gradients = {name: getattr(model, name).grad.numpy().copy() for name in _CHECKED_ARRAYS}
    gradients["joint_qd"] = states[0].joint_qd.grad.numpy().copy()
    gradients["joint_q"] = states[0].joint_q.grad.numpy().copy()
    return messages, gradients


def test_parameter_check_follows_restitution_coefficients(test, device):
    """``restitution_gradients=False`` is reported only while a coefficient can make a contact rebound.

    At zero coefficients no rebound target fires, and the backward with ``restitution_gradients=True`` writes bitwise
    the same gradients as without it, so nothing is missing and the default check stays quiet. With a positive
    coefficient the sphere rebounds, the option changes the restitution gradient from zero to about 1, and the check
    reports it, also after a notification that makes a coefficient positive. A named array is reported at any value.
    """
    without = {"restitution_gradients": False}
    with_gradient = {"restitution_gradients": True}
    found, quiet = _checked_bounce(device, [0.0, 0.0], without)
    test.assertEqual(found, [])
    found, full = _checked_bounce(device, [0.0, 0.0], with_gradient)
    test.assertEqual(found, [])
    for name, value in full.items():
        with test.subTest(name=name):
            np.testing.assert_array_equal(value, quiet[name])
    test.assertGreater(np.abs(full["joint_qd"]).max(), 0.0)

    # A rebound: the gap is real, and the check reports it once.
    found, missing = _checked_bounce(device, [0.4, 0.7], without)
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[0])
    np.testing.assert_array_equal(missing["shape_material_restitution"], np.zeros(2, np.float32))
    found, full = _checked_bounce(device, [0.4, 0.7], with_gradient)
    test.assertEqual(found, [])
    test.assertGreater(np.abs(full["shape_material_restitution"]).min(), 0.9)
    # One positive coefficient is enough under "average"; a negative one clamps to zero.
    found, _ = _checked_bounce(device, [-0.3, 0.5], without)
    test.assertEqual(len(found), 1, found)
    found, _ = _checked_bounce(device, [-0.3, 0.0], without)
    test.assertEqual(found, [])

    # A notification that makes a coefficient positive reports it at the next taped step, once.
    found, _ = _checked_bounce(device, [0.0, 0.0], without, notify=[0.0, 0.6])
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[0])
    # After an earlier warning about another array, the new one is reported in a second warning.
    no_mu = {"restitution_gradients": False, "friction_gradients": False}
    found, _ = _checked_bounce(device, [0.0, 0.0], no_mu, notify=[0.0, 0.6])
    test.assertEqual(len(found), 2, found)
    test.assertNotIn("shape_material_restitution", found[0])
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[1])
    # A notification back to zero and an unchanged report do not warn again.
    found, _ = _checked_bounce(device, [0.4, 0.7], without, notify=[0.0, 0.0])
    test.assertEqual(len(found), 1, found)
    found, _ = _checked_bounce(device, [0.4, 0.7], without, notify=[0.5, 0.2])
    test.assertEqual(len(found), 1, found)

    # Named, it is reported at zero too; restitution off, or the gradient on, is quiet.
    named = {"restitution_gradients": False, "checked_parameters": ("shape_material_restitution",)}
    found, _ = _checked_bounce(device, [0.0, 0.0], named)
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[0])
    found, _ = _checked_bounce(device, [0.4, 0.7], without, enable_restitution=False)
    test.assertEqual(found, [])

    # parameter_check="raise": construction at zero passes, a notification to a positive coefficient raises.
    raising = {"restitution_gradients": False, "parameter_check": "raise"}
    found, _ = _checked_bounce(device, [0.0, 0.0], raising)
    test.assertEqual(found, [])
    found, _ = _checked_bounce(device, [0.0, 0.0], raising, notify=[0.0, 0.0], raise_on_notify=True)
    test.assertEqual(found, [])
    found, _ = _checked_bounce(device, [0.0, 0.0], raising, notify=[0.3, 0.0], raise_on_notify=True)
    test.assertEqual(len(found), 1, found)
    test.assertIn("shape_material_restitution (restitution_gradients=False)", found[0])
    with test.assertRaisesRegex(ValueError, "shape_material_restitution"):
        _checked_bounce(device, [0.4, 0.0], raising)


def test_raising_notification_applies_other_updates(test, device):
    """With ``parameter_check="raise"``, a shape notification that the check rejects still applies every other update
    of the same call (here the body mass) before it raises, as the warning mode does."""
    results = {}
    for mode in ("warn", "raise"):
        model = _build_bouncer(device)
        model.shape_material_restitution.assign(np.zeros(2, dtype=np.float32))
        options = steel.DifferentiableOptions(pgs_adjoint="unrolled", restitution_gradients=False, parameter_check=mode)
        solver = SolverSteel(
            model, differentiable=True, differentiable_options=options, iterations=8, nesterov_momentum=False
        )
        state_in, state_out = model.state(), model.state()
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
        contacts = pipeline.contacts()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, None, contacts, _DT)
        solver._mass_update_requested.zero_()
        model.shape_material_restitution.assign(np.array([0.3, 0.0], dtype=np.float32))
        model.body_mass.assign(model.body_mass.numpy() * 3.0)
        flags = newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if mode == "raise":
                with test.assertRaisesRegex(ValueError, "shape_material_restitution"):
                    solver.notify_model_changed(flags)
            else:
                solver.notify_model_changed(flags)
        results[mode] = (solver._body_I_m.numpy().copy(), solver._mass_update_requested.numpy().copy())
    np.testing.assert_array_equal(results["raise"][0], results["warn"][0])
    np.testing.assert_array_equal(results["raise"][1], results["warn"][1])
    test.assertTrue(np.all(results["raise"][1] == 1))


def test_restitution_gradients_rejects_barrier(test, device):
    with test.assertRaisesRegex(ValueError, "restitution_gradients requires pgs_adjoint other than 'barrier'"):
        steel.DifferentiableOptions(pgs_adjoint="barrier", restitution_gradients=True)


class TestSteelDifferentiableRestitution(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_restitution_coefficient_gradient_matches_finite_difference,
        test_restitution_gradient_off_and_clamped,
        test_rejected_world_drops_restitution_gradient,
        test_parameter_check_follows_restitution_coefficients,
        test_raising_notification_applies_other_updates,
        test_restitution_gradients_rejects_barrier,
    ):
        add_function_test(TestSteelDifferentiableRestitution, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
