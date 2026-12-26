# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction-coefficient gradients of the differentiable Steel step (``DifferentiableOptions.friction_gradients``)."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0


def _build_slider(device, requires_grad=True):
    """Sphere on a prismatic x/y/z chain resting on a plane: one contact with one friction pair."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link_x = builder.add_link(mass=1.0, inertia=inertia)
    link_y = builder.add_link(mass=0.5, inertia=inertia)
    link_z = builder.add_link(mass=0.3, xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    builder.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
    joints = [
        builder.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_prismatic(
            link_y,
            link_z,
            axis=(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_boxes(device, worlds, requires_grad=True):
    """One free box per world on a shared plane: four corner contacts, one patch region."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    box = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()))
    world.add_shape_box(box, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


@wp.kernel
def _slider_loss(q: wp.array[float], qd: wp.array[float], loss: wp.array[float]):
    loss[0] = q[0] + 0.3 * qd[0] - 0.2 * qd[1]


def _slider_rollout(device, mu, adjoint, push, *, combine="average", friction_gradients=True, tape=None, steps=6):
    model = _build_slider(device)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=friction_gradients)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        iterations=64,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
        contact_friction_gap_max=None,
        enable_restitution=False,
        friction_combine=combine,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_qd.assign(np.array([0.05, -0.02, 0.0], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.asarray(push, dtype=np.float32))
    contacts = pipeline.contacts()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        if tape is not None:
            tape.__enter__()
        solver.step(states[k], states[k + 1], control, contacts, _DT)
        if tape is not None:
            tape.__exit__(None, None, None)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    if tape is not None:
        tape.__enter__()
    wp.launch(_slider_loss, 1, inputs=[states[-1].joint_q, states[-1].joint_qd], outputs=[loss], device=device)
    if tape is not None:
        tape.__exit__(None, None, None)
    return loss, model


def test_friction_coefficient_gradient_matches_finite_difference(test, device):
    """A sliding sphere's loss gradient in each shape's coefficient matches central differences, per combine mode.

    Without ``friction_gradients`` the tape leaves ``shape_material_mu.grad`` at zero, as it did before the option.
    """
    mu = [0.5, 0.7]
    eps = 1.0e-3
    for combine in ("average", "min", "max", "multiply"):
        for adjoint in ("unrolled", "truncated", "implicit"):
            for regime, push in (("slide", [60.0, 20.0, 0.0]), ("stick", [2.0, 0.8, 0.0])):
                tape = wp.Tape()
                loss, model = _slider_rollout(device, mu, adjoint, push, combine=combine, tape=tape)
                tape.backward(loss)
                gradient = model.shape_material_mu.grad.numpy()
                fd = np.zeros(2)
                for shape in range(2):
                    values = []
                    for sign in (1.0, -1.0):
                        shifted = list(mu)
                        shifted[shape] += sign * eps
                        values.append(_slider_rollout(device, shifted, adjoint, push, combine=combine)[0].numpy()[0])
                    fd[shape] = (values[0] - values[1]) / (2.0 * eps)
                with test.subTest(combine=combine, adjoint=adjoint, regime=regime):
                    np.testing.assert_allclose(gradient, fd, rtol=0.0, atol=2.0e-5 + 1.0e-3 * np.abs(fd).max())
                    if regime == "slide":
                        test.assertGreater(np.abs(gradient).max(), 0.04)
    tape = wp.Tape()
    loss, model = _slider_rollout(device, mu, "implicit", [60.0, 20.0, 0.0], friction_gradients=False, tape=tape)
    tape.backward(loss)
    np.testing.assert_array_equal(model.shape_material_mu.grad.numpy(), np.zeros(2, np.float32))


def _box_losses(device, mu, adjoint, *, tape=False):
    worlds = 4
    model = _build_boxes(device, worlds)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=True, implicit_regularization=1.0e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=options,
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            friction_anchor_beta=0.2,
            enable_restitution=False,
            articulation_constraint_max=64,
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * worlds)
    settle, steps = 20, 12
    states = [model.state(requires_grad=True) for _ in range(settle + steps + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    joint_f = np.zeros((worlds, 6))
    velocity = np.zeros((worlds, 6))
    # Pushes below, near and above the Coulomb limit on kicked boxes: a patch that comes to rest, and three that slide.
    for world, base in enumerate((6.0, 14.0, 19.0, 30.0)):
        push = base * (1.0 + 0.05 * world)
        joint_f[world] = (push, 0.3 * push, 0.0, 0.0, 0.0, 0.05 * push)
        velocity[world, :2] = (0.01 * (world + 1), -0.005)
    settling, control = model.control(), model.control()
    control.joint_f.assign(joint_f.reshape(-1))
    recording = wp.Tape()
    for k in range(settle + steps):
        if k == settle:
            states[k].joint_qd.assign(states[k].joint_qd.numpy() + velocity.reshape(-1))
            newton.eval_fk(model, states[k].joint_q, states[k].joint_qd, states[k])
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        live = k >= settle
        if tape and live:
            recording.__enter__()
        solver.step(states[k], states[k + 1], control if live else settling, contacts, _DT)
        if tape and live:
            recording.__exit__(None, None, None)
    final = states[-1]
    rng = np.random.default_rng(42)
    weights_q = np.tile(rng.normal(size=7), worlds)
    weights_qd = 0.1 * np.tile(rng.normal(size=6), worlds)
    losses = (final.joint_q.numpy() * weights_q).reshape(worlds, -1).sum(1)
    losses += (final.joint_qd.numpy() * weights_qd).reshape(worlds, -1).sum(1)
    if not tape:
        return losses
    recording.backward(
        grads={
            final.joint_q: wp.array(weights_q.astype(np.float32), device=device),
            final.joint_qd: wp.array(weights_qd.astype(np.float32), device=device),
        }
    )
    return model.shape_material_mu.grad.numpy()


def test_patch_friction_coefficient_gradient_matches_finite_difference(test, device):
    """Friction patches scale each anchor's coefficient by its share; the gradient still reaches the shapes whole.

    Each world's box shape gets its own gradient; the shared ground's is the sum over worlds.
    """
    mu = np.full(5, 0.5)
    boxes, ground = [0, 1, 2, 3], [4]
    # Above 3e-4, one world's step from sliding to rest moves inside the difference.
    eps = 3.0e-4
    for adjoint in ("unrolled", "implicit"):
        gradient = _box_losses(device, mu, adjoint, tape=True)
        for group in (boxes, ground):
            plus, minus = mu.copy(), mu.copy()
            plus[group] += eps
            minus[group] -= eps
            fd = (_box_losses(device, plus, adjoint) - _box_losses(device, minus, adjoint)) / (2.0 * eps)
            tape_value = gradient[group] if group is boxes else gradient[ground].sum()
            expected = fd if group is boxes else fd.sum()
            with test.subTest(adjoint=adjoint, group="boxes" if group is boxes else "ground"):
                np.testing.assert_allclose(tape_value, expected, rtol=1.0e-2, atol=2.0e-4)


def _build_torsion_scene(device, shape):
    """A sphere (one contact) or box (four) floating base carrying a hinged arm, with contact torsion."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    base = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
    if shape == "sphere":
        builder.add_shape_sphere(base, radius=0.1, cfg=cfg)
    else:
        builder.add_shape_box(base, hx=0.2, hy=0.15, hz=0.1, cfg=cfg)
    arm = builder.add_link(
        mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity())
    )
    joints = [
        builder.add_joint_free(parent=-1, child=base),
        builder.add_joint_revolute(
            base,
            arm,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
            axis=(1.0, 0.0, 0.0),
            armature=0.01,
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    set_torsion_radius(model, 0.05)
    return model


@wp.kernel
def _torsion_loss(q: wp.array[float], qd: wp.array[float], loss: wp.array[float]):
    loss[0] = q[0] - 0.5 * q[1] + 0.2 * qd[0] + 0.3 * qd[5]


def _torsion_loss_of(device, shape, spin, mu, adjoint, tape=None):
    model = _build_torsion_scene(device, shape)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=True)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        iterations=32,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    states = [model.state(requires_grad=True) for _ in range(5)]
    states[0].joint_qd.assign(np.array([0.2, 0.1, 0.0, 0.0, 0.0, spin, 0.5], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    for k in range(4):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        if tape is not None:
            tape.__enter__()
        solver.step(states[k], states[k + 1], None, contacts, _DT)
        if tape is not None:
            tape.__exit__(None, None, None)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    if tape is not None:
        tape.__enter__()
    wp.launch(_torsion_loss, 1, inputs=[states[-1].joint_q, states[-1].joint_qd], outputs=[loss], device=device)
    if tape is not None:
        tape.__exit__(None, None, None)
    return loss, model


def test_torsion_friction_coefficient_gradient_matches_finite_difference(test, device):
    """Contact torsion's spin budget ``r mu L`` moves with the coefficient: spin rows at their bound and inside it."""
    mu = [0.5, 0.7]
    eps = 1.0e-3
    for shape, spin in (("sphere", 20.0), ("sphere", 0.3), ("box", 20.0), ("box", 0.3)):
        for adjoint in ("unrolled", "implicit"):
            tape = wp.Tape()
            loss, model = _torsion_loss_of(device, shape, spin, mu, adjoint, tape)
            tape.backward(loss)
            gradient = model.shape_material_mu.grad.numpy()
            fd = np.zeros(2)
            for index in range(2):
                values = []
                for sign in (1.0, -1.0):
                    shifted = list(mu)
                    shifted[index] += sign * eps
                    values.append(_torsion_loss_of(device, shape, spin, shifted, adjoint)[0].numpy()[0])
                fd[index] = (values[0] - values[1]) / (2.0 * eps)
            with test.subTest(shape=shape, spin=spin, adjoint=adjoint):
                np.testing.assert_allclose(gradient, fd, rtol=2.0e-2, atol=1.0e-4)


def test_friction_gradients_rejects_unsupported(test, device):
    with test.assertRaisesRegex(ValueError, "friction_gradients requires pgs_adjoint other than 'barrier'"):
        steel.DifferentiableOptions(pgs_adjoint="barrier", friction_gradients=True)
    with test.assertRaisesRegex(ValueError, 'friction_patch_limit_surface="anchors" with friction_gradients=True'):
        SolverSteel(
            _build_slider(device),
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="implicit", friction_gradients=True),
            friction_patch_limit_surface="ellipsoid",
            friction_anchor_beta=0.2,
            velocity_limit_mode="stateless",
        )


def _shared_ground_gradients(device, adjoint, world1_seed, *, options=None, solver_options=None):
    """Two sliding boxes on the shared ground, three taped steps, seeded on the output ``joint_qd``.

    World 1's seed is ``world1_seed``; returns ``shape_material_mu.grad`` (box 0, box 1, ground), the input
    ``joint_qd`` gradient per world and the last step's world flags.
    """
    worlds, steps = 2, 3
    model = _build_boxes(device, worlds)
    if options is None:
        options = {"world_diagnostics": True, "zero_nonfinite_adjoints": True}
    differentiable_options = steel.DifferentiableOptions(
        pgs_adjoint=adjoint, friction_gradients=True, implicit_regularization=1.0e-6, **options
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=differentiable_options,
            **{
                "iterations": 64,
                "nesterov_momentum": False,
                "velocity_limit_mode": "stateless",
                "friction_anchor_beta": 0.2,
                "enable_restitution": False,
                "articulation_constraint_max": 64,
                **(solver_options or {}),
            },
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * worlds)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    velocity = np.zeros((worlds, 6), np.float32)
    velocity[:, :2] = ((0.3, 0.1), (0.25, -0.1))
    states[0].joint_qd.assign(velocity.reshape(-1))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], None, contacts, _DT)
    seed = np.ones((worlds, 6), np.float32)
    seed[1] = world1_seed
    tape.backward(grads={states[-1].joint_qd: wp.array(seed.reshape(-1), dtype=float, device=device)})
    flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
    return model.shape_material_mu.grad.numpy(), states[0].joint_qd.grad.numpy().reshape(worlds, 6), flags


def test_rejected_world_drops_friction_coefficient_gradient(test, device):
    """``zero_nonfinite_adjoints`` drops a diverged world's coefficient gradient, also from the shared ground.

    The accepted world's contributions stay: its box keeps its gradient and the ground keeps its share.
    """
    nonfinite = steel.DifferentiableDiagnostics.NONFINITE_ADJOINT
    for adjoint in ("unrolled", "implicit"):
        reference, reference_qd, _ = _shared_ground_gradients(device, adjoint, 1.0)
        alone, alone_qd, _ = _shared_ground_gradients(device, adjoint, 0.0)
        mu_grad, qd_grad, flags = _shared_ground_gradients(device, adjoint, np.nan)
        with test.subTest(adjoint=adjoint):
            # Both boxes slide: each world reaches its box and the ground.
            test.assertLess(reference[0], -1.0e-3)
            test.assertLess(reference[1], -1.0e-3)
            test.assertLess(alone[2], -1.0e-3)
            test.assertGreater(abs(reference[2] - alone[2]), 1.0e-3)
            test.assertEqual(alone[1], 0.0)
            test.assertFalse(flags[0] & nonfinite)
            test.assertTrue(flags[1] & nonfinite)
            test.assertTrue(np.isfinite(mu_grad).all(), mu_grad)
            test.assertEqual(mu_grad[1], 0.0)
            np.testing.assert_allclose(mu_grad, alone, rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_allclose(mu_grad[0], reference[0], rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_allclose(qd_grad[0], reference_qd[0], rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_array_equal(qd_grad[1], 0.0)
            np.testing.assert_allclose(alone_qd[0], reference_qd[0], rtol=1.0e-6, atol=1.0e-9)


def test_unconverged_world_drops_friction_coefficient_gradient(test, device):
    """``forward_residual_policy="zero"`` drops an unconverged world's coefficient gradient with its other adjoints."""
    unconverged = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
    gradients = {}
    for policy in ("flag", "zero"):
        options = {
            "world_diagnostics": True,
            "forward": "production",
            "forward_residual_policy": policy,
            "forward_residual_tolerance": 0.0,
        }
        mu_grad, _, flags = _shared_ground_gradients(
            device, "implicit", 1.0, options=options, solver_options={"iterations": 2}
        )
        with test.subTest(policy=policy):
            test.assertTrue((flags & unconverged).all(), flags)
        gradients[policy] = mu_grad
    test.assertLess(gradients["flag"].max(), -1.0e-3)
    np.testing.assert_array_equal(gradients["zero"], 0.0)


class TestSteelDifferentiableFriction(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_friction_coefficient_gradient_matches_finite_difference,
        test_patch_friction_coefficient_gradient_matches_finite_difference,
        test_friction_gradients_rejects_unsupported,
        test_rejected_world_drops_friction_coefficient_gradient,
        test_unconverged_world_drops_friction_coefficient_gradient,
    ):
        add_function_test(TestSteelDifferentiableFriction, _test.__name__, _test, devices=[_device])
    # Contact torsion runs on CUDA only.
    if _device.is_cuda:
        add_function_test(
            TestSteelDifferentiableFriction,
            test_torsion_friction_coefficient_gradient_matches_finite_difference.__name__,
            test_torsion_friction_coefficient_gradient_matches_finite_difference,
            devices=[_device],
        )


if __name__ == "__main__":
    unittest.main()
