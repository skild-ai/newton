# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Stick-slip friction of SolverSteel: the static coefficient while an anchor sticks, the kinetic one while sliding."""

import math
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_FRICTION
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

DT = 1.0 / 240.0
GRAVITY = 9.81
MU_KINETIC = 0.3
MU_STATIC = 0.6
HALF = 0.1
# tan(25 deg) = 0.466 lies between the two coefficients.
RAMP_ANGLE = math.radians(25.0)
RAMP_ACCELERATION = GRAVITY * (math.sin(RAMP_ANGLE) - MU_KINETIC * math.cos(RAMP_ANGLE))


def _config(mu, mu_static):
    return newton.ModelBuilder.ShapeConfig(mu=mu, mu_static=mu_static)


def _ramp_model(device, mu=MU_KINETIC, mu_static=MU_STATIC):
    """A box at rest on a ramp tilted about +y; returns the model and the downhill direction."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), RAMP_ANGLE)
    cfg = _config(mu, mu_static)
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(0.0), tilt), hx=5.0, hy=1.0, hz=0.05, cfg=cfg)
    normal = wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, 1.0))
    body = builder.add_body(xform=wp.transform(normal * (0.05 + HALF), tilt))
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    return builder.finalize(device=device), np.array(wp.quat_rotate(tilt, wp.vec3(1.0, 0.0, 0.0)))


def _flat_model(device, ground=(MU_KINETIC, MU_STATIC), box=(MU_KINETIC, MU_STATIC)):
    """A box resting on the ground plane; each of ``ground`` and ``box`` is ``(mu, mu_static)``."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane(cfg=_config(*ground))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, HALF), wp.quat_identity()))
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=_config(*box))
    return builder.finalize(device=device)


class _Rollout:
    """Step one free box, optionally pulled along +x, and record its velocity and the friction force on it."""

    def __init__(self, model, solver, direction=(1.0, 0.0, 0.0), deterministic=None):
        self.model = model
        self.solver = solver
        self.direction = np.asarray(direction, dtype=np.float32)
        options = {} if deterministic is None else {"deterministic": deterministic}
        self.pipeline = newton.CollisionPipeline(model, **options)
        self.contacts = self.pipeline.contacts()
        self.state, self.next_state = model.state(), model.state()
        self.control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.state)
        self.mass = float(model.body_mass.numpy()[0])
        self.speed = 0.0

    def set_speed(self, speed):
        """Give the box a velocity along the rollout direction."""
        joint_qd = self.state.joint_qd.numpy()
        joint_qd[:3] = speed * self.direction
        self.state.joint_qd.assign(joint_qd)
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.speed = speed

    def step(self, pull=0.0):
        """Advance one step under a pull [N] along the direction; return the speed and the friction force [N]."""
        self.pipeline.collide(self.state, self.contacts)
        self.state.clear_forces()
        if pull != 0.0:
            wrench = np.zeros((1, 6), dtype=np.float32)
            wrench[0, :3] = pull * self.direction
            self.state.body_f.assign(wrench)
        self.solver.step(self.state, self.next_state, self.control, self.contacts, DT)
        self.state, self.next_state = self.next_state, self.state
        speed = float(np.dot(self.state.body_qd.numpy()[0, :3], self.direction))
        friction = pull - self.mass * (speed - self.speed) / DT
        self.speed = speed
        return speed, friction

    def run(self, steps, pull=0.0):
        """Return the speeds and friction forces of ``steps`` steps under a constant pull."""
        samples = np.array([self.step(pull) for _ in range(steps)])
        return samples[:, 0], samples[:, 1]

    def breakaway(self, limit, start=0.0):
        """Raise the pull by 0.25% of ``limit`` per step from ``start``; return the pull that first moves the box."""
        pull = start
        while pull < 2.0 * limit:
            pull += 0.0025 * limit
            speed, _friction = self.step(pull)
            if speed > 1.0e-3:
                return pull
        return math.inf


def test_ramp_holds_between_the_two_angles(test, device):
    """A box at rest stays at rest on a slope steeper than the kinetic angle and below the static one."""
    model, downhill = _ramp_model(device)
    solver = SolverSteel(model, stick_slip_friction=True)
    test.assertTrue(solver.stick_slip_friction)
    rollout = _Rollout(model, solver, downhill)
    start = rollout.state.body_q.numpy()[0, :3].copy()
    speeds, _friction = rollout.run(480)
    test.assertLess(np.abs(speeds).max(), 1.0e-3)
    test.assertLess(np.linalg.norm(rollout.state.body_q.numpy()[0, :3] - start), 1.0e-4)


def test_ramp_holds_at_six_iterations(test, device):
    """The slow creep of an unconverged solve is not a slip, so the box still holds at 6 iterations."""
    model, downhill = _ramp_model(device)
    rollout = _Rollout(model, SolverSteel(model, stick_slip_friction=True, iterations=6), downhill)
    start = rollout.state.body_q.numpy()[0, :3].copy()
    rollout.run(480)
    test.assertLess(np.linalg.norm(rollout.state.body_q.numpy()[0, :3] - start), 1.0e-2)


def test_ramp_slides_at_the_kinetic_acceleration_once_pushed(test, device):
    """A push breaks the box away; it then accelerates at g (sin(theta) - mu_k cos(theta))."""
    model, downhill = _ramp_model(device)
    rollout = _Rollout(model, SolverSteel(model, stick_slip_friction=True), downhill)
    rollout.run(60)
    rollout.set_speed(0.5)
    speeds, _friction = rollout.run(240)
    acceleration = np.diff(speeds[20:]) / DT
    np.testing.assert_allclose(acceleration.mean(), RAMP_ACCELERATION, rtol=0.03)
    # Every step slides on the kinetic bound: no step falls back to the static one.
    np.testing.assert_allclose(acceleration, RAMP_ACCELERATION, rtol=0.05)


def test_ramp_with_equal_coefficients_slides_from_rest(test, device):
    """With ``mu_static == mu`` the box slides from rest."""
    model, downhill = _ramp_model(device, mu_static=None)
    speeds, _friction = _Rollout(model, SolverSteel(model, stick_slip_friction=True), downhill).run(240)
    np.testing.assert_allclose((speeds[-1] - speeds[19]) / (220 * DT), RAMP_ACCELERATION, rtol=0.03)


def test_pull_breaks_away_at_static_slides_at_kinetic_and_sticks_again(test, device):
    """A rising pull breaks away at mu_s N, friction drops to mu_k N, and the stopped box holds mu_s N again."""
    model = _flat_model(device)
    rollout = _Rollout(model, SolverSteel(model, stick_slip_friction=True))
    normal = rollout.mass * GRAVITY
    np.testing.assert_allclose(rollout.breakaway(MU_STATIC * normal), MU_STATIC * normal, rtol=0.03)
    _speeds, friction = rollout.run(60, pull=1.1 * MU_STATIC * normal)
    np.testing.assert_allclose(friction[10:], MU_KINETIC * normal, rtol=0.03)
    # Below mu_k N the box decelerates on the kinetic bound and stops.
    speeds, friction = rollout.run(480, pull=0.5 * MU_KINETIC * normal)
    np.testing.assert_allclose(friction[:20], MU_KINETIC * normal, rtol=0.03)
    test.assertLess(np.abs(speeds[-120:]).max(), 1.0e-3)
    # A pull between the two bounds does not move the box once it sticks again.
    speeds, friction = rollout.run(120, pull=0.5 * (MU_KINETIC + MU_STATIC) * normal)
    test.assertLess(np.abs(speeds).max(), 1.0e-3)
    np.testing.assert_allclose(friction[-1], 0.5 * (MU_KINETIC + MU_STATIC) * normal, rtol=0.01)
    np.testing.assert_allclose(rollout.breakaway(MU_STATIC * normal), MU_STATIC * normal, rtol=0.03)


def test_static_coefficients_combine_like_mu(test, device):
    """``friction_combine`` combines the pair's static coefficients as it combines the kinetic ones."""
    for combine, expected in (("average", 0.6), ("min", 0.4), ("max", 0.8), ("multiply", 0.32)):
        with test.subTest(friction_combine=combine):
            model = _flat_model(device, ground=(0.3, 0.8), box=(0.3, 0.4))
            rollout = _Rollout(model, SolverSteel(model, friction_combine=combine, stick_slip_friction=True))
            normal = rollout.mass * GRAVITY
            kinetic = 0.09 if combine == "multiply" else 0.3
            np.testing.assert_allclose(rollout.breakaway(expected * normal), expected * normal, rtol=0.03)
            _speeds, friction = rollout.run(40, pull=1.1 * expected * normal)
            np.testing.assert_allclose(friction[10:], kinetic * normal, rtol=0.03)


def test_contact_friction_scale_scales_both_coefficients(test, device):
    model = _flat_model(device)
    rollout = _Rollout(model, SolverSteel(model, contact_friction_scale=0.5, stick_slip_friction=True))
    normal = rollout.mass * GRAVITY
    np.testing.assert_allclose(rollout.breakaway(0.5 * MU_STATIC * normal), 0.5 * MU_STATIC * normal, rtol=0.03)
    _speeds, friction = rollout.run(40, pull=0.6 * MU_STATIC * normal)
    np.testing.assert_allclose(friction[10:], 0.5 * MU_KINETIC * normal, rtol=0.03)


def _states(device, mu_static, stick_slip, deterministic=None):
    """Body states of a box pushed down the ramp, held and released again, after every step."""
    model, downhill = _ramp_model(device, mu_static=mu_static)
    options = {} if deterministic is None else {"deterministic": deterministic}
    solver = SolverSteel(model, stick_slip_friction=stick_slip, **options)
    rollout = _Rollout(model, solver, downhill, deterministic=deterministic)
    states = []
    for step in range(180):
        if step == 30:
            rollout.set_speed(0.5)
        rollout.step(pull=-40.0 if 90 <= step < 120 else 0.0)
        states.append(np.concatenate([rollout.state.body_q.numpy().ravel(), rollout.state.body_qd.numpy().ravel()]))
    return np.array(states)


def test_option_off_ignores_the_static_coefficient(test, device):
    """Without the option a model with ``mu_static > mu`` steps bitwise as one with a single coefficient."""
    model, _downhill = _ramp_model(device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NewtonWarning)
        solver = SolverSteel(model)
        point = SolverSteel(model, friction_anchor_beta=0.0)
    test.assertFalse(solver.stick_slip_friction)
    test.assertFalse(point.stick_slip_friction)
    single = _states(device, None, stick_slip=False)
    np.testing.assert_array_equal(single, _states(device, MU_STATIC, stick_slip=False))
    # The scene does exercise the feature: with the option the larger static coefficient changes the motion.
    test.assertFalse(np.array_equal(single, _states(device, MU_STATIC, stick_slip=True)))


def test_equal_coefficients_are_bitwise_equal_with_the_option_on(test, device):
    """With ``mu_static == mu`` the stick-slip kernels change nothing: states equal the path without them."""
    np.testing.assert_array_equal(_states(device, None, stick_slip=False), _states(device, None, stick_slip=True))


def test_run_to_run_determinism(test, device):
    mode = wp.DeterministicMode.RUN_TO_RUN
    first = _states(device, MU_STATIC, stick_slip=True, deterministic=mode)
    second = _states(device, MU_STATIC, stick_slip=True, deterministic=mode)
    np.testing.assert_array_equal(first, second)
    # The rollout sticks, slides and sticks again.
    test.assertLess(np.abs(first[29, -6:]).max(), 1.0e-3)
    test.assertGreater(np.abs(first[80, -6:]).max(), 0.1)


def test_notify_changes_the_breakaway_force(test, device):
    """An edited ``shape_material_mu_static`` reaches the solver, also on a model built with a single coefficient."""
    for built_static in (MU_STATIC, None):
        with test.subTest(built_static=built_static):
            model = _flat_model(device, ground=(MU_KINETIC, built_static), box=(MU_KINETIC, built_static))
            solver = SolverSteel(model, stick_slip_friction=True)
            rollout = _Rollout(model, solver)
            normal = rollout.mass * GRAVITY
            built = MU_KINETIC if built_static is None else built_static
            np.testing.assert_allclose(rollout.breakaway(built * normal), built * normal, rtol=0.03)
            # Stop the box, then raise the static coefficient.
            rollout.run(240)
            test.assertLess(abs(rollout.speed), 1.0e-3)
            model.shape_material_mu_static.fill_(0.9)
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            rollout.run(2)
            np.testing.assert_allclose(rollout.breakaway(0.9 * normal, start=0.5 * normal), 0.9 * normal, rtol=0.03)


def test_runtime_edit_of_mu_alone(test, device):
    """Editing only ``shape_material_mu`` leaves a stale static coefficient in the model.

    Without the option the new ``mu`` is the single coefficient. With it, the static bound is never below the
    kinetic one: a ``mu`` raised above the stale ``mu_static`` gives plain Coulomb friction.
    """
    for stick_slip, mu, breakaway in ((False, 0.2, 0.2), (False, 0.8, 0.8), (True, 0.8, 0.8), (True, 0.2, MU_STATIC)):
        with test.subTest(stick_slip=stick_slip, mu=mu):
            model = _flat_model(device)
            solver = SolverSteel(model, stick_slip_friction=stick_slip)
            model.shape_material_mu.fill_(mu)
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            np.testing.assert_allclose(solver._shape_mu.numpy()[: model.shape_count], mu, rtol=1.0e-6)
            rollout = _Rollout(model, solver)
            normal = rollout.mass * GRAVITY
            rollout.run(10)
            # The friction rows of the resting box hold the pair coefficient shared by its two anchors.
            rows = solver._mf_row_mu.numpy()[0, : int(solver._mf_constraint_count.numpy()[0])]
            friction_rows = solver._mf_row_type.numpy()[0, : rows.shape[0]] == PGS_CONSTRAINT_TYPE_FRICTION
            test.assertEqual(int(friction_rows.sum()), 4)
            np.testing.assert_allclose(rows[friction_rows], breakaway / 2.0, rtol=1.0e-6)
            np.testing.assert_allclose(rollout.breakaway(breakaway * normal), breakaway * normal, rtol=0.03)
            _speeds, friction = rollout.run(40, pull=1.1 * breakaway * normal)
            np.testing.assert_allclose(friction[10:], mu * normal, rtol=0.03)


def test_reset_starts_anchors_sticking(test, device):
    """A reset forgets that the pair was sliding, so a box put back at rest holds."""
    model, downhill = _ramp_model(device)
    solver = SolverSteel(model, stick_slip_friction=True)
    rollout = _Rollout(model, solver, downhill)
    rollout.run(30)
    rollout.set_speed(0.5)
    speeds, _friction = rollout.run(30)
    test.assertGreater(speeds[-1], 0.5)
    rollout.state.joint_q.assign(model.joint_q)
    rollout.state.joint_qd.zero_()
    newton.eval_fk(model, rollout.state.joint_q, rollout.state.joint_qd, rollout.state)
    solver.reset(rollout.state)
    rollout.speed = 0.0
    speeds, _friction = rollout.run(240)
    test.assertLess(np.abs(speeds).max(), 1.0e-3)


def test_reused_slot_starts_anchors_sticking(test, device):
    """A slot removed and reused before the next collision forgets the slip of the removed instance."""
    model, downhill = _ramp_model(device, mu=0.1)
    solver = SolverSteel(model, stick_slip_friction=True)
    rollout = _Rollout(model, solver, downhill)
    rollout.run(5)
    rollout.set_speed(0.5)
    speeds, _friction = rollout.run(10)
    test.assertGreater(speeds[-1], 0.5)
    solver.set_articulation_activity(rollout.state, wp.array([False], dtype=wp.bool, device=device))
    rollout.state.joint_q.assign(model.joint_q)
    rollout.state.joint_qd.zero_()
    body_active = solver.set_articulation_activity(rollout.state, wp.array([True], dtype=wp.bool, device=device))
    test.assertEqual(int(solver._stick_slip_slipped.numpy().sum()), 0)
    rollout.speed = 0.0
    start = rollout.state.body_q.numpy()[0, :3].copy()
    for _ in range(120):
        rollout.pipeline.collide(rollout.state, rollout.contacts, body_active=body_active)
        rollout.state.clear_forces()
        solver.step(rollout.state, rollout.next_state, rollout.control, rollout.contacts, DT)
        rollout.state, rollout.next_state = rollout.next_state, rollout.state
    test.assertLess(np.linalg.norm(rollout.state.body_q.numpy()[0, :3] - start), 1.0e-4)


def test_non_finite_static_coefficient_is_rejected(test, device):
    pattern = r"shape_material_mu_static \* contact_friction_scale is not finite for shape 0"
    model = _flat_model(device)
    model.shape_material_mu_static.fill_(3.0e38)
    with test.assertRaisesRegex(ValueError, pattern):
        SolverSteel(model, contact_friction_scale=2.0, stick_slip_friction=True)
    solver = SolverSteel(model, stick_slip_friction=True)
    model.shape_material_mu_static.fill_(math.inf)
    with test.assertRaisesRegex(ValueError, pattern):
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    # Without the option the static coefficient is not read.
    SolverSteel(model, contact_friction_scale=2.0).notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)


def test_point_friction_warns_and_uses_mu(test, device):
    """Without friction patches the option has no effect and construction warns."""
    model, downhill = _ramp_model(device)
    with test.assertWarnsRegex(NewtonWarning, "stick_slip_friction=True needs friction patches"):
        solver = SolverSteel(model, friction_anchor_beta=0.0, stick_slip_friction=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", NewtonWarning)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    speeds, _friction = _Rollout(model, solver, downhill).run(240)
    np.testing.assert_allclose((speeds[-1] - speeds[19]) / (220 * DT), RAMP_ACCELERATION, rtol=0.03)


def test_compact_friction_history_is_refused(test, device):
    """The compact friction history drops the released anchors whose slip the next step's anchors look up."""
    model = _flat_model(device)
    with test.assertRaisesRegex(NotImplementedError, "stick_slip_friction does not support friction_history_compact"):
        SolverSteel(model, stick_slip_friction=True, friction_history_compact=True)
    # Each option alone is accepted.
    SolverSteel(model, friction_history_compact=True)
    SolverSteel(model, stick_slip_friction=True)


def test_ellipsoid_limit_surface_is_refused(test, device):
    """The ellipsoid keeps -kappa in a coupled anchor's mu slot, which a sticking anchor's static bound overwrites."""
    model = _flat_model(device)
    with test.assertRaisesRegex(
        NotImplementedError, "stick_slip_friction does not support friction_patch_limit_surface"
    ):
        SolverSteel(model, stick_slip_friction=True, friction_patch_limit_surface="ellipsoid")
    # Each option alone is accepted.
    SolverSteel(model, friction_patch_limit_surface="ellipsoid")
    SolverSteel(model, stick_slip_friction=True)
    # Without friction patches neither option has an effect: both only warn.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NewtonWarning)
        SolverSteel(model, stick_slip_friction=True, friction_patch_limit_surface="ellipsoid", friction_anchor_beta=0.0)


def test_differentiable_is_refused(test, device):
    """The differentiable step's mirrored forward and adjoints build only kinetic bounds, so the option is refused."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane(cfg=_config(MU_KINETIC, MU_STATIC))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, HALF), wp.quat_identity()))
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=_config(MU_KINETIC, MU_STATIC))
    model = builder.finalize(device=device, requires_grad=True)
    with test.assertRaisesRegex(ValueError, "differentiable=True requires stick_slip_friction=False"):
        SolverSteel(model, stick_slip_friction=True, differentiable=True)
    # Without stick-slip the differentiable step is accepted (the option alone is covered by the other tests).
    SolverSteel(model, differentiable=True)
    # Point friction ignores the static coefficient, so the option only warns and the differentiable step is exact.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NewtonWarning)
        SolverSteel(model, stick_slip_friction=True, differentiable=True, friction_anchor_beta=0.0)


def _pad_breakaway(device, center_mu, rows=1):
    """Return the break-away pull over the weight of a body on ``rows`` rows of three adjacent pads.

    Every shape has ``mu`` 0.3 except the center pad's ``center_mu``. Only the center pad has a larger static
    coefficient, 1.2, which gives 0.75 with the plane. The center pad is 0.5 mm lower, so it carries the load.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane(cfg=_config(0.3, None))
    drop = 5.0e-4
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + drop), wp.quat_identity()))
    for row in range(-(rows // 2), rows // 2 + 1):
        for column in (-1, 0, 1):
            mu, mu_static, z = (center_mu, 1.2, -drop) if row == 0 and column == 0 else (0.3, None, 0.0)
            xform = wp.transform(wp.vec3(0.1 * column, 0.1 * row, z), wp.quat_identity())
            builder.add_shape_box(body, xform=xform, hx=0.05, hy=0.05, hz=0.05, cfg=_config(mu, mu_static))
    model = builder.finalize(device=device)
    rollout = _Rollout(model, SolverSteel(model, stick_slip_friction=True), direction=(0.0, 1.0, 0.0))
    rollout.run(30)
    normal = rollout.mass * GRAVITY
    return rollout.breakaway(0.75 * normal) / normal


def test_patch_keeps_the_static_coefficient_of_the_loaded_pad(test, device):
    """Pads with different static coefficients are separate patches, so the loaded pad keeps its own bound."""
    # Three rows give the body pair 36 contacts, more than the 32 that select the device flood on CUDA.
    for rows in (1, 3):
        with test.subTest(rows=rows):
            # A different kinetic coefficient always separated the patches.
            np.testing.assert_allclose(_pad_breakaway(device, 0.30002, rows), 0.75, rtol=0.03)
            np.testing.assert_allclose(_pad_breakaway(device, 0.3, rows), 0.75, rtol=0.03)


def _speed_on_kinematic_platform(device, platform_mass, welded=False):
    """Return the speed [m/s] of an 8 kg box 16 steps after it starts to slide at 0.9 m/s on a still platform.

    The platform is a kinematic body, or with ``welded`` a body held to the world by a fixed joint.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = _config(MU_KINETIC, MU_STATIC)
    cfg.density = 0.0
    inertia = wp.mat33(np.eye(3, dtype=np.float32) * platform_mass)
    if welded:
        platform = builder.add_link(mass=platform_mass, inertia=inertia)
        builder.add_articulation([builder.add_joint_fixed(parent=-1, child=platform)])
    else:
        platform = builder.add_body(mass=platform_mass, inertia=inertia, is_kinematic=True)
    builder.add_shape_box(platform, hx=5.0, hy=1.0, hz=0.05, cfg=cfg)
    box_inertia = wp.mat33(np.eye(3, dtype=np.float32) * (8.0 * 2.0 * HALF * HALF / 3.0))
    box = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + HALF), wp.quat_identity()), mass=8.0, inertia=box_inertia
    )
    builder.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, stick_slip_friction=True)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state, next_state, control = model.state(), model.state(), model.control()
    joint_qd = state.joint_qd.numpy()
    joint_qd[model.joint_qd_start.numpy()[box]] = 0.9
    state.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    for _ in range(16):
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, DT)
        state, next_state = next_state, state
    return float(state.body_qd.numpy()[box, 0])


def test_kinematic_platform_mass_does_not_change_sliding_friction(test, device):
    """A prescribed body does not respond to friction, so its nominal mass does not enter the slip threshold."""
    expected = 0.9 - MU_KINETIC * GRAVITY * 16 * DT
    for platform_mass in (1000.0, 0.001):
        with test.subTest(platform_mass=platform_mass):
            np.testing.assert_allclose(_speed_on_kinematic_platform(device, platform_mass), expected, rtol=0.03)


def test_welded_platform_mass_does_not_change_sliding_friction(test, device):
    """A body held to the world by a fixed joint does not respond to friction, as a kinematic body."""
    expected = 0.9 - MU_KINETIC * GRAVITY * 16 * DT
    for platform_mass in (1000.0, 0.001):
        with test.subTest(platform_mass=platform_mass):
            speed = _speed_on_kinematic_platform(device, platform_mass, welded=True)
            np.testing.assert_allclose(speed, expected, rtol=0.03)


def _relative_speed_over_support(device, support, platform_mass):
    """Return the speed [m/s] of an 8 kg box relative to its platform 16 steps after it starts to slide at 0.9 m/s.

    ``support`` is how the platform is held: ``"kinematic"`` (a kinematic body), ``"welded"`` (fixed to the world),
    ``"kinematic_parent"`` (fixed to a kinematic root moving at 0.2 m/s), ``"kinematic_parent_late"`` (the same root
    made kinematic after construction through a ``BODY_PROPERTIES`` notification), or ``"free"`` (a free body).
    Returns the speed and the solver.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = _config(MU_KINETIC, MU_STATIC)
    cfg.density = 0.0
    inertia = wp.mat33(np.eye(3, dtype=np.float32) * platform_mass)
    root = None
    if support == "kinematic":
        platform = builder.add_body(mass=platform_mass, inertia=inertia, is_kinematic=True)
    elif support == "welded":
        platform = builder.add_link(mass=platform_mass, inertia=inertia)
        builder.add_articulation([builder.add_joint_fixed(parent=-1, child=platform)])
    elif support == "free":
        platform = builder.add_body(mass=platform_mass, inertia=inertia)
    else:
        root = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3, dtype=np.float32)))
        platform = builder.add_link(mass=platform_mass, inertia=inertia)
        joints = [builder.add_joint_free(parent=-1, child=root), builder.add_joint_fixed(parent=root, child=platform)]
        builder.add_articulation(joints)
    builder.add_shape_box(platform, hx=5.0, hy=1.0, hz=0.05, cfg=cfg)
    box_inertia = wp.mat33(np.eye(3, dtype=np.float32) * (8.0 * 2.0 * HALF * HALF / 3.0))
    box = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05 + HALF), wp.quat_identity()), mass=8.0, inertia=box_inertia
    )
    builder.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    model = builder.finalize(device=device)

    def make_root_kinematic():
        flags = model.body_flags.numpy()
        flags[root] |= int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)

    if support == "kinematic_parent":
        make_root_kinematic()
    solver = SolverSteel(model, stick_slip_friction=True)
    if support == "kinematic_parent_late":
        make_root_kinematic()
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    if support == "free":
        return None, solver
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state, next_state, control = model.state(), model.state(), model.control()
    root_speed = 0.0 if root is None else 0.2
    joint_child = model.joint_child.numpy()
    q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
    box_qd = qd_start[int(np.nonzero(joint_child == box)[0][0])]
    joint_qd = state.joint_qd.numpy()
    joint_qd[box_qd] = 0.9 + root_speed
    state.joint_qd.assign(joint_qd)
    for step in range(16):
        if root is not None:  # prescribe the kinematic root: constant velocity along x
            root_joint = int(np.nonzero(joint_child == root)[0][0])
            joint_q, joint_qd = state.joint_q.numpy(), state.joint_qd.numpy()
            joint_q[q_start[root_joint]] = root_speed * step * DT
            joint_qd[qd_start[root_joint]] = root_speed
            state.joint_q.assign(joint_q)
            state.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, DT)
        state, next_state = next_state, state
    body_qd = state.body_qd.numpy()
    return float(body_qd[box, 0] - body_qd[platform, 0]), solver


def test_slip_speed_counts_only_bodies_that_can_move(test, device):
    """A body enters the slip speed only if it can move relative to its nearest kinematic ancestor or the world.

    A platform that is kinematic, fixed to the world or fixed to a kinematic parent (also one made kinematic after
    construction) does not respond to friction, so its nominal mass does not change the sliding friction: with a
    1 g platform fixed to a moving kinematic root the box kept its static bound (0.508 instead of 0.692 m/s). A
    free platform does respond.
    """
    expected = 0.9 - MU_KINETIC * GRAVITY * 16 * DT
    for support in ("kinematic", "welded", "kinematic_parent", "kinematic_parent_late"):
        for platform_mass in (1000.0, 0.001):
            with test.subTest(support=support, platform_mass=platform_mass):
                speed, solver = _relative_speed_over_support(device, support, platform_mass)
                np.testing.assert_allclose(speed, expected, rtol=0.03)
                platform = 0 if support in ("kinematic", "welded") else 1
                test.assertEqual(int(solver._stick_slip_mobile.numpy()[platform]), 0)
    with test.subTest(support="free"):
        _speed, solver = _relative_speed_over_support(device, "free", 0.001)
        test.assertEqual(solver._stick_slip_mobile.numpy()[:2].tolist(), [1, 1])


def _fixed_chain_mobility(device, closure):
    """Return the slip mobility of a free root with two links fixed in a chain behind it (root -> mid -> leaf).

    With ``closure`` a disabled fixed joint outside the articulation joins the leaf back to the root.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    inertia = wp.mat33(np.eye(3, dtype=np.float32))
    root = builder.add_link(mass=1.0, inertia=inertia)
    mid = builder.add_link(mass=1.0, inertia=inertia)
    leaf = builder.add_link(mass=1.0, inertia=inertia)
    joints = [
        builder.add_joint_free(parent=-1, child=root),
        builder.add_joint_fixed(parent=root, child=mid),
        builder.add_joint_fixed(parent=mid, child=leaf),
    ]
    builder.add_articulation(joints)
    if closure:
        builder.add_joint_fixed(parent=leaf, child=root, enabled=False)
    builder.add_shape_box(leaf, hx=HALF, hy=HALF, hz=HALF, cfg=_config(MU_KINETIC, MU_STATIC))
    model = builder.finalize(device=device)
    solver = SolverSteel(model, stick_slip_friction=True)
    first = solver._stick_slip_mobile.numpy().tolist()
    # The same walk runs when the kinematic flags are refreshed.
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    refreshed = solver._stick_slip_mobile.numpy().tolist()
    return first, refreshed


def test_a_joint_outside_the_tree_does_not_change_slip_mobility(test, device):
    """Only tree joints decide which bodies friction can move. A disabled closure from the leaf back to the root
    makes a cycle of joints; the constructor must finish, with the mobility of the open tree."""
    open_tree, open_refresh = _fixed_chain_mobility(device, closure=False)
    closed, closed_refresh = _fixed_chain_mobility(device, closure=True)
    test.assertEqual(open_tree, [1, 1, 1])
    test.assertEqual(closed, open_tree)
    test.assertEqual(open_refresh, open_tree)
    test.assertEqual(closed_refresh, open_tree)


def _stale_static_rows(device, rows):
    """Return the contact row count of a body on ``rows`` rows of three sphere pads after ``mu`` is raised to 0.8.

    The static coefficients stay at their built values, all below 0.8: the pads of the first column 0.6, the
    other pads and the plane 0.3. Every pair then has the kinetic bound 0.8, so all pads form one patch. The
    solver's free-body row capacity fits that patch only.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane(cfg=_config(0.3, 0.3))
    radius = 0.05
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, radius), wp.quat_identity()))
    for row in range(rows):
        for column in (-1, 0, 1):
            xform = wp.transform(wp.vec3(0.09 * column, 0.09 * row, 0.0), wp.quat_identity())
            builder.add_shape_sphere(body, xform=xform, radius=radius, cfg=_config(0.3, 0.6 if column < 0 else 0.3))
    model = builder.finalize(device=device)
    capacity = 3 * rows + 4
    solver = SolverSteel(model, stick_slip_friction=True, free_body_constraint_max=capacity)
    model.shape_material_mu.fill_(0.8)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    rollout = _Rollout(model, solver)
    rollout.run(5)
    count = int(solver._mf_constraint_count.numpy()[0])
    solver.check_constraint_capacity()
    return count, capacity


def test_stale_static_coefficients_below_mu_share_a_patch(test, device):
    """Contacts whose static coefficients are all below ``mu`` share one patch, so they fit the same rows."""
    # Twelve rows give the body pair 36 contacts, more than the 32 that select the device flood on CUDA.
    for rows in (1, 12):
        with test.subTest(rows=rows):
            count, capacity = _stale_static_rows(device, rows)
            test.assertEqual(count, capacity)


def test_static_share_survives_an_underflowed_kinetic_share(test, device):
    """A kinetic share that rounds to zero does not take the pair's static share with it."""
    model = _flat_model(device, ground=(4.0e-23, MU_STATIC), box=(4.0e-23, MU_STATIC))
    solver = SolverSteel(model, friction_combine="multiply", stick_slip_friction=True)
    rollout = _Rollout(model, solver)
    rollout.run(1)
    rows = solver._mf_row_mu.numpy()[0, : int(solver._mf_constraint_count.numpy()[0])]
    friction_rows = solver._mf_row_type.numpy()[0, : rows.shape[0]] == PGS_CONSTRAINT_TYPE_FRICTION
    test.assertEqual(int(friction_rows.sum()), 4)
    np.testing.assert_allclose(rows[friction_rows], MU_STATIC * MU_STATIC / 2.0, rtol=1.0e-6)


def _end_loaded_plate(device, gravity, block=True):
    """A light 1 m x 0.1 m plate, with a heavy block at its +x end if ``block``, flat on a plane.

    With the block its center of mass lies 0.43 m from the middle of its footprint, so the patch's two anchors take
    the shares 0.07 and 0.93 of the region's budget.
    """
    cfg = {"mu": 0.5, "mu_static": 0.6}
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=gravity)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**cfg))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.5, hy=0.05, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(density=100.0, **cfg))
    if block:
        xform = wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity())
        block_cfg = newton.ModelBuilder.ShapeConfig(density=20000.0, **cfg)
        builder.add_shape_box(body, xform=xform, hx=0.05, hy=0.05, hz=0.02, cfg=block_cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, friction_anchor_beta=0.2, stick_slip_friction=True)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    return model, solver, pipeline, contacts, states


def _step_plate(model, solver, pipeline, contacts, states, steps):
    for _ in range(steps):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 60.0)
        states.reverse()


def test_static_bound_follows_the_anchor_shares(test, device):
    """Sticking anchors divide the static bound by the same shares as the kinetic one.

    Divided equally, the loaded anchor of an end-loaded plate held 0.3 N per newton of load, less than its kinetic
    0.46: on a slope below the kinetic angle it slid 62 mm and turned 6.6 deg in a second.
    """
    plate = _end_loaded_plate(device, gravity=(0.0, 0.0, -GRAVITY))
    _model, solver, _pipeline, contacts, _states = plate
    _step_plate(*plate, 3)
    count = int(contacts.rigid_contact_count.numpy()[0])
    weights = solver._friction_patches.view.weight.numpy()[:count]
    shares = np.sort(solver._friction_patches.view.share.numpy()[:count][weights > 0.0])
    rows = int(solver._mf_constraint_count.numpy()[0])
    friction = solver._mf_row_type.numpy()[0, :rows] == PGS_CONSTRAINT_TYPE_FRICTION
    bounds = np.sort(solver._mf_row_mu.numpy()[0, :rows][friction])
    test.assertEqual(shares.shape[0], 2)
    test.assertLess(shares[0], 0.1)
    np.testing.assert_allclose(bounds, np.repeat(0.6 * shares, 2), rtol=1.0e-6)

    # Symmetric shares keep the bound of one half each.
    plate = _end_loaded_plate(device, gravity=(0.0, 0.0, -GRAVITY), block=False)
    _model, solver, _pipeline, _contacts, _states = plate
    _step_plate(*plate, 3)
    rows = int(solver._mf_constraint_count.numpy()[0])
    friction = solver._mf_row_type.numpy()[0, :rows] == PGS_CONSTRAINT_TYPE_FRICTION
    np.testing.assert_array_equal(solver._mf_row_mu.numpy()[0, :rows][friction], np.float32(0.6) / np.float32(2.0))

    # Between the two friction angles the end-loaded plate holds, and does not turn.
    slope = math.atan(0.55)
    plate = _end_loaded_plate(device, gravity=(0.0, -GRAVITY * math.sin(slope), -GRAVITY * math.cos(slope)))
    _step_plate(*plate, 60)
    q = plate[4][0].body_q.numpy()[0]
    test.assertLess(abs(float(q[1])), 1.0e-4)
    test.assertLess(abs(math.degrees(2.0 * math.atan2(float(q[5]), float(q[6])))), 0.01)


def test_static_coefficients_are_stored_only_with_the_option(test, device):
    """The patch frames hold the static bounds only with stick-slip friction, and only in the current frame."""
    model = _flat_model(device)
    capacity = None
    for stick_slip in (False, True):
        with test.subTest(stick_slip=stick_slip):
            patches = SolverSteel(model, stick_slip_friction=stick_slip)._friction_patches
            capacity = patches.capacity
            test.assertEqual(patches.current.mu_static.shape[0], capacity if stick_slip else 0)
            test.assertEqual(patches.previous.mu_static.shape[0], 0)
            test.assertEqual(patches.current.mu_static.dtype, wp.float32)
    test.assertGreater(capacity, 0)


def test_touchdown_after_contact_free_steps_starts_sticking(test, device):
    """Steps without contacts forget that the pair was sliding, so a box set down at rest holds."""
    model = _flat_model(device, ground=(0.1, 0.8), box=(0.1, 0.8))
    solver = SolverSteel(model, stick_slip_friction=True)
    rollout = _Rollout(model, solver)
    weight = rollout.mass * GRAVITY
    rollout.run(10)
    rollout.set_speed(0.9)
    speeds, _friction = rollout.run(10)
    test.assertGreater(speeds[-1], 0.5)
    for _ in range(3):
        rollout.state.clear_forces()
        solver.step(rollout.state, rollout.next_state, rollout.control, None, DT)
        rollout.state, rollout.next_state = rollout.next_state, rollout.state
    rollout.state.joint_q.assign(model.joint_q)
    rollout.state.joint_qd.zero_()
    newton.eval_fk(model, rollout.state.joint_q, rollout.state.joint_qd, rollout.state)
    rollout.speed = 0.0
    speeds, _friction = rollout.run(30, pull=0.6 * weight)
    test.assertLess(np.abs(speeds).max(), 1.0e-3)


def test_static_bound_is_finite_with_a_tiny_kinetic_coefficient(test, device):
    """The static bound does not use the ratio of the two coefficients, which overflows for a tiny ``mu``."""
    model = _flat_model(device, ground=(1.0e-20, MU_STATIC), box=(1.0e-20, MU_STATIC))
    solver = SolverSteel(model, friction_combine="multiply", stick_slip_friction=True)
    rollout = _Rollout(model, solver)
    rollout.run(1)
    rows = solver._mf_row_mu.numpy()[0, : int(solver._mf_constraint_count.numpy()[0])]
    friction_rows = solver._mf_row_type.numpy()[0, : rows.shape[0]] == PGS_CONSTRAINT_TYPE_FRICTION
    test.assertEqual(int(friction_rows.sum()), 4)
    # The combined static coefficient 0.36 is shared by the two anchors.
    np.testing.assert_allclose(rows[friction_rows], MU_STATIC * MU_STATIC / 2.0, rtol=1.0e-6)


def test_frictionless_pair_stays_frictionless(test, device):
    """A pair whose shapes disable friction gets no static bound."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = _config(MU_KINETIC, MU_STATIC)
    cfg.friction_mode = newton.ShapeFrictionMode.NONE
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, HALF), wp.quat_identity()))
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    model = builder.finalize(device=device)
    rollout = _Rollout(model, SolverSteel(model, stick_slip_friction=True))
    rollout.run(10)
    rollout.set_speed(0.5)
    speeds, _friction = rollout.run(60)
    np.testing.assert_allclose(speeds, 0.5, rtol=1.0e-3)


def _pinch_drop(device, load, **options):
    """Return how far [m] a box held by two pads on prismatic joints drops under a downward ``load`` [N] in 1.5 s.

    The pads are articulated links squeezed at 10 N each, with ``mu`` 0.4 and ``mu_static`` 0.8, so the two pads
    carry up to 8 N at the kinetic bound and 16 N at the static bound.
    """
    half, grip = 0.015, 10.0
    builder = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.4, mu_static=0.8)
    part = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_box(part, hx=half, hy=0.015, hz=0.015, cfg=cfg)
    palm_xform = wp.transform((0.0, 0.0, 0.14), wp.quat_identity())
    # Explicit inertia: the palm has no shape and the pads have massless shapes, so finalize would correct them.
    inertia = wp.mat33(np.eye(3, dtype=np.float32) * 5.0e-6)
    palm = builder.add_link(xform=palm_xform, mass=0.1, inertia=inertia)
    joints = [builder.add_joint_fixed(parent=-1, child=palm, parent_xform=palm_xform)]
    pad_cfg = cfg.copy()
    pad_cfg.density = 0.0
    for sign in (-1.0, 1.0):
        x = sign * (half + 0.005)
        pad = builder.add_link(xform=wp.transform((x, 0.0, 0.1), wp.quat_identity()), mass=0.05, inertia=inertia)
        joints.append(
            builder.add_joint_prismatic(
                parent=palm,
                child=pad,
                axis=(-sign, 0.0, 0.0),
                parent_xform=wp.transform((x, 0.0, -0.04), wp.quat_identity()),
                target_kd=20.0,
                limit_lower=-0.01,
                limit_upper=0.01,
            )
        )
        builder.add_shape_box(pad, hx=0.005, hy=0.012, hz=0.012, cfg=pad_cfg)
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(model)
    # The pads' joint limits only bound the builder's joints; the test does not use them.
    solver = SolverSteel(model, enable_joint_limits=False, **options)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    squeeze = np.zeros(model.joint_dof_count, dtype=np.float32)
    squeeze[model.joint_qd_start.numpy()[joints[1:]]] = grip
    control.joint_f.assign(squeeze)
    push = np.zeros((model.body_count, 6), dtype=np.float32)
    push[part, 2] = -(load - float(model.body_mass.numpy()[part]) * GRAVITY)
    for step in range(480):
        if step == 120:  # the pads have closed
            state_0.body_f.assign(push)
            start = float(state_0.body_q.numpy()[part, 2])
        elif step > 120:
            state_0.body_f.assign(push)
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    return start - float(state_0.body_q.numpy()[part, 2])


def test_pinch_between_articulated_pads_holds_up_to_the_static_bound(test, device):
    """Hold a box between two articulated pads at a load between the kinetic and the static bound."""
    load = 12.0  # the pads carry 8 N at the kinetic bound and 16 N at the static bound
    test.assertLess(abs(_pinch_drop(device, load, stick_slip_friction=True)), 1.0e-4)
    test.assertGreater(_pinch_drop(device, load), 1.0e-2)
    test.assertGreater(_pinch_drop(device, 17.0, stick_slip_friction=True), 1.0e-2)


def test_captured_notify_updates_the_static_coefficient(test, device):
    """A captured shape notification replays an in-place edit of ``shape_material_mu_static``."""
    model = _flat_model(device)
    solver = SolverSteel(model, contact_friction_scale=2.0, stick_slip_friction=True)
    with wp.ScopedCapture(device) as capture:
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    model.shape_material_mu_static.fill_(0.9)
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(solver._shape_mu_static.numpy()[: model.shape_count], 1.8, rtol=1.0e-6)
    np.testing.assert_allclose(solver._shape_mu.numpy()[: model.shape_count], 2.0 * MU_KINETIC, rtol=1.0e-6)


def test_step_history_repeats_the_slip_flags(test, device):
    """A step-history restore brings back which anchors slipped, so the replay repeats the original steps."""
    model = _flat_model(device)
    solver = SolverSteel(model, stick_slip_friction=True)
    rollout = _Rollout(model, solver)
    pull = 0.45 * rollout.mass * GRAVITY  # between the bounds: the box keeps sliding once it moves
    rollout.set_speed(0.5)
    rollout.run(30, pull)
    history = solver.step_history(rollout.pipeline)
    test.assertIn("friction_patches.stick_slip_slipped", history.buffer_names)
    fields = ("joint_q", "joint_qd", "body_q", "body_qd")
    saved = {name: getattr(rollout.state, name).numpy().copy() for name in fields}
    speed = rollout.speed
    solver.save_step_history(history, rollout.state)
    test.assertGreater(int(solver._stick_slip_slipped.numpy().sum()), 0)
    reference = np.array([rollout.step(pull) for _ in range(20)])
    # Stop the box, so its anchors stick and the slip flags clear before the restore.
    rollout.set_speed(0.0)
    rollout.run(60)
    test.assertEqual(int(solver._stick_slip_slipped.numpy().sum()), 0)
    for name in fields:
        getattr(rollout.state, name).assign(saved[name])
    rollout.speed = speed
    solver.restore_step_history(history)
    np.testing.assert_array_equal(np.array([rollout.step(pull) for _ in range(20)]), reference)


def test_ramp_holds_with_temporal_iterations(test, device):
    """The slip speed compares with the whole step's friction, not with the last temporal sweep's."""
    model, downhill = _ramp_model(device)
    options = {
        "articulated_contact_response": "propagation",
        "propagation_same_articulation_rows": True,
        "temporal_iterations": True,
        "contact_hertz": 20.0,
    }
    solver = SolverSteel(model, stick_slip_friction=True, **options)
    test.assertGreater(solver._temporal_steps, 1)
    rollout = _Rollout(model, solver, downhill)
    start = rollout.state.body_q.numpy()[0, :3].copy()
    rollout.run(240)
    test.assertLess(np.linalg.norm(rollout.state.body_q.numpy()[0, :3] - start), 1.0e-2)


class TestSteelStickSlipFriction(unittest.TestCase):
    pass


for _fn in (
    test_ramp_holds_between_the_two_angles,
    test_ramp_holds_at_six_iterations,
    test_ramp_slides_at_the_kinetic_acceleration_once_pushed,
    test_ramp_with_equal_coefficients_slides_from_rest,
    test_pull_breaks_away_at_static_slides_at_kinetic_and_sticks_again,
    test_static_coefficients_combine_like_mu,
    test_contact_friction_scale_scales_both_coefficients,
    test_option_off_ignores_the_static_coefficient,
    test_equal_coefficients_are_bitwise_equal_with_the_option_on,
    test_run_to_run_determinism,
    test_notify_changes_the_breakaway_force,
    test_runtime_edit_of_mu_alone,
    test_reset_starts_anchors_sticking,
    test_reused_slot_starts_anchors_sticking,
    test_non_finite_static_coefficient_is_rejected,
    test_point_friction_warns_and_uses_mu,
    test_compact_friction_history_is_refused,
    test_ellipsoid_limit_surface_is_refused,
    test_differentiable_is_refused,
    test_pinch_between_articulated_pads_holds_up_to_the_static_bound,
    test_patch_keeps_the_static_coefficient_of_the_loaded_pad,
    test_kinematic_platform_mass_does_not_change_sliding_friction,
    test_touchdown_after_contact_free_steps_starts_sticking,
    test_static_bound_is_finite_with_a_tiny_kinetic_coefficient,
    test_frictionless_pair_stays_frictionless,
    test_welded_platform_mass_does_not_change_sliding_friction,
    test_slip_speed_counts_only_bodies_that_can_move,
    test_a_joint_outside_the_tree_does_not_change_slip_mobility,
    test_stale_static_coefficients_below_mu_share_a_patch,
    test_static_share_survives_an_underflowed_kinetic_share,
    test_static_bound_follows_the_anchor_shares,
    test_static_coefficients_are_stored_only_with_the_option,
    test_step_history_repeats_the_slip_flags,
    test_ramp_holds_with_temporal_iterations,
):
    add_function_test(TestSteelStickSlipFriction, _fn.__name__, _fn, devices=get_test_devices())

add_function_test(
    TestSteelStickSlipFriction,
    test_captured_notify_updates_the_static_coefficient.__name__,
    test_captured_notify_updates_the_static_coefficient,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
