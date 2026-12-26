# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction patches at the solved center of pressure (``friction_patch_center_of_pressure="solved"``).

References are quasi-static (no tipping) integrations of a rigid 0.1 m cube on a plane, mu 0.5, with a linear
pressure that balances the friction and load moments about the center of mass: Coulomb friction integrated over the
face ("continuum") and the ellipsoid limit surface centered at that pressure center with the pressure-weighted
radius ("pressure ellipsoid", the model this option implements).
"""

import math
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_SOLVED = {"friction_patch_limit_surface": "ellipsoid", "friction_patch_center_of_pressure": "solved"}


def _quat_z(angle):
    return wp.quat(0.0, 0.0, math.sin(0.5 * angle), math.cos(0.5 * angle))


def _yaw(q):
    return 2.0 * math.atan2(float(q[5]), float(q[6]))


def _cubes(device, yaws, options, half_height=0.05, slope=0.0):
    """Cubes (0.1 m wide, 1 kg at 0.05 m half height) 1 m apart on the ground; gravity tilted by ``slope`` about y."""
    gravity = (9.81 * math.sin(slope), 0.0, -9.81 * math.cos(slope))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=gravity)
    SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=0.05 / half_height * 1000.0)
    builder.add_ground_plane(cfg=cfg)
    for i, yaw in enumerate(yaws):
        body = builder.add_body(xform=wp.transform(wp.vec3(0.0, float(i), half_height), _quat_z(yaw)))
        builder.add_shape_box(body, hx=0.05, hy=0.05, hz=half_height, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, **options)
    solver._default_angular_damping.fill_(0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])

    def step(dt, wrenches=None):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        if wrenches is not None:
            states[0].body_f.assign(np.asarray(wrenches, dtype=np.float32))
        solver.step(states[0], states[1], control, contacts, dt)
        states.reverse()

    return model, solver, step, states


def _launch(states, velocities):
    qd = np.asarray(velocities, dtype=np.float32)
    states[0].body_qd.assign(qd)
    states[0].joint_qd.assign(qd.reshape(-1))


def _spin_slide_drift(device, options, headings):
    """Lateral drift [m] (left of the launch velocity) of a cube launched at 0.5 m/s with 10 rad/s, after 0.6 s."""
    _model, _solver, step, states = _cubes(device, [0.0] * len(headings), options)
    for _ in range(24):
        step(1.0 / 240.0)
    start = states[0].body_q.numpy()[:, :2].copy()
    _launch(states, [[0.5 * math.cos(h), 0.5 * math.sin(h), 0.0, 0.0, 0.0, 10.0] for h in headings])
    for _ in range(144):
        step(1.0 / 240.0)
    moved = states[0].body_q.numpy()[:, :2] - start
    return np.array([-math.sin(h) * d[0] + math.cos(h) * d[1] for h, d in zip(headings, moved, strict=True)])


def test_spinning_square_drifts_alike_at_every_heading(test, device):
    """A cube sliding at 0.5 m/s while spinning at 10 rad/s drifts to the right of its velocity by the friction
    moment's forward load: about -8 mm for the pressure ellipsoid (-8.8 mm continuum) at every heading. Anchors on
    one footprint diagonal at the static center drift +2.5 to +7.6 mm, ellipsoid at the static center 0 to +0.8 mm."""
    headings = [0.0, math.pi / 4.0, math.pi / 2.0, math.pi]
    drift = _spin_slide_drift(device, _SOLVED, headings)
    test.assertLess(float(drift.max() - drift.min()), 1.0e-4, msg=str(drift))
    for value in drift:
        test.assertTrue(-9.5e-3 < value < -6.5e-3, msg=str(drift))


def test_off_centre_push_turns_like_the_pressure_ellipsoid(test, device):
    """A 6 N push (1.22 mu W) at 3 cm beside the center of mass, at its height, for 0.3 s turns the cube -2.08 rad and
    moves it 24 mm sideways at every footprint yaw (pressure ellipsoid -2.08 rad and 23.7 mm, continuum -2.26 rad and
    30 mm; at the static center the ellipsoid turns -1.83 rad and moves 43 mm, the anchors -0.9 rad)."""
    yaws = [0.0, math.pi / 4.0]
    _model, _solver, step, states = _cubes(device, yaws, _SOLVED)
    for _ in range(24):
        step(1.0 / 240.0)
    start = states[0].body_q.numpy().copy()
    for _ in range(72):
        q = states[0].body_q.numpy()
        wrenches = []
        for i in range(len(yaws)):
            yaw = _yaw(q[i])
            force = np.array([6.0 * math.cos(yaw), 6.0 * math.sin(yaw), 0.0])
            arm = np.array([-0.03 * math.sin(yaw), 0.03 * math.cos(yaw), 0.0])
            wrenches.append([*force, *np.cross(arm, force)])
        step(1.0 / 240.0, wrenches)
    q = states[0].body_q.numpy()
    turns = []
    for i, yaw in enumerate(yaws):
        turn = _yaw(q[i]) - _yaw(start[i])
        moved = q[i, :2] - start[i, :2]
        side = -math.sin(yaw) * moved[0] + math.cos(yaw) * moved[1]
        turns.append(turn)
        test.assertAlmostEqual(turn, -2.08, delta=0.08)
        test.assertAlmostEqual(side, -0.0237, delta=0.003)
    test.assertAlmostEqual(turns[0], turns[1], delta=2.0e-3)


def _static_push_travel(device, options, factor):
    """Travel [m] in 1 s of a cube under ``factor`` times the continuum slip limit (3.887 N) of a force at 2 cm beside
    the center of mass, at its height, at footprint yaws 0 and 45 degrees."""
    yaws = [0.0, math.pi / 4.0]
    _model, _solver, step, states = _cubes(device, yaws, options)
    for _ in range(24):
        step(1.0 / 240.0)
    start = states[0].body_q.numpy().copy()
    push = factor * 3.887
    for _ in range(240):
        q = states[0].body_q.numpy()
        wrenches = []
        for i in range(len(yaws)):
            yaw = _yaw(q[i])
            force = np.array([push * math.cos(yaw), push * math.sin(yaw), 0.0])
            arm = np.array([-0.02 * math.sin(yaw), 0.02 * math.cos(yaw), 0.0])
            wrenches.append([*force, *np.cross(arm, force)])
        step(1.0 / 240.0, wrenches)
    return np.linalg.norm(states[0].body_q.numpy()[:, :2] - start[:, :2], axis=1)


def test_load_shift_lowers_the_twist_limit(test, device):
    """An off-centre push at the center of mass's height loads the front edge, so the face slips at 1.1 of the continuum
    limit and holds at 0.9. At the static center the ellipsoid (and the anchors) hold the push at 1.1."""
    np.testing.assert_array_less(_static_push_travel(device, _SOLVED, 0.9), 1.0e-4)
    test.assertTrue(np.all(_static_push_travel(device, _SOLVED, 1.1) > 1.0e-2))


def test_slope_holds_at_nine_tenths_of_the_slip_limit(test, device):
    """A cube and a box twice as tall hold on a slope of tan = 0.9 mu at footprint yaws 0 and 45 degrees: their front
    edges carry most of the load and the friction resultant follows it."""
    for half_height in (0.05, 0.1):
        _model, _solver, step, states = _cubes(
            device, [0.0, math.pi / 4.0], _SOLVED, half_height=half_height, slope=math.atan(0.45)
        )
        for _ in range(24):
            step(1.0 / 240.0)
        start = states[0].body_q.numpy().copy()
        for _ in range(240):
            step(1.0 / 240.0)
        moved = np.linalg.norm(states[0].body_q.numpy()[:, :2] - start[:, :2], axis=1)
        with test.subTest(half_height=half_height):
            np.testing.assert_array_less(moved, 1.0e-4)


def test_sliding_center_of_pressure_moves_forward(test, device):
    """The carried center of a resting cube is under its center of mass; while it slides without spin it lies mu h =
    2.5 cm ahead of it (the friction moment balanced by the pressure), and the shares and anchors follow."""
    _model, solver, step, states = _cubes(device, [0.0], _SOLVED)
    for _ in range(24):
        step(1.0 / 240.0)
    patches = solver._friction_patches
    pressure = patches.current.pressure.numpy()
    valid = patches.current.body_b.numpy() >= 0
    np.testing.assert_allclose(pressure[valid][:4, :2], 0.0, atol=2.0e-4)
    _launch(states, [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    for _ in range(6):
        step(1.0 / 240.0)
    pressure = patches.current.pressure.numpy()
    test.assertAlmostEqual(float(pressure[0, 0]), 0.025, delta=0.0025)
    test.assertAlmostEqual(float(pressure[0, 1]), 0.0, delta=1.0e-3)

    # Restoring the pressure after reset also restores which bodies can use it.
    history = solver.step_history()
    solver.save_step_history(history, state=states[0])
    regions = patches.body_regions.numpy().copy()
    test.assertTrue(np.any(regions == 1))
    solver.reset(states[0])
    np.testing.assert_array_equal(patches.body_regions.numpy(), 0)
    solver.restore_step_history(history, state=states[0])
    np.testing.assert_array_equal(patches.body_regions.numpy(), regions)


def _pinch(device, options, factor, roll):
    """Two pads on x sliders squeeze a 0.2 kg box with 4 N each; the box carries its weight and a torque about x of
    ``factor`` times the twist limit of two uniformly pressed 6 cm pads (continuum, 2 x 0.03763 N m). The pads and
    box are rolled by ``roll`` about x. Returns the box rotation [rad] after 1 s at 240 Hz."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0)
    q = wp.quat(math.sin(0.5 * roll), 0.0, 0.0, math.cos(0.5 * roll))
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), q))
    builder.add_shape_box(
        box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, density=200.0)
    )
    for side in (-1.0, 1.0):
        xform = wp.transform(wp.vec3(0.0649 * side, 0.0, 0.5), q)
        pad = builder.add_link(mass=0.2, inertia=wp.mat33(np.eye(3) * 2.0e-4), xform=xform)
        builder.add_shape_box(pad, hx=0.015, hy=0.03, hz=0.03, cfg=cfg)
        joint = builder.add_joint_prismatic(-1, pad, parent_xform=xform, axis=(-side, 0.0, 0.0))
        builder.add_articulation([joint])
    model = builder.finalize(device=device)
    solver = SolverSteel(model, **options)
    solver._default_angular_damping.fill_(0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    squeeze = np.zeros(model.joint_dof_count, dtype=np.float32)
    squeeze[-2:] = 4.0  # the two pad sliders follow the box's free joint
    control.joint_f.assign(squeeze)
    wrench = np.zeros((model.body_count, 6), dtype=np.float32)
    wrench[box, 3] = factor * 2.0 * 0.037628
    start = states[0].body_q.numpy()[box].copy()
    for _ in range(240):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        states[0].body_f.assign(wrench)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
        states.reverse()
    end = states[0].body_q.numpy()[box]
    relative = wp.quat(*end[3:]) * wp.quat_inverse(wp.quat(*start[3:]))
    return 2.0 * math.asin(min(1.0, abs(float(relative[0]))))


def test_pinch_holds_twist_inside_the_limit(test, device):
    """A box in a pinch has two regions, so a common shift of their centers is a null mode of the rigid solve; the
    option keeps the static estimate there. The pinch holds 0.9 of the twist limit and slips at 1.1 at rolls 0 and
    45 degrees (the anchors hold 1.1)."""
    for roll in (0.0, math.pi / 4.0):
        with test.subTest(roll=roll):
            test.assertLess(_pinch(device, _SOLVED, 0.9, roll), 2.0e-3)
            test.assertGreater(_pinch(device, _SOLVED, 1.1, roll), 0.3)


def _reset_run(device, options, slide, mask, reset=True):
    """One resting cube per world, 1 m apart. The cubes with ``slide`` set slide at 1 m/s for 6 steps; the cubes of
    the worlds ``mask`` selects (every world for None) are then put back at rest and, with ``reset``, the solver is
    reset with ``mask``; every cube is pushed with 4 N at 2 cm beside its center of mass for 3 steps. Returns the
    final body poses and velocities."""
    template = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    body = template.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    template.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    builder.add_ground_plane(cfg=cfg)
    builder.replicate(template, len(slide), spacing=(0.0, 1.0, 0.0))
    model = builder.finalize(device=device)
    solver = SolverSteel(model, **options)
    solver._default_angular_damping.fill_(0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])

    def step(wrenches=None):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        if wrenches is not None:
            states[0].body_f.assign(wrenches)
        solver.step(states[0], states[1], control, contacts, 1.0 / 240.0)
        states.reverse()

    for _ in range(24):
        step()
    names = ("body_q", "body_qd", "joint_q", "joint_qd")
    rest = {name: getattr(states[0], name).numpy().copy() for name in names}
    _launch(states, [[1.0 if moving else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] for moving in slide])
    for _ in range(6):
        step()
    selected = np.ones(len(slide), dtype=bool) if mask is None else np.asarray(mask[: len(slide)], dtype=bool)
    for name in names:
        values = getattr(states[0], name).numpy()
        rows = values.reshape(len(slide), -1)
        rows[selected] = rest[name].reshape(len(slide), -1)[selected]
        getattr(states[0], name).assign(values)
    if reset:
        solver.reset(states[0], None if mask is None else wp.array(mask, dtype=wp.bool, device=device))
    wrenches = np.zeros((len(slide), 6), dtype=np.float32)
    wrenches[:, 0] = 4.0
    wrenches[:, 5] = -0.02 * 4.0
    for _ in range(3):
        step(wrenches)
    return states[0].body_q.numpy(), states[0].body_qd.numpy()


def test_reset_discards_the_solved_center(test, device):
    """After a reset, a cube that slid and was put back at rest moves bit for bit like one that rested: the center of
    pressure solved while it slid (2.5 cm ahead) is not used again. The ``"com"`` estimate does the same."""
    for options in (_SOLVED, {"friction_patch_limit_surface": "ellipsoid"}):
        with test.subTest(options=options):
            slid = _reset_run(device, options, [True], None)
            rested = _reset_run(device, options, [False], None)
            np.testing.assert_array_equal(slid[0], rested[0])
            np.testing.assert_array_equal(slid[1], rested[1])


def test_masked_reset_keeps_other_worlds_centers(test, device):
    """A reset of world 0 alone discards its solved center as a full reset does, and world 1, still sliding, keeps
    its own: it moves bit for bit as without the reset."""
    for options in (_SOLVED, {"friction_patch_limit_surface": "ellipsoid"}):
        with test.subTest(options=options):
            mask = [True, False, False]
            reset = _reset_run(device, options, [True, True], mask)
            rested = _reset_run(device, options, [False, True], mask)
            kept = _reset_run(device, options, [True, True], mask, reset=False)
            np.testing.assert_array_equal(reset[0][0], rested[0][0])
            np.testing.assert_array_equal(reset[1][0], rested[1][0])
            np.testing.assert_array_equal(reset[0][1], kept[0][1])
            np.testing.assert_array_equal(reset[1][1], kept[1][1])


def test_center_of_pressure_options(test, device):
    """Option values, the combinations it rejects or ignores, and no extra buffers by default."""
    model, solver, _step, _states = _cubes(device, [0.0], {})
    test.assertEqual(solver.friction_patch_center_of_pressure, "com")
    test.assertEqual(solver._friction_patches.current.pressure.shape[0], 0)
    test.assertEqual(solver._friction_patches.body_regions.shape[0], 0)
    with test.assertRaisesRegex(ValueError, "friction_patch_center_of_pressure"):
        SolverSteel(model, friction_patch_center_of_pressure="middle")
    with test.assertRaisesRegex(ValueError, "ellipsoid"):
        SolverSteel(model, friction_patch_center_of_pressure="solved")
    with test.assertRaisesRegex(NotImplementedError, "friction_history_compact"):
        SolverSteel(model, **_SOLVED, friction_history_compact=True)
    solved = SolverSteel(model, **_SOLVED)
    test.assertGreater(solved._friction_patches.current.pressure.shape[0], 0)
    with test.assertWarnsRegex(newton.NewtonWarning, "friction_patch_center_of_pressure"):
        point = SolverSteel(model, **_SOLVED, friction_anchor_beta=0.0)
    test.assertFalse(point._friction_patch_solved_pressure)


class TestSteelFrictionSolvedPressure(unittest.TestCase):
    pass


for _fn in (
    test_spinning_square_drifts_alike_at_every_heading,
    test_off_centre_push_turns_like_the_pressure_ellipsoid,
    test_load_shift_lowers_the_twist_limit,
    test_slope_holds_at_nine_tenths_of_the_slip_limit,
    test_sliding_center_of_pressure_moves_forward,
    test_pinch_holds_twist_inside_the_limit,
    test_reset_discards_the_solved_center,
    test_masked_reset_keeps_other_worlds_centers,
    test_center_of_pressure_options,
):
    add_function_test(TestSteelFrictionSolvedPressure, _fn.__name__, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
