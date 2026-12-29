# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Per-world health flags and the opt-in hold of SolverSteel (``world_health``)."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

WORLDS = 4
STEPS = 40
POISON_STEP = 10
DT = 1.0 / 240.0
BAD = SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT | SolverSteel.WORLD_HEALTH_SPEED_LIMIT


def _build_model(device):
    """Replicate a driven revolute link and two free boxes on the ground into ``WORLDS`` worlds."""
    one = newton.ModelBuilder(up_axis=newton.Axis.Z)
    link = one.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity()))
    one.add_shape_box(link, hx=0.02, hy=0.02, hz=0.1)
    joint = one.add_joint_revolute(
        -1, link, axis=(0, 1, 0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity())
    )
    one.add_articulation([joint])
    for i in range(2):
        box = one.add_body(xform=wp.transform(wp.vec3(0.3 + 0.15 * i, 0.0, 0.05), wp.quat_identity()))
        one.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05)
    one.add_ground_plane()
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(one, WORLDS)
    return builder.finalize(device=device)


def _world_slice(start, world):
    return slice(int(start[world]), int(start[world + 1]))


def _run(device, poison=None, steps=STEPS, on_step=None, **options):
    """Step the model, apply ``poison(k, state, control)`` before each step and return the final arrays."""
    model = _build_model(device)
    solver = SolverSteel(model, **options)
    pipeline = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    history = []
    for k in range(steps):
        pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        control.joint_f.zero_()
        if poison is not None:
            poison(k, state_0, control)
        solver.step(state_0, state_1, control, contacts, DT)
        history.append(
            {
                "status": solver.world_status.numpy().copy(),
                "body_q_in": state_0.body_q.numpy().copy(),
                "joint_q_in": state_0.joint_q.numpy().copy(),
            }
        )
        if on_step is not None:
            on_step(k, solver, state_1)
        state_0, state_1 = state_1, state_0
    final = {name: getattr(state_0, name).numpy().copy() for name in ("joint_q", "joint_qd", "body_q", "body_qd")}
    return model, solver, final, history


def _poison_body_f(k, state, control):
    if k == POISON_STEP:
        f = state.body_f.numpy()
        f[1, 0] = np.nan  # the first free box of world 0
        state.body_f.assign(f)


def _poison_joint_f(k, state, control):
    if k == POISON_STEP:
        f = control.joint_f.numpy()
        f[0] = np.nan  # the revolute DOF of world 0
        control.joint_f.assign(f)


def _poison_joint_q(k, state, control):
    if k == POISON_STEP:
        q = state.joint_q.numpy()
        q[0] = np.nan
        state.joint_q.assign(q)


def _poison_body_q(k, state, control):
    if k == POISON_STEP:
        q = state.body_q.numpy()
        q[0, 0] = np.inf  # the revolute link of world 0; the step refreshes it from joint_q
        state.body_q.assign(q)


_STARTS = {}
_CLEAN = {}


def _starts(device):
    """Return the per-world start arrays of bodies, coordinates and DOFs."""
    key = str(device)
    if key not in _STARTS:
        model = _build_model(device)
        _STARTS[key] = (
            model.body_world_start.numpy(),
            model.joint_coord_world_start.numpy(),
            model.joint_dof_world_start.numpy(),
        )
    return _STARTS[key]


def _clean(device):
    """Return the final arrays of a clean run with the default options (computed once per device)."""
    key = str(device)
    if key not in _CLEAN:
        _CLEAN[key] = _run(device)[2]
    return _CLEAN[key]


def _assert_other_worlds_equal(test, device, final, reference):
    body_start, coord_start, dof_start = _starts(device)
    for world in range(1, WORLDS):
        for name, start in (
            ("body_q", body_start),
            ("body_qd", body_start),
            ("joint_q", coord_start),
            ("joint_qd", dof_start),
        ):
            sl = _world_slice(start, world)
            with test.subTest(world=world, array=name):
                np.testing.assert_array_equal(final[name][sl], reference[name][sl])


def _assert_world_finite(test, device, final, world):
    body_start, coord_start, _ = _starts(device)
    for name, start in (("body_q", body_start), ("joint_q", coord_start)):
        test.assertTrue(np.isfinite(final[name][_world_slice(start, world)]).all(), name)


def test_off_is_the_default_and_never_writes_the_status(test, device):
    _, solver, final, history = _run(device, _poison_body_f)
    test.assertEqual(solver.world_health, "off")
    test.assertTrue(np.isinf(solver.world_speed_limit))
    test.assertFalse(any(h["status"].any() for h in history))
    test.assertFalse(np.isfinite(final["body_q"][_world_slice(_starts(device)[0], 0)]).all())
    _assert_other_worlds_equal(test, device, final, _clean(device))


def test_flag_reports_a_nan_body_force_and_changes_no_state(test, device):
    _, _, off, _ = _run(device, _poison_body_f)
    _, _, final, history = _run(device, _poison_body_f, world_health="flag")
    for name in off:
        np.testing.assert_array_equal(final[name], off[name], err_msg=name)
    test.assertFalse(history[POISON_STEP - 1]["status"].any())
    status = history[POISON_STEP]["status"]
    test.assertEqual(
        int(status[0]), SolverSteel.WORLD_HEALTH_NONFINITE_FORCE | SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT
    )
    test.assertFalse(status[1:].any())
    # The next step reads the non-finite state, and the bits latch.
    test.assertTrue(history[-1]["status"][0] & SolverSteel.WORLD_HEALTH_NONFINITE_INPUT)


def test_flag_reports_a_nan_joint_force(test, device):
    _, _, _, history = _run(device, _poison_joint_f, world_health="flag")
    status = history[POISON_STEP]["status"]
    test.assertTrue(status[0] & SolverSteel.WORLD_HEALTH_NONFINITE_FORCE)
    test.assertTrue(status[0] & SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT)
    test.assertFalse(status[1:].any())


def test_flag_reports_a_nan_joint_coordinate(test, device):
    _, _, _, history = _run(device, _poison_joint_q, world_health="flag")
    status = history[POISON_STEP]["status"]
    test.assertTrue(status[0] & SolverSteel.WORLD_HEALTH_NONFINITE_INPUT)
    test.assertTrue(status[0] & SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT)
    test.assertFalse(status[1:].any())


def test_flag_reports_a_nonfinite_body_pose_that_the_step_overwrites(test, device):
    # The step refreshes the input body_q of articulated bodies from joint_q, so the check must read it first.
    _, _, final, history = _run(device, _poison_body_q, world_health="flag")
    status = history[POISON_STEP]["status"]
    test.assertEqual(int(status[0]), SolverSteel.WORLD_HEALTH_NONFINITE_INPUT)
    test.assertFalse(status[1:].any())
    test.assertFalse(history[POISON_STEP - 1]["status"].any())
    _assert_world_finite(test, device, final, 0)
    _assert_other_worlds_equal(test, device, final, _clean(device))


def test_flag_with_shared_states_reports_only_what_the_step_read(test, device):
    """With ``state_out`` sharing the arrays of ``state_in``, a non-finite output is not reported as an input."""
    model = _build_model(device)
    solver = SolverSteel(model, world_health="flag")
    pipeline = newton.CollisionPipeline(model, contact_matching="latest")
    contacts = pipeline.contacts()
    state, control = model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    for k in range(POISON_STEP + 1):
        pipeline.collide(state, contacts)
        state.clear_forces()
        _poison_body_f(k, state, control)
        solver.step(state, state, control, contacts, DT)
        if k < POISON_STEP:
            test.assertFalse(solver.world_status.numpy().any())
    status = solver.world_status.numpy()
    test.assertEqual(
        int(status[0]), SolverSteel.WORLD_HEALTH_NONFINITE_FORCE | SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT
    )
    test.assertFalse(status[1:].any())


def test_hold_keeps_the_last_pose_and_isolates_the_world(test, device):
    for poison in (_poison_body_f, _poison_joint_f):
        for options in (
            {},
            {"contact_warmstart": True},
            {"enable_sleeping": True},
            {"articulated_contact_response": "propagation", "contact_warmstart": True},
            {"reuse_kinematics": True, "velocity_terms_theta": 0.5},
        ):
            with test.subTest(poison=poison.__name__, **options):
                clean = _run(device, **options)[2]
                held_pose = {}

                def record(k, solver, state_out, held_pose=held_pose):
                    if k == POISON_STEP:
                        held_pose.update(
                            body_q=state_out.body_q.numpy().copy(), body_qd=state_out.body_qd.numpy().copy()
                        )

                _, _, final, history = _run(device, poison, on_step=record, world_health="hold", **options)
                world0 = _world_slice(_starts(device)[0], 0)
                # The held output is the step's input pose at zero velocity.
                np.testing.assert_array_equal(held_pose["body_q"][world0], history[POISON_STEP]["body_q_in"][world0])
                np.testing.assert_array_equal(held_pose["body_qd"][world0], 0.0)
                test.assertTrue(history[POISON_STEP]["status"][0] & SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT)
                # The held world keeps stepping from a finite state, and the status keeps the event.
                _assert_world_finite(test, device, final, 0)
                test.assertFalse(history[-1]["status"][0] & SolverSteel.WORLD_HEALTH_NONFINITE_INPUT)
                _assert_other_worlds_equal(test, device, final, clean)


def test_hold_of_a_nan_input_uses_the_reference_pose(test, device):
    held = {}

    def record(k, solver, state_out):
        if k == POISON_STEP:
            held.update(joint_q=state_out.joint_q.numpy().copy(), body_q=state_out.body_q.numpy().copy())

    model, _, final, history = _run(device, _poison_joint_q, on_step=record, world_health="hold")
    coords = _world_slice(_starts(device)[1], 0)
    bodies = _world_slice(_starts(device)[0], 0)
    np.testing.assert_array_equal(held["joint_q"][coords], model.joint_q.numpy()[coords])
    np.testing.assert_array_equal(held["body_q"][bodies], model.body_q.numpy()[bodies])
    test.assertTrue(history[POISON_STEP]["status"][0] & SolverSteel.WORLD_HEALTH_NONFINITE_INPUT)
    _assert_world_finite(test, device, final, 0)
    _assert_other_worlds_equal(test, device, final, _clean(device))


def test_speed_limit_flags_and_holds(test, device):
    def kick(k, state, control):
        if k == POISON_STEP:
            # The second free box of world 0 moves up at 50 m/s; the first three DOFs of its free joint are linear.
            qd = state.joint_qd.numpy()
            qd[1 + 6 + 2] = 50.0
            state.joint_qd.assign(qd)

    _, _, _, history = _run(device, kick, world_health="flag", world_speed_limit=10.0)
    status = history[POISON_STEP]["status"]
    test.assertEqual(int(status[0]), SolverSteel.WORLD_HEALTH_SPEED_LIMIT)
    test.assertFalse(status[1:].any())
    test.assertFalse(history[POISON_STEP - 1]["status"].any())

    held = {}

    def record(k, solver, state_out):
        if k == POISON_STEP:
            held.update(body_qd=state_out.body_qd.numpy().copy())

    _, _, final, _ = _run(device, kick, on_step=record, world_health="hold", world_speed_limit=10.0)
    np.testing.assert_array_equal(held["body_qd"][_world_slice(_starts(device)[0], 0)], 0.0)
    _assert_world_finite(test, device, final, 0)
    _assert_other_worlds_equal(test, device, final, _clean(device))
    # A limit that nothing reaches never trips.
    _, _, _, history = _run(device, world_health="flag", world_speed_limit=1.0e3)
    test.assertFalse(any(h["status"].any() for h in history))


def test_reset_clears_the_selected_worlds(test, device):
    def poison_all(k, state, control):
        if k == POISON_STEP:
            f = state.body_f.numpy()
            f[:, 0] = np.nan
            state.body_f.assign(f)

    model, solver, _, _ = _run(device, poison_all, steps=POISON_STEP + 1, world_health="hold")
    test.assertTrue((solver.world_status.numpy()[:WORLDS] & SolverSteel.WORLD_HEALTH_NONFINITE_OUTPUT).all())
    mask = np.zeros(WORLDS + 1, dtype=bool)
    mask[1] = True
    state = model.state()
    solver.reset(state, world_mask=wp.array(mask, dtype=wp.bool, device=model.device))
    status = solver.world_status.numpy()
    test.assertEqual(int(status[1]), 0)
    test.assertTrue(status[[0, 2, 3]].all())
    solver.reset(state)
    test.assertFalse(solver.world_status.numpy().any())


def test_options_are_validated(test, device):
    model = _build_model(device)
    with test.assertRaisesRegex(ValueError, "world_health"):
        SolverSteel(model, world_health="on")
    for limit in (0.0, -1.0, float("nan")):
        with test.subTest(limit=limit), test.assertRaisesRegex(ValueError, "world_speed_limit"):
            SolverSteel(model, world_speed_limit=limit)
    with test.assertRaisesRegex(ValueError, "world_health='off'"):
        SolverSteel(model, differentiable=True, world_health="flag")
    solver = SolverSteel(model, world_health="hold", world_speed_limit=5)
    test.assertEqual(solver.world_health, "hold")
    test.assertEqual(solver.world_speed_limit, 5.0)
    test.assertEqual(solver.world_status.shape, (WORLDS + 1,))
    with test.assertRaises(AttributeError):
        solver.world_health = "off"


class TestSteelWorldHealth(unittest.TestCase):
    pass


devices = get_test_devices()
for _fn in (
    test_off_is_the_default_and_never_writes_the_status,
    test_flag_reports_a_nan_body_force_and_changes_no_state,
    test_flag_reports_a_nan_joint_force,
    test_flag_reports_a_nan_joint_coordinate,
    test_flag_reports_a_nonfinite_body_pose_that_the_step_overwrites,
    test_flag_with_shared_states_reports_only_what_the_step_read,
    test_hold_keeps_the_last_pose_and_isolates_the_world,
    test_hold_of_a_nan_input_uses_the_reference_pose,
    test_speed_limit_flags_and_holds,
    test_reset_clears_the_selected_worlds,
    test_options_are_validated,
):
    add_function_test(TestSteelWorldHealth, _fn.__name__, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
