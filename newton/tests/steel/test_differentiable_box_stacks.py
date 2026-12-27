# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Gradients of two-box stacks with friction patches: large on small, offset equal boxes and overhangs.

Two parts of the step depend on where box-box contacts sit. The normal rows' contact points stay body-fixed unless
``contact_geometry_derivatives`` differentiates them; a large box on a small one, an overhang and offset equal boxes
need that, and a point where the two faces' edges cross must follow both edges. The friction anchors sit at the ends
of the faces' overlap; ``patch_location_derivative="overlap"`` derives them from the overlap's corners.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 60.0
_MU = (0.35, 0.4, 0.45)
# Half extents of the lower and upper box, the upper box's offset and the initial velocities (lower vx, upper vx, vy).
_SCENES = {
    "large_on_small": ((0.05, 0.04, 0.05), (0.1, 0.08, 0.05), (0.0, 0.0), (0.6, 0.9, 0.2)),
    "offset_equal": ((0.05, 0.05, 0.05), (0.05, 0.05, 0.05), (0.03, 0.02), (0.6, 0.9, 0.2)),
    "overhang": ((0.1, 0.08, 0.05), (0.05, 0.04, 0.05), (0.08, 0.0), (0.6, 0.9, 0.2)),
}


def _build(device, scene):
    lower, upper, offset, _velocity = _SCENES[scene]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    b0 = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, lower[2] - 0.0005), wp.quat_identity()))
    builder.add_shape_box(b0, hx=lower[0], hy=lower[1], hz=lower[2], cfg=cfg)
    b1 = builder.add_body(
        xform=wp.transform(wp.vec3(offset[0], offset[1], 2.0 * lower[2] + upper[2] - 0.001), wp.quat_identity())
    )
    builder.add_shape_box(b1, hx=upper[0], hy=upper[1], hz=upper[2], cfg=cfg)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    model.shape_material_mu.assign(np.asarray(_MU, np.float32))
    return model


def _initial_velocity(scene):
    velocity = _SCENES[scene][3]
    qd = np.zeros(12, np.float32)
    qd[0], qd[6], qd[7] = velocity
    return qd


def _options(location, geometry=True, **kwargs):
    return steel.DifferentiableOptions(
        pgs_adjoint="unrolled",
        forward="production",
        patch_location_derivative=location,
        contact_geometry_derivatives=geometry,
        checked_parameters=(),
        **kwargs,
    )


def _weights():
    return (1.0 + 0.3 * np.cos(np.arange(12))).astype(np.float32)


def _rollout(device, scene, options, steps, qd_shift=None, mu=None, tape=False):
    """Weighted final velocity sum; with ``tape``, also its qd0 and shape_material_mu gradients."""
    with wp.ScopedDevice(device):
        model = _build(device, scene)
        if mu is not None:
            model.shape_material_mu.assign(np.asarray(mu, np.float32))
        solver = SolverSteel(model, iterations=200, differentiable=True, differentiable_options=options)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(steps + 1)]
        qd0 = _initial_velocity(scene)
        if qd_shift is not None:
            qd0 = (qd0 + qd_shift).astype(np.float32)
        states[0].joint_qd.assign(qd0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        recorder = wp.Tape() if tape else None
        for k in range(steps):
            pipeline.collide(states[k], contacts)
            if recorder is not None:
                with recorder:
                    solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
            else:
                solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
        weights = _weights()
        loss = float(np.dot(states[-1].joint_qd.numpy().astype(np.float64), weights))
        if recorder is None:
            return loss
        recorder.backward(grads={states[-1].joint_qd: wp.array(weights, dtype=float)})
        return (
            loss,
            states[0].joint_qd.grad.numpy().astype(np.float64).copy(),
            model.shape_material_mu.grad.numpy().astype(np.float64).copy(),
        )


def _qd_error(device, scene, options, steps=4, eps=1.0e-3):
    _loss, grad, _mu_grad = _rollout(device, scene, options, steps, tape=True)
    fd = np.zeros(12)
    for i in range(12):
        shift = np.zeros(12)
        shift[i] = eps
        fd[i] = (_rollout(device, scene, options, steps, shift) - _rollout(device, scene, options, steps, -shift)) / (
            2.0 * eps
        )
    return float(np.abs(grad - fd).max() / np.abs(fd).max()), grad, fd


def _mu_error(device, scene, options, steps=4, eps=1.0e-3):
    _loss, _grad, grad = _rollout(device, scene, options, steps, tape=True)
    fd = np.zeros(3)
    for s in range(3):
        mu = np.asarray(_MU, np.float64)
        up, down = mu.copy(), mu.copy()
        up[s] += eps
        down[s] -= eps
        fd[s] = (_rollout(device, scene, options, steps, mu=up) - _rollout(device, scene, options, steps, mu=down)) / (
            2.0 * eps
        )
    return float(np.abs(grad - fd).max() / np.abs(fd).max()), grad, fd


def test_large_on_small_qd_gradient(test, device):
    """A large box sliding on a small one: its normal rows' points are the small box's corners, which do not move
    with the large box. With contact geometry derivatives the unrolled qd0 gradient matches central differences
    (measured 9e-4); with body-fixed points it is about 70 % off."""
    error, grad, fd = _qd_error(device, "large_on_small", _options("overlap"))
    test.assertLess(error, 1.0e-2, msg=f"tape {grad} fd {fd}")


def test_offset_equal_qd_gradient(test, device):
    """Offset equal boxes: two overlap corners are edge crossings (measured 1.3e-3; body-fixed points about 120 %)."""
    error, grad, fd = _qd_error(device, "offset_equal", _options("overlap"))
    test.assertLess(error, 1.0e-2, msg=f"tape {grad} fd {fd}")


def test_overhang_qd_gradient(test, device):
    """A small box overhanging the larger box's edge and tipping onto it: the anchors' ends are an edge crossing and
    a corner of the small box, then two crossings once its inner corners lift. ``"overlap"`` measures 7e-4;
    ``"face_edge"`` 1e-1 and the midpoint 2e-1."""
    error, grad, fd = _qd_error(device, "overhang", _options("overlap"))
    test.assertLess(error, 1.0e-2, msg=f"tape {grad} fd {fd}")


def test_overhang_mu_gradient(test, device):
    """The overhang's ``shape_material_mu`` gradient (measured 1.8e-3; ``"face_edge"`` 4.9e-2)."""
    error, grad, fd = _mu_error(device, "overhang", _options("overlap"))
    test.assertLess(error, 1.0e-2, msg=f"tape {grad} fd {fd}")


def _anchor_locations(model, solver, pipeline, contacts, q, qd):
    state = model.state(requires_grad=True)
    out = model.state(requires_grad=True)
    state.joint_q.assign(q.astype(np.float32))
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pipeline.collide(state, contacts)
    with wp.Tape():
        solver.step(state, out, model.control(), contacts, _DT)
    buffers = out._steel_differentiable_buffers.contacts
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape1 = contacts.rigid_contact_shape1.numpy()[:count]
    weight = solver._friction_patches.view.weight.numpy()[:count]
    anchors = [c for c in range(count) if weight[c] > 0.0 and shape0[c] == 0 and shape1[c] == 1]
    return anchors, buffers.patch_view.point_a.numpy()[anchors].astype(np.float64), buffers, state


def _planar_motion(rotation, local, d):
    return np.array([d[0], d[1], 0.0]) + d[2] * np.cross([0.0, 0.0, 1.0], rotation @ local)


def test_overlap_map_matches_build_differences(test, device):
    """Each overlap anchor's map predicts the patch build's location change under planar pose changes of either box
    (overhang after 4 steps, where the small box's inner corners have lifted: both anchors are edge crossings)."""
    with wp.ScopedDevice(device):
        model = _build(device, "overhang")
        solver = SolverSteel(model, iterations=200, differentiable=True, differentiable_options=_options("overlap"))
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        states = [model.state() for _ in range(4)]
        states[0].joint_qd.assign(_initial_velocity("overhang"))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        for k in range(3):
            pipeline.collide(states[k], contacts)
            solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
        q = states[3].joint_q.numpy().astype(np.float64)
        qd = states[3].joint_qd.numpy()
        anchors, _location, buffers, state = _anchor_locations(model, solver, pipeline, contacts, q, qd)
        test.assertEqual(len(anchors), 2)
        np.testing.assert_array_equal(buffers.patch_weight_a.numpy()[anchors], -1.0)
        maps = buffers.patch_location_map.numpy()[anchors].astype(np.float64)
        local = (buffers.patch_local_a.numpy()[anchors], buffers.patch_local_b.numpy()[anchors])
        rotations = [wp.quat_to_matrix(wp.quat(*state.body_q.numpy()[body][3:])) for body in (0, 1)]
        rotations = [np.array(r, np.float64).reshape(3, 3) for r in rotations]
        eps = 1.0e-5
        worst = 0.0
        for body in (0, 1):
            for comp in range(3):
                shift = np.zeros(14)
                d = np.zeros(3)
                d[comp] = 1.0
                if comp < 2:
                    shift[7 * body + comp] = eps
                else:
                    x2, y2, z2, w2 = q[7 * body + 3 : 7 * body + 7]
                    s, c = np.sin(eps / 2.0), np.cos(eps / 2.0)
                    turned = np.array([c * x2 - s * y2, c * y2 + s * x2, c * z2 + s * w2, c * w2 - s * z2])
                    shift[7 * body + 3 : 7 * body + 7] = turned - q[7 * body + 3 : 7 * body + 7]
                plus = _anchor_locations(model, solver, pipeline, contacts, q + shift, qd)
                minus = _anchor_locations(model, solver, pipeline, contacts, q - shift, qd)
                test.assertEqual(plus[0], anchors)
                test.assertEqual(minus[0], anchors)
                fd = (plus[1] - minus[1]) / (2.0 * eps)
                for i in range(2):
                    predicted = np.zeros(3)
                    for j in range(4):
                        offset = np.zeros(3)
                        if j > 0:
                            offset[j - 1] = 1.0
                        motion = _planar_motion(rotations[body], local[body][i] + offset, d)
                        predicted += maps[i, 4 * body + j] @ motion
                    worst = max(worst, float(np.abs(predicted - fd[i]).max()))
        # Location derivatives are O(1) for translations and O(0.05 m) for turns; float32 differences resolve ~1e-3.
        test.assertLess(worst, 3.0e-3)


def test_overlap_custom_jacobian_adjoint_matches_native(test, device):
    """The Jacobian's hand-written adjoint carries a mapped anchor's adjoint like Warp's recorded backward does."""
    from newton._src.solvers.steel import differentiable as steel_diff  # noqa: PLC0415

    with wp.ScopedDevice(device):
        model = _build(device, "overhang")
        options = _options("overlap", geometry=False)
        solver = SolverSteel(model, iterations=200, differentiable=True, differentiable_options=options)
        test.assertFalse(solver._ordered_rows)
        helper = solver._differentiable_step
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        s0, s1 = model.state(requires_grad=True), model.state(requires_grad=True)
        s0.joint_qd.assign(_initial_velocity("overhang"))
        newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
        for _ in range(3):
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, model.control(), contacts, _DT)
            for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
                wp.copy(getattr(s0, name), getattr(s1, name))
        pipeline.collide(s0, contacts)
        with wp.Tape():
            solver.step(s0, s1, model.control(), contacts, _DT)
        b = s1._steel_differentiable_buffers
        c = b.contacts
        route = c.forward_route
        test.assertTrue(np.any(c.patch_weight_a.numpy()[: int(c.count.numpy()[0])] < 0.0))
        rng = np.random.default_rng(3)
        j_bars = {size: rng.normal(size=c.J[size].shape).astype(np.float32) for size in solver._size_groups}
        results = []
        for native in (True, False):
            b.body_q.grad.zero_()
            b.articulation_origin.grad.zero_()
            b.joint_S_s.grad.zero_()
            recording = wp.Tape()
            with recording:
                for size in solver._size_groups:
                    if native:
                        wp.launch(
                            steel_diff._dense_contact_jacobian,
                            dim=(c.capacity, size),
                            inputs=[
                                c.count,
                                c.point0,
                                c.point1,
                                c.normal,
                                c.shape0,
                                c.shape1,
                                c.margin0,
                                c.margin1,
                                route.slot,
                                route.art_a,
                                route.art_b,
                                route.path,
                                route.slots_needed,
                                size,
                                solver._articulation_response_dof_count,
                                solver._art_group_idx,
                                solver._articulation_dof_start,
                                b.articulation_origin,
                                helper.body_dof_chain,
                                b.joint_S_s,
                                model.shape_body,
                                b.body_q,
                                int(solver._contact_shared_anchor),
                                steel_diff.free_rigid_friction_modes(solver),
                                solver._free_rigid_mu_torsional,
                                solver._free_rigid_mu_rolling,
                                int(solver._contact_friction_shared_anchor),
                                1,
                                c.patch_view.point_a,
                                c.patch_view.point_b,
                                c.patch_local_a,
                                c.patch_local_b,
                                c.patch_weight_a,
                                c.patch_location_map,
                                c.patch_q0,
                                c.patch_pressure,
                            ],
                            outputs=[c.J[size]],
                        )
                    else:
                        helper._record_dense_contact_jacobian_adjoint(
                            b, c, route, c.point0, c.point1, c.normal, size, True
                        )
            for size, j_bar in j_bars.items():
                c.J[size].grad.assign(j_bar)
            recording.backward()
            results.append(b.body_q.grad.numpy().copy())
            recording.zero()
        native_grad, custom_grad = results
        test.assertGreater(float(np.abs(native_grad).max()), 1.0e-2)
        np.testing.assert_allclose(custom_grad, native_grad, atol=1.0e-4 * float(np.abs(native_grad).max()))


def test_overlap_forward_unchanged(test, device):
    """The overlap derivative changes no forward value: the final states are bitwise equal to the midpoint's."""
    finals = []
    for location in ("midpoint", "overlap"):
        with wp.ScopedDevice(device):
            model = _build(device, "overhang")
            solver = SolverSteel(
                model, iterations=200, differentiable=True, differentiable_options=_options(location, geometry=False)
            )
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
            contacts = pipeline.contacts()
            states = [model.state(requires_grad=True) for _ in range(5)]
            states[0].joint_qd.assign(_initial_velocity("overhang"))
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            with wp.Tape():
                for k in range(4):
                    pipeline.collide(states[k], contacts)
                    solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
            finals.append((states[-1].joint_q.numpy().copy(), states[-1].joint_qd.numpy().copy()))
    np.testing.assert_array_equal(finals[0][0], finals[1][0])
    np.testing.assert_array_equal(finals[0][1], finals[1][1])


def test_crossing_points_hold_no_geometry(test, device):
    """With contact geometry derivatives, the overhang's edge crossings follow both edges: no contact of the stack
    holds its geometry while the two faces are parallel (before, each crossing set ``CONTACT_GEOMETRY_HELD``).

    In the third step the small box tips by about 0.2 degrees. Its face is then the reference face (the one closest
    to the contact normal), and the larger box's edge points hold their coordinate along the edge, so that step is
    not checked."""
    with wp.ScopedDevice(device):
        model = _build(device, "overhang")
        solver = SolverSteel(
            model,
            iterations=200,
            differentiable=True,
            differentiable_options=_options("overlap", world_diagnostics=True),
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(4)]
        states[0].joint_qd.assign(_initial_velocity("overhang"))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        with wp.Tape():
            for k in range(3):
                pipeline.collide(states[k], contacts)
                solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
        held = steel.DifferentiableDiagnostics.CONTACT_GEOMETRY_HELD
        for k in range(1, 3):
            flags = int(np.bitwise_or.reduce(solver.differentiable_diagnostics(states[k]).flags.numpy()))
            test.assertEqual(flags & held, 0)


def test_unknown_location_derivative_raises(test, device):
    with test.assertRaisesRegex(ValueError, "patch_location_derivative"):
        steel.DifferentiableOptions(patch_location_derivative="corners")


class TestDifferentiableBoxStacks(unittest.TestCase):
    pass


for _test in (
    test_large_on_small_qd_gradient,
    test_offset_equal_qd_gradient,
    test_overhang_qd_gradient,
    test_overhang_mu_gradient,
    test_overlap_map_matches_build_differences,
    test_overlap_custom_jacobian_adjoint_matches_native,
    test_overlap_forward_unchanged,
    test_crossing_points_hold_no_geometry,
):
    add_function_test(TestDifferentiableBoxStacks, _test.__name__, _test, devices=get_test_devices())
add_function_test(
    TestDifferentiableBoxStacks,
    test_unknown_location_derivative_raises.__name__,
    test_unknown_location_derivative_raises,
    devices=["cpu"],
)

if __name__ == "__main__":
    unittest.main()
