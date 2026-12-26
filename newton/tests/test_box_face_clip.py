# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests for box versus box manifolds clipped against a reference face (``box_face_clip``)."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.unittest_utils import add_function_test, get_test_devices

HALF = 0.02
TILT_AXIS = (0.957826, 0.287348, 0.0)


def _tilted_box_over_slab(device, tilt_deg, height, slab_first=True):
    """A 4 cm box tilted about a skew axis, its lowest corner ``height`` above a 1 cm slab whose top is z = 0."""
    builder = newton.ModelBuilder()
    rotation = wp.quat_from_axis_angle(wp.vec3(*TILT_AXIS), float(np.radians(tilt_deg)))
    corners = np.array([[x, y, z] for x in (-HALF, HALF) for y in (-HALF, HALF) for z in (-HALF, HALF)])
    rotated = np.array([wp.quat_rotate(rotation, wp.vec3(*c)) for c in corners])
    z = -rotated[:, 2].min() + height
    # The near face: the face whose outward normal points most nearly down.
    axes = np.array([wp.quat_rotate(rotation, wp.vec3(*e)) for e in np.eye(3)])
    k = int(np.argmax(np.abs(axes[:, 2])))
    side = -np.sign(axes[k, 2])
    near = rotated[np.sign(corners[:, k]) == side]

    def slab():
        builder.add_shape_box(-1, xform=wp.transform((0.0, 0.0, -0.005), wp.quat_identity()), hx=1.0, hy=1.0, hz=0.005)

    if slab_first:
        slab()
    body = builder.add_body(xform=wp.transform((0.1, 0.05, z), rotation))
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF)
    if not slab_first:
        slab()
    return builder.finalize(device=device), np.sort(near[:, 2] + z)


def _contacts(model, box_face_clip):
    """World points on both shapes, normals and signed distances of every contact."""
    state = model.state()
    pipeline = newton.CollisionPipeline(
        model, broad_phase="nxn", deterministic=wp.DeterministicMode.RUN_TO_RUN, box_face_clip=box_face_clip
    )
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    shape_body = model.shape_body.numpy()
    body_q = state.body_q.numpy()

    def to_world(shape, p):
        body = shape_body[shape]
        if body < 0:
            return np.asarray(p, dtype=np.float64)
        return body_q[body][:3] + np.array(wp.quat_rotate(wp.quat(*body_q[body][3:]), wp.vec3(*p)))

    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    s1 = contacts.rigid_contact_shape1.numpy()[:count]
    p0 = contacts.rigid_contact_point0.numpy()[:count]
    p1 = contacts.rigid_contact_point1.numpy()[:count]
    normal = contacts.rigid_contact_normal.numpy()[:count]
    w0 = np.array([to_world(s0[i], p0[i]) for i in range(count)]).reshape(-1, 3)
    w1 = np.array([to_world(s1[i], p1[i]) for i in range(count)]).reshape(-1, 3)
    distance = np.einsum("ij,ij->i", w1 - w0, normal) if count else np.zeros(0)
    return w0, w1, normal, distance


def test_tilted_box_keeps_its_near_face(test, device):
    """A tilted box over a slab gets the four corners of its near face, in either shape order.

    The default GJK/MPR manifold keeps only the corner closest to the slab once the tilt passes a few degrees; at a
    large time step a spinning box turns about that corner and drives its next corner deep into the slab.
    """
    for tilt in (5.0, 20.0, 40.0):
        for slab_first in (True, False):
            model, corner_heights = _tilted_box_over_slab(device, tilt, 0.01, slab_first)
            _, _, _, legacy = _contacts(model, False)
            w0, w1, normal, distance = _contacts(model, True)
            label = f"tilt {tilt}, slab first {slab_first}"
            if tilt >= 20.0:
                test.assertLess(len(legacy), 4, label)
            test.assertEqual(len(distance), 4, label)
            np.testing.assert_allclose(np.abs(normal[:, 2]), 1.0, atol=1.0e-6, err_msg=label)
            np.testing.assert_allclose(np.sort(distance), corner_heights, atol=2.0e-6, err_msg=label)
            # The slab-side points lie on the slab's top face and the box-side points on the box's corners.
            np.testing.assert_allclose(np.minimum(np.abs(w0[:, 2]), np.abs(w1[:, 2])), 0.0, atol=2.0e-6, err_msg=label)


def test_box_face_clip_leaves_other_pairs_unchanged(test, device):
    """Box-plane, sphere-box and box-box pairs the faces do not explain keep their contacts under the flag."""
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.gap = 0.002
    builder.add_ground_plane()
    tilt = wp.quat_from_axis_angle(wp.vec3(*TILT_AXIS), float(np.radians(3.0)))
    box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.0199), tilt))
    builder.add_shape_box(box, hx=HALF, hy=HALF, hz=HALF)
    ball = builder.add_body(xform=wp.transform((0.5, 0.0, 0.0201), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.02)
    # Edge on edge: both boxes turned 45 degrees about crossing axes, so no face normal lies near the contact normal.
    low = builder.add_body(
        xform=wp.transform((1.0, 0.0, 0.1), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.785398))
    )
    builder.add_shape_box(low, hx=HALF, hy=HALF, hz=HALF)
    high = builder.add_body(
        xform=wp.transform(
            (1.0, 0.0, 0.1 + 2.0 * HALF * 1.41421 + 0.001), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.785398)
        )
    )
    builder.add_shape_box(high, hx=HALF, hy=HALF, hz=HALF)
    model = builder.finalize(device=device)
    before = _contacts(model, False)
    after = _contacts(model, True)
    test.assertGreater(len(before[3]), 0)
    for a, b in zip(before, after, strict=True):
        np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-6)


def _throw(device, box_face_clip, rate=60):
    """Eight 4 cm boxes thrown at 3-13 m/s, spinning at 20 rad/s, onto a 1 cm slab; returns their lowest centre z."""
    builder = newton.ModelBuilder()
    builder.add_shape_box(-1, xform=wp.transform((0.0, 0.0, -0.005), wp.quat_identity()), hx=8.0, hy=8.0, hz=0.005)
    rng = np.random.default_rng(3)
    bodies = []
    for i in range(8):
        body = builder.add_body(xform=wp.transform((0.5 * i, 0.0, 0.3), wp.quat_identity()))
        builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=newton.ModelBuilder.ShapeConfig(mu=0.6))
        bodies.append(body)
    model = builder.finalize(device=device)
    qd = model.joint_qd.numpy().reshape(8, 6)
    for i in range(8):
        speed = 3.0 + 10.0 * i / 7.0
        qd[i, :3] = (0.2 * speed, 0.0, -speed)
        qd[i, 3:] = rng.uniform(-20.0, 20.0, 3)
    model.joint_qd.assign(qd.reshape(-1))
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model, box_face_clip=box_face_clip)
    contacts = pipeline.contacts()
    solver = newton.solvers.SolverSteel(model)
    lowest = np.full(8, np.inf)
    for _ in range(int(0.5 * rate)):
        pipeline.collide(state_0, contacts)
        state_0.clear_forces()
        solver.step(state_0, state_1, control, contacts, 1.0 / rate)
        state_0, state_1 = state_1, state_0
        lowest = np.minimum(lowest, state_0.body_q.numpy()[:, 2])
    return lowest


def test_spinning_boxes_do_not_tunnel_at_60_hz(test, device):
    """With the whole near face in the manifold, no thrown spinning box sinks below half its size into the slab."""
    lowest = _throw(device, True)
    test.assertTrue(np.all(np.isfinite(lowest)))
    np.testing.assert_array_less(HALF - 0.004, lowest)


class TestBoxFaceClip(unittest.TestCase):
    pass


devices = get_test_devices()
for _func in (
    test_tilted_box_keeps_its_near_face,
    test_box_face_clip_leaves_other_pairs_unchanged,
    test_spinning_boxes_do_not_tunnel_at_60_hz,
):
    add_function_test(TestBoxFaceClip, _func.__name__, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
