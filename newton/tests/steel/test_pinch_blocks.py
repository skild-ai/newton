# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Pinch blocks of SolverSteel, under both contact responses and both sweeps: which contacts form a block, and what the
blocks converge to.

A contact between two moving bodies is a candidate on the one that holds most of its normal row's diagonal
(alpha > TAU: the body is light against what presses it), a body whose candidates push it from
opposite sides is pinched, and the contacts on pinched bodies join into blocks by their coupling (see
``pinch``). Each scene below states the blocks it must form by their moving bodies, and checks that with blocks the
solve settles where the plain sweep does at 2,000 iterations: under propagation (colored), and under immediate
(serial and colored).
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

_PAD = newton.ModelBuilder.ShapeConfig(mu=1.0, gap=0.001, density=0.0)


def _gripper(b, x, y, z, *, opening=0.012, squeeze=0.006, pad=0.006, fingers=(-1.0, 1.0), label="g", tip=False):
    """A hand welded to the world at (x, y, z) with prismatic fingers along +-y whose pad faces are driven to
    ``opening - squeeze`` from the centre (inside the held object's surface, so they squeeze it); with ``tip`` each
    finger ends in a sphere of radius ``pad`` touching at one point. Returns the finger bodies."""
    hand = b.add_link(xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()), mass=0.65, label=f"{label}_hand")
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()))]
    bodies = []
    for side in fingers:
        finger = b.add_link(
            xform=wp.transform(wp.vec3(x, y + side * (opening - squeeze), z), wp.quat_identity()),
            mass=0.03,
            inertia=wp.mat33(np.eye(3) * 1e-5),
            label=f"{label}_finger{int(side)}",
        )
        if tip:
            b.add_shape_sphere(finger, xform=wp.transform(wp.vec3(0.0, side * pad, 0.0), wp.quat_identity()),
                               radius=pad, cfg=_PAD)  # fmt: skip
        else:
            b.add_shape_box(finger, xform=wp.transform(wp.vec3(0.0, side * 0.005, 0.0), wp.quat_identity()),
                            hx=pad, hy=0.005, hz=pad, cfg=_PAD)  # fmt: skip
        dof = newton.ModelBuilder.JointDofConfig(
            axis=(0.0, -side, 0.0),
            limit_lower=-0.05,
            limit_upper=0.05,
            target_q=squeeze,
            target_ke=2500.0,
            target_kd=30.0,
            armature=0.01,
            effort_limit=35.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
        joints.append(
            b.add_joint_prismatic(
                hand,
                finger,
                parent_xform=wp.transform(wp.vec3(0.0, side * opening, -0.06), wp.quat_identity()),
                child_xform=wp.transform_identity(),
                axis=dof,
            )
        )
        bodies.append(finger)
    b.add_articulation(joints)
    return bodies


def _rod(b, start, direction, length, segments, radius=0.008):
    first = b.body_count
    b.add_rod(rod=newton.Rod.create_straight(start=start, direction=direction, length=length,
              segment_count=segments, radius=radius), bend_stiffness=2, twist_stiffness=1)  # fmt: skip
    return list(range(first, b.body_count))


def _links_touching(bodies, x, pad, radius=0.008, start=-0.1, length=0.2):
    """The links of a rod built along +x from ``start`` whose capsules reach a pad spanning x +- pad (a capsule extends
    one radius past its segment's ends, so a pad near a joint touches both links)."""
    seg = length / len(bodies)
    return {
        b
        for k, b in enumerate(bodies)
        if start + k * seg - radius < x + pad and start + (k + 1) * seg + radius > x - pad
    }


def scene_single(b):
    """One gripper pinching one link of a cable: one block, both fingers and the link."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    f = _gripper(b, 0.0125, 0.0, 0.1)
    return [{f[0], f[1], *_links_touching(rod, 0.0125, 0.006)}]


def scene_multi_link(b):
    """Wide pads across two links: one block holding both links."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    f = _gripper(b, 0.0, 0.0, 0.1, pad=0.02)
    return [{f[0], f[1], *_links_touching(rod, 0.0, 0.02)}]


def scene_handover(b):
    """One link held by two grippers at once: a single block, since both grasps press the same light link."""
    rod = _rod(b, (-0.1, 0.0, 0.1), (1.0, 0.0, 0.0), 0.2, 8)
    a = _gripper(b, 0.0045, 0.0, 0.1, pad=0.004, label="a")
    c = _gripper(b, 0.0205, 0.0, 0.1, pad=0.004, label="b")
    return [{a[0], a[1], c[0], c[1], *_links_touching(rod, 0.0045, 0.004), *_links_touching(rod, 0.0205, 0.004)}]


def scene_two_grasps(b):
    """Two grippers near the two ends of a long cable (as in the bimanual tasks): two blocks, since the cable couples
    the grasps far below the join threshold."""
    rod = _rod(b, (-0.4, 0.0, 0.1), (1.0, 0.0, 0.0), 0.8, 32)
    a = _gripper(b, -0.3875, 0.0, 0.1, label="a")
    c = _gripper(b, 0.3875, 0.0, 0.1, label="b")
    ta = _links_touching(rod, -0.3875, 0.006, start=-0.4, length=0.8)
    tc = _links_touching(rod, 0.3875, 0.006, start=-0.4, length=0.8)
    return [{a[0], a[1], *ta}, {c[0], c[1], *tc}]


def scene_free_box(b):
    """A light free box (4 g) between two fingertips: one block, the box's own response exact. (Flat pads touch it at
    two points a side, and each pair's coupling then counts the box's rotation: see the known limit in
    propagation_block.)"""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010, tip=True)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    return [{f[0], f[1], box}]


def scene_flat_pads(b):
    """The same box held by flat pads, two contact points a side: one block (alpha counts the box's rotation in both
    its own response and the contact's, so it stays near 1)."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    return [{f[0], f[1], box}]


def _pusher(b, x, y, z, *, press=0.004, mass=0.3, pad=0.006):
    """A pad on a vertical prismatic joint from a hand welded at (x, y, z + 0.06), driven ``press`` below z."""
    hand = b.add_link(xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()), mass=0.65)
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()))]
    pusher = b.add_link(xform=wp.transform(wp.vec3(x, y, z - press), wp.quat_identity()), mass=mass,
                        inertia=wp.mat33(np.eye(3) * 1e-4))  # fmt: skip
    b.add_shape_box(pusher, xform=wp.transform(wp.vec3(0.0, 0.0, 0.005), wp.quat_identity()), hx=pad, hy=pad,
                    hz=0.005, cfg=_PAD)  # fmt: skip
    dof = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, -1.0), limit_lower=-0.05, limit_upper=0.05,
                                             target_q=press, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                             effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
    joints.append(b.add_joint_prismatic(hand, pusher, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.06),
                  wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
    b.add_articulation(joints)
    return pusher


def scene_press_on_table(b):
    """A pad pressing a cable lying on the ground: the links under it are squeezed between the pad and the static
    ground, which takes no candidates (both sides of a candidate must move, see pinch), and the pad alone presses
    from one side: no block."""
    _rod(b, (-0.1, 0.0, 0.008), (1.0, 0.0, 0.0), 0.2, 8)
    _pusher(b, 0.0125, 0.0, 0.016)
    return []


def scene_tripod(b):
    """Three fingers 120 degrees apart around a light free cylinder: one block. No two normals are more than 120
    degrees apart, but together they press from all sides (the convex hull of the normals holds the origin)."""
    hand = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()), mass=0.65)
    joints = [b.add_joint_fixed(-1, hand, parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()))]
    radius, squeeze = 0.01, 0.002
    fingers = []
    for k in range(3):
        a = 2.0 * np.pi * k / 3.0
        d = np.array([np.cos(a), np.sin(a), 0.0])
        rest = (radius + 0.004 - squeeze) * d
        finger = b.add_link(xform=wp.transform(wp.vec3(rest[0], rest[1], 0.1), wp.quat_identity()), mass=0.03,
                            inertia=wp.mat33(np.eye(3) * 1e-5))  # fmt: skip
        b.add_shape_sphere(finger, radius=0.004, cfg=_PAD)
        dof = newton.ModelBuilder.JointDofConfig(axis=tuple(-d), limit_lower=-0.05, limit_upper=0.05,
                                                 target_q=squeeze, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                 effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
        start = (radius + 0.004) * d
        joints.append(b.add_joint_prismatic(hand, finger, parent_xform=wp.transform(wp.vec3(start[0], start[1],
                      -0.06), wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
        fingers.append(finger)
    b.add_articulation(joints)
    obj = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 2e-7))  # fmt: skip
    b.add_shape_cylinder(obj, radius=radius, half_height=0.01, cfg=_PAD)
    return [{*fingers, obj}]


def scene_articulated_object(b):
    """A two-link hinged object between the fingers (its own articulation): one block."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.02,
                      inertia=wp.mat33(np.eye(3) * 2e-6))  # fmt: skip
    b.add_shape_box(root, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    tip = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.07), wp.quat_identity()), mass=0.01,
                     inertia=wp.mat33(np.eye(3) * 1e-6))  # fmt: skip
    b.add_shape_box(tip, hx=0.004, hy=0.004, hz=0.015, cfg=_PAD)
    j0 = b.add_joint_free(root)
    j1 = b.add_joint_revolute(root, tip, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.012), wp.quat_identity()),
                              child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.016), wp.quat_identity()),
                              axis=(1.0, 0.0, 0.0))  # fmt: skip
    b.add_articulation([j0, j1])
    return [{f[0], f[1], root}]


def scene_no_closed_form(b):
    """A two-link object joined by a ball joint between the fingers: its 3-DoF joint is neither a small articulation's
    cached response nor a rod chain, so its grasp has no closed form and keeps the plain sweep (reported)."""
    f = _gripper(b, 0.0, 0.0, 0.1, opening=0.022, squeeze=0.010)
    root = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()), mass=0.02,
                      inertia=wp.mat33(np.eye(3) * 2e-6))  # fmt: skip
    b.add_shape_box(root, hx=0.01, hy=0.014, hz=0.01, cfg=_PAD)
    tip = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.07), wp.quat_identity()), mass=0.01,
                     inertia=wp.mat33(np.eye(3) * 1e-6))  # fmt: skip
    b.add_shape_box(tip, hx=0.004, hy=0.004, hz=0.015, cfg=_PAD)
    j0 = b.add_joint_free(root)
    j1 = b.add_joint_ball(root, tip, parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.012), wp.quat_identity()),
                          child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.016), wp.quat_identity()))  # fmt: skip
    b.add_articulation([j0, j1])
    # Under the immediate response every joint's response is exact (J Y): the grasp is a block there.
    return ("no_closed_form", [{f[0], f[1], root}])


def scene_resting(b):
    """A cable resting across one finger, pressed from one side only: no block."""
    rod = _rod(b, (-0.1, 0.0, 0.122), (1.0, 0.0, 0.0), 0.2, 8)
    del rod
    _gripper(b, 0.0, 0.0, 0.1, opening=0.0, squeeze=0.0, fingers=(1.0,), pad=0.012)
    return []


def scene_table(b):
    """A cable lying on the ground, with a gripper elsewhere in the world: no contact between two moving bodies, so
    no candidate."""
    _rod(b, (-0.1, 0.0, 0.008), (1.0, 0.0, 0.0), 0.2, 8)
    _gripper(b, 0.3, 0.3, 0.1)
    return []


SCENES = {
    "single": scene_single,
    "multi_link": scene_multi_link,
    "handover": scene_handover,
    "two_grasps": scene_two_grasps,
    "free_box": scene_free_box,
    "flat_pads": scene_flat_pads,
    "press_on_table": scene_press_on_table,
    "tripod": scene_tripod,
    "articulated_object": scene_articulated_object,
    "no_closed_form": scene_no_closed_form,
    "resting": scene_resting,
    "table": scene_table,
}


def _build(device, scene):
    b = newton.ModelBuilder()
    # Contacts within 2 mm (the builder's default margin, 10 cm, would give every link rows on every finger).
    b.rigid_gap = 0.002
    expected = SCENES[scene](b)
    b.add_ground_plane()
    return b.finalize(device=device), expected


def _settle(model, steps, iterations, response="propagation", block=True, check=False, mode="colored", **extra):
    pipeline = newton.CollisionPipeline(model)
    options = {
        "articulated_contact_response": response,
        "solve_mode": mode,
        "enable_joint_limits": True,
        "articulation_constraint_max": 256,
    }
    if response == "propagation":
        options.update(propagation_same_articulation_rows=True, propagation_constraint_max=1024)
    options.update(extra)
    solver = newton.solvers.SolverSteel(model, iterations=iterations, pinch_blocks=block, **options)
    if check and solver._propagation_block is not None:
        from newton.tests.steel._pinch_probe import attach  # noqa: PLC0415

        attach(solver._propagation_block)
    a, b, control, contacts = model.state(), model.state(), model.control(), pipeline.contacts()
    control.joint_target_q.assign(model.joint_target_q)
    for _ in range(steps):
        pipeline.collide(a, contacts)
        solver.step(a, b, control, contacts, 1.0 / 240.0)
        a, b = b, a
    return solver, a


def _search(solver, response):
    """The pinch search and the rows' bodies of the response that ran."""
    if response == "propagation":
        pb = solver._propagation_block
        return (pb, solver._propagation_body_a, solver._propagation_body_b) if pb is not None else (None, None, None)
    block = solver._immediate_block
    return (block.search, block.body_a, block.body_b) if block is not None else (None, None, None)


def _blocks(solver, response):
    """The blocks of world 0 at the last solve, as sets of their moving bodies."""
    pb, body_a, body_b = _search(solver, response)
    ng = int(pb.blk_ng.numpy()[0])
    gs = pb.blk_gs.numpy()[0]
    rows = pb.blk_row.numpy()[0]
    ba = body_a.numpy()[0]
    bb = body_b.numpy()[0]
    # Free-body rows a block takes for its free bodies' static contacts (ids past 1 << 24) add no body.
    dense = [[p for p in range(gs[g], gs[g + 1]) if rows[p] < (1 << 24)] for g in range(ng)]
    return [{int(x) for p in dense[g] for x in (ba[rows[p]], bb[rows[p]]) if x >= 0} for g in range(ng)]


def _check_scene(test, device, scene, response="propagation", mode="colored"):
    model, expected = _build(device, scene)
    solver, state = _settle(model, 30, 200, response, check=True, mode=mode)
    q = state.body_q.numpy()[:, :3]
    test.assertTrue(np.all(np.isfinite(q)), scene)
    pb, _, _ = _search(solver, response)
    test.assertIsNotNone(pb, scene)
    if isinstance(expected, tuple):
        expected = expected[0] if response == "propagation" else expected[1]
    if expected == "no_closed_form":
        test.assertEqual(_blocks(solver, response), [], scene)
        test.assertGreater(pb.stats.numpy()[4], 0.0, scene)  # reported, not silent
        _, ref = _settle(model, 30, 2000, response, block=False, mode=mode)
        np.testing.assert_allclose(q, ref.body_q.numpy()[:, :3], atol=5.0e-4, err_msg=scene)
        return
    got = _blocks(solver, response)
    test.assertEqual(sorted(map(sorted, got)), sorted(map(sorted, expected)), scene)
    stats = pb.stats.numpy()
    test.assertEqual(stats[2], 0.0, scene)  # no capacity fallback
    test.assertEqual(stats[4], 0.0, scene)  # every pair has a response
    if expected and response == "propagation":
        test.assertLess(float(pb.probe_error.numpy()[0]), 1.0e-3, scene)  # closed forms against the probe
    if not expected:
        # Resting contact never becomes a candidate, so it never wakes the block branch.
        test.assertEqual(int(pb.any_candidate.numpy()[0]), 0, scene)
    _, ref = _settle(model, 30, 2000, response, block=False, mode=mode)
    np.testing.assert_allclose(q, ref.body_q.numpy()[:, :3], atol=5.0e-4, err_msg=scene)


def _velocity_iterations_solve_rigid(test, device, mode):
    """Velocity iterations leave the position solve's regularization out of the blocks: a held box does not sink.

    The immediate response prepares its block table once per step, with the rows' regularization, and solves the same
    blocks during the velocity iterations, which follow the rigid law.
    """
    model, _expected = _build(device, "free_box")
    box = int(np.flatnonzero(np.isclose(model.body_mass.numpy(), 0.004))[0])
    solver, state = _settle(
        model,
        30,
        8,
        "immediate",
        mode=mode,
        contact_regularization=1.0,
        velocity_iterations=4,
        friction_anchor_beta=0.0,
    )
    test.assertGreater(len(_blocks(solver, "immediate")), 0)
    test.assertLess(abs(float(state.body_qd.numpy()[box, 2])), 1.0e-3)


def _resting_sphere_velocity_iterations(test, device):
    """A resting sphere under the propagation response's serial sweep keeps the rigid law in its velocity iterations."""
    b = newton.ModelBuilder()
    sphere = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()), mass=0.0175)
    b.add_shape_sphere(sphere, radius=0.05)
    b.add_ground_plane()
    model = b.finalize(device=device)
    solver = newton.solvers.SolverSteel(
        model,
        articulated_contact_response="propagation",
        contact_regularization=1.0,
        velocity_iterations=4,
        friction_anchor_beta=0.0,
    )
    pipeline = newton.CollisionPipeline(model)
    a, b2, control, contacts = model.state(), model.state(), model.control(), pipeline.contacts()
    for _ in range(60):
        pipeline.collide(a, contacts)
        solver.step(a, b2, control, contacts, 1.0 / 240.0)
        a, b2 = b2, a
    test.assertLess(abs(float(a.body_qd.numpy()[sphere, 2])), 1.0e-3)


def _box_on_ground(device, press=0.004, copies=1, pads=1, bystanders=0):
    """A light free box (4 g) resting on the ground, pinched by fingertips whose hand (0.65 kg) slides on a vertical
    prismatic joint driven ``press`` below the grasp: the fingers' friction pushes the box into the ground.

    ``copies`` grippers side by side, each with ``pads`` sphere pads per finger along the box, are built before their
    boxes, and ``bystanders`` single-link pendulums far away after them, each its own articulation.
    """
    b = newton.ModelBuilder()
    b.rigid_gap = 0.002
    z = 0.01
    for c in range(copies):
        x = 0.2 * c
        hand = b.add_link(xform=wp.transform(wp.vec3(x, 0.0, z + 0.06), wp.quat_identity()), mass=0.65)
        lift = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, -1.0), limit_lower=-0.05, limit_upper=0.05,
                                                  target_q=press, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                  effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
        joints = [b.add_joint_prismatic(-1, hand, parent_xform=wp.transform(wp.vec3(x, 0.0, z + 0.06),
                  wp.quat_identity()), child_xform=wp.transform_identity(), axis=lift)]  # fmt: skip
        opening, squeeze = 0.022, 0.010
        for side in (-1.0, 1.0):
            finger = b.add_link(xform=wp.transform(wp.vec3(x, side * (opening - squeeze), z), wp.quat_identity()),
                                mass=0.03, inertia=wp.mat33(np.eye(3) * 1e-5))  # fmt: skip
            for px in np.linspace(-0.008, 0.008, pads) if pads > 1 else (0.0,):
                b.add_shape_sphere(finger, xform=wp.transform(wp.vec3(float(px), side * 0.006, 0.0),
                                   wp.quat_identity()), radius=0.006, cfg=_PAD)  # fmt: skip
            dof = newton.ModelBuilder.JointDofConfig(axis=(0.0, -side, 0.0), limit_lower=-0.05, limit_upper=0.05,
                                                     target_q=squeeze, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                     effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
            joints.append(b.add_joint_prismatic(hand, finger, parent_xform=wp.transform(wp.vec3(0.0, side * opening,
                          -0.06), wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
        b.add_articulation(joints)
    boxes = []
    for c in range(copies):
        box = b.add_body(xform=wp.transform(wp.vec3(0.2 * c, 0.0, z), wp.quat_identity()), mass=0.004,
                         inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
        b.add_shape_box(box, hx=0.01, hy=0.014, hz=z, cfg=_PAD)
        boxes.append(box)
    for k in range(bystanders):
        anchor = wp.vec3(0.3 * k, 1.0, 1.0)
        link = b.add_link(xform=wp.transform(anchor, wp.quat_identity()), mass=0.1, inertia=wp.mat33(np.eye(3) * 1e-4))
        b.add_articulation([b.add_joint_revolute(-1, link, parent_xform=wp.transform(anchor, wp.quat_identity()),
                                                 child_xform=wp.transform_identity(), axis=(1.0, 0.0, 0.0))])  # fmt: skip
    b.add_ground_plane()
    model = b.finalize(device=device)
    if copies == 1:
        return model, boxes[0], z
    return model, boxes, z


def _pinched_box_on_ground(test, device, mode):
    """A pinched free body's contacts with static geometry join its block: a box held by fingertips whose hand presses
    down sinks into the ground with blocks no deeper than the converged plain sweep, and matches it.

    Without those rows the block holds the box to the fingers exactly while the ground row converges against it one
    contact at a time, at the hand's mass ratio to the box's.
    """
    model, box, hz = _box_on_ground(device)
    # The hand's two fingers branch its tree, which selects the sparse mass factors; the immediate block works on the
    # dense rows' J and Y, so keep the dense factors.
    with kernel_overrides({"sparse_mass_matrix": False}):
        solver, state = _settle(model, 30, 8, "immediate", block=True, mode=mode, friction_anchor_beta=0.0)
        _, ref = _settle(model, 30, 2000, "immediate", block=False, mode=mode, friction_anchor_beta=0.0)
    pb, _, _ = _search(solver, "immediate")
    rows = pb.blk_row.numpy()[0][: int(pb.blk_n.numpy()[0])]
    test.assertGreater(len(_blocks(solver, "immediate")), 0)
    test.assertTrue(np.any(rows >= (1 << 24)), "the box's ground rows are not in its block")
    q = state.body_q.numpy()[:, :3]
    q_ref = ref.body_q.numpy()[:, :3]
    depth = hz - float(q[box, 2])
    depth_ref = hz - float(q_ref[box, 2])
    test.assertLess(depth, depth_ref + 2.0e-4, (depth, depth_ref))
    np.testing.assert_allclose(q, q_ref, atol=5.0e-4)


def _free_members_layout(test, device, mode):
    """The free-body members of several grasps in one world: each box's block takes its ground rows, and the members
    leave room for the original contacts of every block.

    With grippers built before their boxes and bystander articulations after them, a box's body id is no articulation
    index of a free body, so the free-body flag must be read through the body's articulation. Ten pads per finger make
    three 20-contact blocks: their 60 contacts fit the world's 64 only if the members of the first blocks leave room.
    """
    with kernel_overrides({"sparse_mass_matrix": False}):
        model, boxes, _ = _box_on_ground(device, copies=3, bystanders=6)
        solver, _ = _settle(model, 5, 8, "immediate", block=True, mode=mode, friction_anchor_beta=0.0)
    pb, _, _ = _search(solver, "immediate")
    ng = int(pb.blk_ng.numpy()[0])
    gs = pb.blk_gs.numpy()[0]
    rows = pb.blk_row.numpy()[0]
    mf_body_a = solver._mf_body_a.numpy()[0]
    mf_body_b = solver._mf_body_b.numpy()[0]
    test.assertEqual(ng, 3)
    held = set()
    for g in range(ng):
        for p in range(gs[g], gs[g + 1]):
            if rows[p] >= (1 << 24):
                m = rows[p] - (1 << 24)
                held.update(int(x) for x in (mf_body_a[m], mf_body_b[m]) if x >= 0)
    test.assertEqual(held, set(boxes), "every box's ground rows are in its block")

    with kernel_overrides({"sparse_mass_matrix": False}):
        model, boxes, _ = _box_on_ground(device, copies=3, pads=10)
        solver, _ = _settle(model, 5, 8, "immediate", block=True, mode=mode, friction_anchor_beta=0.0)
    pb, _, _ = _search(solver, "immediate")
    ng = int(pb.blk_ng.numpy()[0])
    gs = pb.blk_gs.numpy()[0]
    rows = pb.blk_row.numpy()[0]
    test.assertEqual(ng, 3)
    test.assertLessEqual(int(gs[ng]), 64)
    test.assertEqual(int(pb.blk_n.numpy()[0]), int(gs[ng]))
    dense = [sum(1 for p in range(gs[g], gs[g + 1]) if rows[p] < (1 << 24)) for g in range(ng)]
    test.assertEqual(dense, [20, 20, 20], "every block keeps its original contacts")
    test.assertTrue(np.any(rows[: gs[ng]] >= (1 << 24)), "some ground rows still join")


class TestSteelPinchBlocks(unittest.TestCase):
    pass


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_free_members_layout_immediate_{_mode}",
        lambda test, device, mode=_mode: _free_members_layout(test, device, mode),
        devices=get_cuda_test_devices(),
    )


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_pinched_box_on_ground_immediate_{_mode}",
        lambda test, device, mode=_mode: _pinched_box_on_ground(test, device, mode),
        devices=get_cuda_test_devices(),
    )


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_velocity_iterations_solve_rigid_immediate_{_mode}",
        lambda test, device, mode=_mode: _velocity_iterations_solve_rigid(test, device, mode),
        devices=get_cuda_test_devices(),
    )
add_function_test(
    TestSteelPinchBlocks,
    "test_resting_sphere_velocity_iterations",
    _resting_sphere_velocity_iterations,
    devices=get_cuda_test_devices(),
)


for _name in SCENES:
    add_function_test(
        TestSteelPinchBlocks,
        f"test_{_name}",
        lambda test, device, scene=_name: _check_scene(test, device, scene),
        devices=get_cuda_test_devices(),
    )
    for _mode in ("serial", "colored"):
        add_function_test(
            TestSteelPinchBlocks,
            f"test_{_name}_immediate_{_mode}",
            lambda test, device, scene=_name, mode=_mode: _check_scene(test, device, scene, "immediate", mode),
            devices=get_cuda_test_devices(),
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
