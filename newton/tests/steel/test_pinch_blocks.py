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
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

_PAD = newton.ModelBuilder.ShapeConfig(mu=1.0, gap=0.001, density=0.0)


def _gripper(b, x, y, z, *, opening=0.012, squeeze=0.006, pad=0.006, fingers=(-1.0, 1.0), label="g", tip=False):
    """A hand welded to the world at (x, y, z) with prismatic fingers along +-y whose pad faces are driven to
    ``opening - squeeze`` from the centre (inside the held object's surface, so they squeeze it); with ``tip`` each
    finger ends in a sphere of radius ``pad`` touching at one point. Returns the finger bodies."""
    hand = b.add_link(
        xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
        label=f"{label}_hand",
    )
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
    one radius past its segment's ends, so a pad near a joint touches both links). With ``radius=0`` only the links
    whose segment lies under the pad: those the pads press."""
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
    # Under the immediate response only the links under the pads: the long cable sags between the grippers, so the
    # end caps of the next links, separated inside the contact gap, move away from the pads and are no candidates
    # (``immediate_block._mark``). Propagation keeps them.
    pa = _links_touching(rod, -0.3875, 0.006, radius=0.0, start=-0.4, length=0.8)
    pc = _links_touching(rod, 0.3875, 0.006, radius=0.0, start=-0.4, length=0.8)
    return ([{a[0], a[1], *ta}, {c[0], c[1], *tc}], [{a[0], a[1], *pa}, {c[0], c[1], *pc}])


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
    hand = b.add_link(
        xform=wp.transform(wp.vec3(x, y, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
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
    hand = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.16), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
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


def _box_on_ground(device, press=0.004, gap=None):
    """A light free box (4 g) resting on the ground, pinched by fingertips whose hand (0.65 kg) slides on a vertical
    prismatic joint driven ``press`` below the grasp: the fingers' friction pushes the box into the ground. ``gap``
    sets the contact gap of every shape (default: 1 mm on the box and fingers, 2 mm on the ground)."""
    b = newton.ModelBuilder()
    b.rigid_gap = 0.002 if gap is None else gap
    pad_cfg = _PAD if gap is None else newton.ModelBuilder.ShapeConfig(mu=1.0, gap=gap, density=0.0)
    z = 0.01
    hand = b.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, z + 0.06), wp.quat_identity()),
        mass=0.65,
        inertia=wp.mat33(np.eye(3) * 1.0e-3),
    )
    lift = newton.ModelBuilder.JointDofConfig(axis=(0.0, 0.0, -1.0), limit_lower=-0.05, limit_upper=0.05,
                                              target_q=press, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                              effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
    joints = [b.add_joint_prismatic(-1, hand, parent_xform=wp.transform(wp.vec3(0.0, 0.0, z + 0.06),
              wp.quat_identity()), child_xform=wp.transform_identity(), axis=lift)]  # fmt: skip
    opening, squeeze = 0.022, 0.010
    for side in (-1.0, 1.0):
        finger = b.add_link(xform=wp.transform(wp.vec3(0.0, side * (opening - squeeze), z), wp.quat_identity()),
                            mass=0.03, inertia=wp.mat33(np.eye(3) * 1e-5))  # fmt: skip
        b.add_shape_sphere(finger, xform=wp.transform(wp.vec3(0.0, side * 0.006, 0.0), wp.quat_identity()),
                           radius=0.006, cfg=pad_cfg)  # fmt: skip
        dof = newton.ModelBuilder.JointDofConfig(axis=(0.0, -side, 0.0), limit_lower=-0.05, limit_upper=0.05,
                                                 target_q=squeeze, target_ke=2500.0, target_kd=30.0, armature=0.01,
                                                 effort_limit=35.0, actuator_mode=newton.JointTargetMode.POSITION)  # fmt: skip
        joints.append(b.add_joint_prismatic(hand, finger, parent_xform=wp.transform(wp.vec3(0.0, side * opening,
                      -0.06), wp.quat_identity()), child_xform=wp.transform_identity(), axis=dof))  # fmt: skip
    b.add_articulation(joints)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()), mass=0.004,
                     inertia=wp.mat33(np.eye(3) * 4e-7))  # fmt: skip
    b.add_shape_box(box, hx=0.01, hy=0.014, hz=z, cfg=pad_cfg)
    b.add_ground_plane()
    return b.finalize(device=device), box, z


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


def _release_stops_box(test, device, mode):
    """A box released on the ground stops: after the fingers open, their separated contacts, still inside the contact
    gap, are no pinch candidates, so no block keeps the box's ground rows away from the plain sweep.

    Before, the open pads stayed candidates while inside the gap (here 2 cm), formed a block with the box's ground
    rows, and the box set down at 5 cm/s slid on at 4-5 cm/s for as long as the pads stayed in the gap (about 14 mm
    in 0.3 s at 240 Hz). Now it stops within 20 ms.
    """
    model, box, _ = _box_on_ground(device, gap=0.02)
    with kernel_overrides({"sparse_mass_matrix": False}):  # the immediate blocks need the dense factors
        solver = newton.solvers.SolverSteel(
            model,
            iterations=8,
            pinch_blocks=True,
            articulated_contact_response="immediate",
            solve_mode=mode,
            enable_joint_limits=True,
            articulation_constraint_max=256,
        )
    pipeline = newton.CollisionPipeline(model)
    a, b, control, contacts = model.state(), model.state(), model.control(), pipeline.contacts()
    control.joint_target_q.assign(model.joint_target_q)
    dt = 1.0 / 240.0

    def step(n):
        nonlocal a, b
        for _ in range(n):
            pipeline.collide(a, contacts)
            solver.step(a, b, control, contacts, dt)
            a, b = b, a

    step(30)
    test.assertGreater(int(solver._immediate_block.search.blk_ng.numpy()[0]), 0, "the grasp forms no block")
    # Release: both fingers open 12 mm (their pads stay inside the gap), and the box moves on at 5 cm/s along x, as a
    # box set down by a moving hand.
    target = model.joint_target_q.numpy()
    q_start = model.joint_q_start.numpy()
    target[q_start[1]] = target[q_start[2]] = -0.002
    control.joint_target_q.assign(target)
    qd = a.joint_qd.numpy()
    qd[model.joint_qd_start.numpy()[3]] = 0.05
    a.joint_qd.assign(qd)
    body_qd = a.body_qd.numpy()
    body_qd[box, 0] = 0.05
    a.body_qd.assign(body_qd)
    x0 = float(a.body_q.numpy()[box, 0])
    step(12)  # 0.05 s
    speeds = []
    for _ in range(12):
        step(1)
        speeds.append(float(np.linalg.norm(a.body_qd.numpy()[box, :3])))
    test.assertLess(max(speeds), 1.0e-3, f"the released box still moves 0.05-0.1 s after the release: {speeds}")
    test.assertLess(abs(float(a.body_q.numpy()[box, 0]) - x0), 2.0e-3)
    test.assertEqual(int(solver._immediate_block.search.blk_ng.numpy()[0]), 0, "the open fingers still form a block")


def _attach_layout(device, dense_per_block, ground_per_box=4):
    """``_attach`` on one world laid out as three grippers holding three boxes on the ground.

    Bodies: hand, finger, finger for each gripper (0-8), then the boxes (9-11), then six bystanders (12-17), each its
    own articulation, so a box's body id indexes a non-free articulation's flag. Block g holds ``dense_per_block``
    finger-box contacts; each box has ``ground_per_box`` free-body contacts with the ground (contact and sliding pair).
    Returns the block starts, the block row ids and the status.
    """
    from newton._src.solvers.steel.immediate_block import _attach  # noqa: PLC0415
    from newton._src.solvers.steel.kernels import (  # noqa: PLC0415
        PGS_CONSTRAINT_TYPE_CONTACT,
        PGS_CONSTRAINT_TYPE_FRICTION,
    )
    from newton._src.solvers.steel.pinch import KMAX  # noqa: PLC0415

    boxes = (9, 10, 11)
    body_art = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 4, 5, *range(6, 12)], dtype=np.int32)
    is_free = np.array([0, 0, 0, 1, 1, 1] + [0] * 6, dtype=np.int32)
    rows = 3 * 3 * dense_per_block
    body_a = np.full((1, rows), -1, dtype=np.int32)
    body_b = np.full((1, rows), -1, dtype=np.int32)
    blk_row = np.zeros((1, KMAX), dtype=np.int32)
    blk_gs = np.zeros((1, KMAX + 1), dtype=np.int32)
    for g in range(3):
        blk_gs[0, g + 1] = blk_gs[0, g] + dense_per_block
        for k in range(dense_per_block):
            r = 3 * (g * dense_per_block + k)
            body_a[0, r : r + 3] = 3 * g + 1 + k % 2
            body_b[0, r : r + 3] = boxes[g]
            blk_row[0, blk_gs[0, g] + k] = r
    blk_goff = np.zeros((1, KMAX + 1), dtype=np.int32)
    for g in range(3):
        n = 3 * dense_per_block
        blk_goff[0, g + 1] = blk_goff[0, g] + n * n
    nmf = 3 * 3 * ground_per_box
    mf_type = np.full((1, nmf), PGS_CONSTRAINT_TYPE_FRICTION, dtype=np.int32)
    mf_parent = np.full((1, nmf), -1, dtype=np.int32)
    mf_dof_a = np.full((1, nmf), -1, dtype=np.int32)
    mf_dof_b = np.full((1, nmf), -1, dtype=np.int32)
    mf_body_a = np.full((1, nmf), -1, dtype=np.int32)
    mf_body_b = np.full((1, nmf), -1, dtype=np.int32)
    for g, box in enumerate(boxes):
        for k in range(ground_per_box):
            m = 3 * (g * ground_per_box + k)
            mf_type[0, m] = PGS_CONSTRAINT_TYPE_CONTACT
            mf_parent[0, m : m + 3] = m
            mf_dof_a[0, m : m + 3] = 6 * g
            mf_body_a[0, m : m + 3] = box
    arrays = {
        name: wp.array(value, dtype=wp.int32, device=device)
        for name, value in {
            "body_a": body_a, "body_b": body_b, "mf_type": mf_type, "mf_parent": mf_parent, "mf_dof_a": mf_dof_a,
            "mf_dof_b": mf_dof_b, "mf_body_a": mf_body_a, "mf_body_b": mf_body_b, "body_art": body_art,
            "is_free": is_free, "blk_row": blk_row, "blk_gs": blk_gs, "blk_goff": blk_goff,
        }.items()
    }  # fmt: skip
    status = wp.zeros(1, dtype=wp.int32, device=device)
    blk_n = wp.array([3 * dense_per_block], dtype=wp.int32, device=device)
    wp.launch(
        _attach,
        dim=1,
        inputs=[1, arrays["body_a"], arrays["body_b"], wp.array([nmf], dtype=wp.int32, device=device),
                arrays["mf_type"], arrays["mf_parent"], arrays["mf_dof_a"], arrays["mf_dof_b"], arrays["mf_body_a"],
                arrays["mf_body_b"], wp.ones((1, nmf), dtype=float, device=device), arrays["body_art"],
                arrays["is_free"], wp.zeros((1, 2 * KMAX + 2), dtype=wp.int32, device=device)],
        outputs=[arrays["blk_row"], arrays["blk_gs"], arrays["blk_goff"], wp.array([3], dtype=wp.int32, device=device),
                 blk_n, status],
        device=device,
    )  # fmt: skip
    gs = arrays["blk_gs"].numpy()[0, :4]
    assert int(blk_n.numpy()[0]) == int(gs[3])
    return [int(x) for x in gs], arrays["blk_row"].numpy()[0], int(status.numpy()[0])


def _attach_reads_free_flag_by_articulation(test, device):
    """Each box's ground contacts join its block, though no box's body id indexes its own articulation's flag."""
    gs, rows, status = _attach_layout(device, dense_per_block=2)
    test.assertEqual(gs, [0, 6, 12, 18])
    for g in range(3):
        test.assertEqual(list(rows[gs[g] : gs[g] + 2]), [6 * g, 6 * g + 3])
        test.assertEqual(list(rows[gs[g] + 2 : gs[g + 1]] - (1 << 24)), [12 * g + 3 * k for k in range(4)])
    test.assertEqual(status, 0)


def _attach_keeps_room_for_later_blocks(test, device):
    """Three 20-contact blocks fill 60 of the world's 64 slots: the first block's members take the four left, and
    every block keeps its original contacts (the rest of the ground contacts stay on the sweep, counted)."""
    gs, rows, status = _attach_layout(device, dense_per_block=20)
    test.assertEqual(gs, [0, 24, 44, 64])
    for g, start in enumerate((0, 24, 44)):
        test.assertEqual(list(rows[start : start + 20]), [3 * (20 * g + k) for k in range(20)])
    test.assertTrue(np.all(rows[20:24] >= (1 << 24)))
    test.assertNotEqual(status, 0)


def _patch_walk_exceeds_64_normals(test, device):
    """A friction patch cycling through more than 64 normal rows pools every partner's normal load in the block solve."""
    from newton._src.solvers.steel.pinch import GCAP, KMAX, NBODY, WARP_WORLDS  # noqa: PLC0415
    from newton._src.solvers.steel.propagation_block import ROWW, pblock_warp_solve_kernel  # noqa: PLC0415

    n_normals = 80  # > 64 to exercise the patch walk past the former 64-step cap
    n_rows = 3 * n_normals
    row_parent = np.full((1, n_rows), -1, dtype=np.int32)
    impulses = np.zeros((1, n_rows), dtype=np.float32)
    for k in range(n_normals):
        row_parent[0, 3 * k] = 3 * ((k + 1) % n_normals)
        if k > 0:
            impulses[0, 3 * k] = 1.0  # 79 external patch partners, each carrying 1.0 normal load

    blk_gs = np.zeros((1, KMAX + 1), dtype=np.int32)
    blk_gs[0, 1] = 1
    blk_goff = np.zeros((1, KMAX + 1), dtype=np.int32)
    blk_goff[0, 1] = 9
    blk_ng = np.array([1], dtype=np.int32)
    G = np.zeros((1, GCAP), dtype=np.float32)
    G[0, :9] = np.eye(3, dtype=np.float32).ravel()
    blk_rowid = np.zeros((1, 3 * KMAX), dtype=np.int32)
    blk_rowid[0, :3] = [0, 1, 2]
    blk_next = np.full((1, 3 * KMAX), -1, dtype=np.int32)
    blk_next[0, 0] = -2 - 3  # first external partner at row 3
    blk_creg = np.zeros((1, 3 * KMAX), dtype=np.float32)
    blk_mu = np.zeros((1, 3 * KMAX), dtype=np.float32)
    blk_mu[0, 0] = 1.0
    blk_L = np.zeros((1, KMAX), dtype=np.float32)
    blk_L[0, 0] = 1.0

    # Strong tangential velocity error (-100) with zero normal load on row 0 saturates friction at mu * 79.
    rowf = np.zeros((1, 3 * KMAX, ROWW), dtype=np.float32)
    rowf[0, 1, 12] = -100.0
    rowi = np.full((1, 3 * KMAX, 4), -1, dtype=np.int32)

    impulses_wp = wp.array(impulses, dtype=wp.float32, device=device)
    wp.launch_tiled(
        pblock_warp_solve_kernel(),
        dim=[1],
        inputs=[
            1,
            wp.array(blk_gs, dtype=wp.int32, device=device),
            wp.array(blk_goff, dtype=wp.int32, device=device),
            wp.array(blk_ng, dtype=wp.int32, device=device),
            wp.array(G, dtype=wp.float32, device=device),
            wp.array(blk_rowid, dtype=wp.int32, device=device),
            wp.array(blk_next, dtype=wp.int32, device=device),
            wp.array(blk_creg, dtype=wp.float32, device=device),
            wp.array(blk_mu, dtype=wp.float32, device=device),
            wp.array(blk_L, dtype=wp.float32, device=device),
            wp.array(row_parent, dtype=wp.int32, device=device),
            wp.zeros((1, NBODY), dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.array(rowf, dtype=wp.float32, device=device),
            wp.array(rowi, dtype=wp.int32, device=device),
            wp.zeros((1, NBODY * 6, NBODY, 6), dtype=wp.float32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.zeros(1, dtype=wp.int32, device=device),
            0,
            1,
        ],
        outputs=[
            wp.zeros((1, 6), dtype=wp.float32, device=device),
            impulses_wp,
            wp.zeros((1, 6), dtype=wp.float32, device=device),
        ],
        block_dim=32 * WARP_WORLDS,
        device=device,
    )
    solved = impulses_wp.numpy()[0]
    test.assertAlmostEqual(float(solved[0]), 0.0, places=5)
    test.assertAlmostEqual(float(solved[1]), float(n_normals - 1), places=4)
    test.assertAlmostEqual(float(solved[2]), 0.0, places=5)


def _fused_immediate_block_parity_and_capture(test, device):
    """Fused serial MF-GS + ImmediateBlock kernel matches the unfused per-iteration loop and captures cleanly."""
    wb = newton.ModelBuilder()
    wb.rigid_gap = 0.002
    _rod(wb, (-0.2, 0.0, 0.1), (1.0, 0.0, 0.0), 0.4, 20)
    _gripper(wb, 0.0, 0.0, 0.1, pad=0.025, label="g")
    _rod(wb, (-0.2, 0.25, 0.008), (1.0, 0.0, 0.0), 0.4, 20)
    _rod(wb, (-0.2, -0.25, 0.008), (1.0, 0.0, 0.0), 0.4, 20)
    root = newton.ModelBuilder()
    root.rigid_gap = 0.002
    root.replicate(wb, copy_count=2)
    root.add_ground_plane()
    model = root.finalize(device=device)

    pipe = newton.CollisionPipeline(model, rigid_contact_max=4096)
    solver = newton.solvers.SolverSteel(
        model,
        iterations=16,
        articulated_contact_response="immediate",
        solve_mode="serial",
        pinch_blocks=True,
        contact_warmstart=False,
        enable_joint_limits=True,
        articulation_constraint_max=768,
    )
    test.assertIsNotNone(solver._pgs_solve_mf_gs_pinch_kernel)
    a, b, ctrl, contacts = model.state(), model.state(), model.control(), pipe.contacts()
    ctrl.joint_target_q.assign(model.joint_target_q)
    dt = 1.0 / 240.0
    for _ in range(15):
        pipe.collide(a, contacts)
        solver.step(a, b, ctrl, contacts, dt)
        a, b = b, a
    pipe.collide(a, contacts)
    wp.synchronize()
    test.assertGreater(int(solver._immediate_block.search.blk_ng.numpy()[0]), 0)

    # 1. Independent reference check of the built block Gram matrix G = J Y^T directly from J_world and Y_world.
    sr = solver._immediate_block.search
    J_np = solver._J_world.numpy()
    Y_np = solver._Y_world.numpy()
    G_np = sr.G.numpy()
    blk_ng = sr.blk_ng.numpy()
    blk_gs = sr.blk_gs.numpy()
    blk_goff = sr.blk_goff.numpy()
    blk_rowid = sr.blk_rowid.numpy()
    blk_creg = sr.blk_creg.numpy()
    for w in range(model.world_count):
        for g in range(int(blk_ng[w])):
            c0 = int(blk_gs[w, g])
            n_rows = 3 * (int(blk_gs[w, g + 1]) - c0)
            g_off = int(blk_goff[w, g])
            row_ids = blk_rowid[w, 3 * c0 : 3 * c0 + n_rows]
            # Dense rows have non-negative row IDs; compare their G subblock directly against J @ Y.T.
            if np.all(row_ids >= 0):
                ref_G = J_np[w, row_ids].astype(np.float64) @ Y_np[w, row_ids].astype(np.float64).T
                np.fill_diagonal(ref_G, np.diag(ref_G) + blk_creg[w, 3 * c0 : 3 * c0 + n_rows])
                actual_G = G_np[w, g_off : g_off + n_rows * n_rows].reshape(n_rows, n_rows)
                # Cancellation in a float32 dot product can leave a small entry with a large relative error.
                np.testing.assert_allclose(actual_G, ref_G, atol=1.0e-5 * np.abs(ref_G).max(), rtol=0.0)

    # 2. Compare fused vs unfused vs CUDA-graph-captured _launch_pgs_solve from identical pre-solve state,
    # checked after both 1 sweep and 16 sweeps.
    pinch_kernel = solver._pgs_solve_mf_gs_pinch_kernel
    v_init = wp.clone(solver._v_hat)
    imp_init = wp.zeros_like(solver._impulses)

    for n_sweeps in (1, 16):
        wp.copy(solver._v_out, v_init)
        wp.copy(solver._impulses, imp_init)
        solver._pgs_solve_mf_gs_pinch_kernel = pinch_kernel
        solver._launch_pgs_solve(solver._rhs, n_sweeps, regularize=True, friction_start_iteration=0, iteration_offset=0)
        wp.synchronize()
        v_fused = solver._v_out.numpy().copy()
        imp_fused = solver._impulses.numpy().copy()

        wp.copy(solver._v_out, v_init)
        wp.copy(solver._impulses, imp_init)
        solver._pgs_solve_mf_gs_pinch_kernel = None
        solver._launch_pgs_solve(solver._rhs, n_sweeps, regularize=True, friction_start_iteration=0, iteration_offset=0)
        wp.synchronize()
        v_unfused = solver._v_out.numpy().copy()
        imp_unfused = solver._impulses.numpy().copy()

        wp.copy(solver._v_out, v_init)
        wp.copy(solver._impulses, imp_init)
        solver._pgs_solve_mf_gs_pinch_kernel = pinch_kernel
        with wp.ScopedCapture(device=device) as cap:
            solver._launch_pgs_solve(
                solver._rhs, n_sweeps, regularize=True, friction_start_iteration=0, iteration_offset=0
            )
        wp.capture_launch(cap.graph)
        wp.synchronize()
        v_cap = solver._v_out.numpy().copy()
        imp_cap = solver._impulses.numpy().copy()

        np.testing.assert_allclose(v_fused, v_unfused, atol=1.0e-6, rtol=1.0e-6)
        np.testing.assert_allclose(imp_fused, imp_unfused, atol=1.0e-6, rtol=1.0e-6)
        np.testing.assert_allclose(v_cap, v_fused, atol=1.0e-6, rtol=1.0e-6)
        np.testing.assert_allclose(imp_cap, imp_fused, atol=1.0e-6, rtol=1.0e-6)

    # 3. Full solver.step CUDA Graph capture compatibility.
    out_cap = model.state()
    with wp.ScopedCapture(device=device) as step_cap:
        solver.step(a, out_cap, ctrl, contacts, dt)
    wp.capture_launch(step_cap.graph)
    wp.synchronize()
    test.assertTrue(np.all(np.isfinite(out_cap.body_q.numpy())))


def _sleeping_dof_chunk_skip_parity(test, device):
    """Skipping sleeping articulation DOF chunks in serial MF-GS matches scanning all columns."""
    wb = newton.ModelBuilder()
    wb.rigid_gap = 0.002
    _rod(wb, (-0.16, 0.0, 0.1), (1.0, 0.0, 0.0), 0.32, 12)
    _gripper(wb, 0.0, 0.0, 0.1, pad=0.02, label="g")
    _rod(wb, (-0.16, 0.25, 0.008), (1.0, 0.0, 0.0), 0.32, 12)
    _rod(wb, (-0.16, -0.25, 0.008), (1.0, 0.0, 0.0), 0.32, 12)
    wb.add_ground_plane()
    model = wb.finalize(device=device)

    pipe = newton.CollisionPipeline(model, rigid_contact_max=2048)
    solver = newton.solvers.SolverSteel(
        model,
        iterations=16,
        articulated_contact_response="immediate",
        solve_mode="serial",
        pinch_blocks=False,
        enable_sleeping=True,
        sleep_quiet_time=0.05,
        enable_joint_limits=True,
        articulation_constraint_max=512,
    )
    a, b, ctrl, contacts = model.state(), model.state(), model.control(), pipe.contacts()
    ctrl.joint_target_q.assign(model.joint_target_q)
    dt = 1.0 / 240.0
    for _ in range(90):
        pipe.collide(a, contacts)
        solver.step(a, b, ctrl, contacts, dt)
        a, b = b, a
    wp.synchronize()
    awake = solver._sleeping.art_awake.numpy()
    test.assertLess(int(awake.sum()), len(awake), "expected resting chains to sleep")

    test.assertTrue(solver._pgs_solve_mf_gs_kernels[0].uses_sleep_chunks)
    # Verify at least one full 32-DOF chunk is completely inactive while another still has active work.
    dof_active_np = solver._dynamics_dof_active.numpy()
    world_dofs = solver._world_dof_indices.numpy()[0]
    n_chunks = (len(world_dofs) + 31) // 32
    chunk_has_active = [
        any(dof_active_np[d] != 0 for d in world_dofs[c * 32 : (c + 1) * 32] if d >= 0) for c in range(n_chunks)
    ]
    test.assertTrue(
        not all(chunk_has_active[: len(world_dofs) // 32]), "expected at least one full 32-DOF chunk inactive"
    )
    test.assertTrue(any(chunk_has_active), "expected at least one 32-DOF chunk active")

    # Compare one PGS solve from identical pre-solve state with sleeping DOF chunks skipped vs all chunks active.
    v_init = wp.clone(solver._v_hat)
    imp_init = wp.zeros_like(solver._impulses)
    dof_active_saved = wp.clone(solver._dynamics_dof_active)

    wp.copy(solver._v_out, v_init)
    wp.copy(solver._impulses, imp_init)
    solver._launch_pgs_solve(solver._rhs, 16, regularize=True, friction_start_iteration=0, iteration_offset=0)
    wp.synchronize()
    v_skipped = solver._v_out.numpy().copy()
    imp_skipped = solver._impulses.numpy().copy()

    wp.copy(solver._v_out, v_init)
    wp.copy(solver._impulses, imp_init)
    solver._dynamics_dof_active.fill_(1)
    solver._launch_pgs_solve(solver._rhs, 16, regularize=True, friction_start_iteration=0, iteration_offset=0)
    wp.synchronize()
    v_full = solver._v_out.numpy().copy()
    imp_full = solver._impulses.numpy().copy()
    wp.copy(solver._dynamics_dof_active, dof_active_saved)

    np.testing.assert_allclose(v_skipped, v_full, atol=1.0e-6, rtol=1.0e-6)
    np.testing.assert_allclose(imp_skipped, imp_full, atol=1.0e-6, rtol=1.0e-6)


class TestSteelPinchBlocks(unittest.TestCase):
    pass


for _name, _fn in (
    ("test_attach_reads_free_flag_by_articulation", _attach_reads_free_flag_by_articulation),
    ("test_attach_keeps_room_for_later_blocks", _attach_keeps_room_for_later_blocks),
):
    add_function_test(TestSteelPinchBlocks, _name, _fn, devices=get_test_devices())

add_function_test(
    TestSteelPinchBlocks,
    "test_patch_walk_exceeds_64_normals",
    _patch_walk_exceeds_64_normals,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelPinchBlocks,
    "test_fused_immediate_block_parity_and_capture",
    _fused_immediate_block_parity_and_capture,
    devices=get_cuda_test_devices(),
)
add_function_test(
    TestSteelPinchBlocks,
    "test_sleeping_dof_chunk_skip_parity",
    _sleeping_dof_chunk_skip_parity,
    devices=get_cuda_test_devices(),
)


for _mode in ("serial", "colored"):
    add_function_test(
        TestSteelPinchBlocks,
        f"test_pinched_box_on_ground_immediate_{_mode}",
        lambda test, device, mode=_mode: _pinched_box_on_ground(test, device, mode),
        devices=get_cuda_test_devices(),
    )
    add_function_test(
        TestSteelPinchBlocks,
        f"test_release_stops_box_immediate_{_mode}",
        lambda test, device, mode=_mode: _release_stops_box(test, device, mode),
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
