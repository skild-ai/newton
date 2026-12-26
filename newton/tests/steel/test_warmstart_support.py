# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Static support seed of the SolverSteel contact warm start (``contact_warmstart_support_sweeps``)."""

import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.solvers.steel.kernels import PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION
from newton.tests.unittest_utils import add_function_test, get_test_devices

_G = 9.81
# The constructor warning of a support seed that cannot reach free-body contacts (propagation rows). Tests that build
# that configuration on purpose expect it around the constructor only.
_UNREACHED_SUPPORT_WARNING = "SolverSteel: contact_warmstart_support_sweeps does not reach free-body contacts"


def _tall_stack(device, n=6):
    """``n`` 6 cm boxes with 2 mm alternating offsets on the ground (mu 0.6)."""
    builder = newton.ModelBuilder()
    builder.rigid_gap = 0.01
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
    builder.add_ground_plane(cfg=cfg)
    h = 0.03
    for k in range(n):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.002 * (k % 2), 0.0, h + k * (2.0 * h + 1.0e-4)), wp.quat_identity())
        )
        builder.add_shape_box(body, hx=h * (1.2 if k == 0 else 1.0), hy=h, hz=h, cfg=cfg)
    return builder.finalize(device=device)


def _pipeline(model, deterministic=None):
    return newton.CollisionPipeline(
        model,
        broad_phase="nxn",
        contact_matching="latest",
        contact_matching_sort="keys",
        deterministic=deterministic,
    )


def _run(model, solver, dt, steps, record_from=None, deterministic=None):
    pipeline = _pipeline(model, deterministic)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    speeds = []
    for i in range(steps):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
        if record_from is not None and i >= record_from:
            speeds.append(float(np.abs(s0.body_qd.numpy()).max()))
    return s0, contacts, speeds


def test_support_sweeps_validation(test, device):
    model = _tall_stack(device, n=1)
    with test.assertRaises(ValueError):
        newton.solvers.SolverSteel(model, contact_warmstart=True, contact_warmstart_support_sweeps=-1)
    with test.assertRaises(ValueError):
        newton.solvers.SolverSteel(model, contact_warmstart_support_sweeps=2)
    solver = newton.solvers.SolverSteel(model, contact_warmstart=True, contact_warmstart_support_sweeps=2)
    test.assertEqual(solver.contact_warmstart_support_sweeps, 2)
    # With the seed, only free-body rows (route 1) decay; articulated rows keep their impulses.
    seeded = newton.solvers.SolverSteel(
        model, contact_warmstart=True, contact_warmstart_decay=0.5, contact_warmstart_support_sweeps=2
    )
    test.assertEqual([seeded._warmstart_route_decay(r) for r in (0, 1, 2)], [1.0, 0.5, 1.0])
    plain = newton.solvers.SolverSteel(model, contact_warmstart=True, contact_warmstart_decay=0.5)
    test.assertEqual([plain._warmstart_route_decay(r) for r in (0, 1, 2)], [0.5, 0.5, 0.5])


def test_support_seed_warns_when_it_cannot_reach_free_bodies(test, device):
    """Under the propagation response the seed cannot reach free-body contacts (propagation rows), so the
    constructor warns instead of accepting the option silently; the immediate response, and no sweeps, do not warn."""
    model = _tall_stack(device, n=1)

    def support_warnings(**options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            newton.solvers.SolverSteel(model, contact_warmstart=True, **options)
        return [
            w
            for w in caught
            if issubclass(w.category, NewtonWarning) and "contact_warmstart_support_sweeps" in str(w.message)
        ]

    test.assertEqual(
        len(support_warnings(articulated_contact_response="propagation", contact_warmstart_support_sweeps=4)), 1
    )
    test.assertEqual(support_warnings(contact_warmstart_support_sweeps=4), [])
    test.assertEqual(support_warnings(articulated_contact_response="propagation"), [])


def test_support_estimate_holds_the_weight(test, device):
    """On a resting stack the support estimate of each interface converges to the weight above it."""
    model = _tall_stack(device, n=4)
    solver = newton.solvers.SolverSteel(
        model, iterations=12, contact_warmstart=True, contact_warmstart_decay=0.5, contact_warmstart_support_sweeps=4
    )
    dt = 1.0 / 240.0
    _state, contacts, _ = _run(model, solver, dt, 240)
    count = int(contacts.rigid_contact_count.numpy()[0])
    slot = solver._contact_slot.numpy()[:count]
    upper = contacts.rigid_contact_shape1.numpy()[:count]
    # After a step the estimate is in its history (in this step's row order).
    support = solver._ws_prev_support_impulses.numpy()[0]
    row_type = solver._mf_row_type.numpy()[0]
    mass = model.body_mass.numpy()
    for level in range(1, 5):
        rows = slot[upper == level]
        rows = rows[row_type[rows] == PGS_CONSTRAINT_TYPE_CONTACT]
        weight = float(mass[level - 1 :].sum()) * _G * dt
        test.assertAlmostEqual(float(support[rows].sum()) / weight, 1.0, delta=0.02)


def test_support_estimate_survives_history_restore(test, device):
    """Restoring the contact frame must also restore the normal support carried across steps."""
    model = _tall_stack(device, n=2)
    solver = newton.solvers.SolverSteel(model, contact_warmstart=True, contact_warmstart_support_sweeps=2)
    pipeline = _pipeline(model)
    contacts = pipeline.contacts()
    state, end = model.state(), model.state()
    pipeline.collide(state, contacts)
    solver.step(state, end, model.control(), contacts, 1.0 / 240.0)
    history = solver.step_history(pipeline)
    solver.save_step_history(history, state=end)
    support = solver._ws_prev_support_impulses
    saved = support.numpy().copy()
    test.assertGreater(float(saved.max()), 0.0)
    support.zero_()
    solver.restore_step_history(history, state=end)
    np.testing.assert_array_equal(support.numpy(), saved)


def test_support_seed_settles_a_tall_stack(test, device):
    """Plain warm start rocks a 6-box stack at 240 Hz and 12 sweeps; decay toward the support estimate settles it."""
    dt = 1.0 / 240.0
    model = _tall_stack(device)
    plain = newton.solvers.SolverSteel(model, iterations=12, contact_warmstart=True)
    _, _, plain_speeds = _run(model, plain, dt, 480, record_from=360)
    model = _tall_stack(device)
    seeded = newton.solvers.SolverSteel(
        model, iterations=12, contact_warmstart=True, contact_warmstart_decay=0.5, contact_warmstart_support_sweeps=4
    )
    state, _, seeded_speeds = _run(model, seeded, dt, 480, record_from=360)
    test.assertGreater(np.mean(plain_speeds), 0.1)
    test.assertLess(np.mean(seeded_speeds), 0.03)
    # The top box stays over its start.
    test.assertLess(float(np.linalg.norm(state.body_q.numpy()[-1, :2] - [0.002, 0.0])), 0.003)


def test_support_seed_rests_a_box_without_sinking(test, device):
    """A box resting on its corners at 60 Hz: plain decay leaves it sunk, the support seed does not."""

    def depth(**kwargs):
        builder = newton.ModelBuilder()
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.3)
        builder.add_ground_plane(cfg=cfg)
        r = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.5 * np.pi)
        yaw = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(np.radians(44.0)))
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.08), yaw * r), mass=2.15)
        builder.add_shape_box(body, hx=0.04, hy=0.03, hz=0.02, cfg=cfg)
        model = builder.finalize(device=device)
        qd = model.joint_qd.numpy().reshape(-1, 6)
        qd[:, 3:] = [2.0, -3.0, 6.0]
        model.joint_qd.assign(qd.reshape(-1))
        solver = newton.solvers.SolverSteel(model, restitution_velocity_threshold=0.5, **kwargs)
        state, _, _ = _run(model, solver, 1.0 / 60.0, 400)
        q = state.body_q.numpy()[0]
        tf = wp.transform(wp.vec3(*q[:3]), wp.quat(*q[3:]))
        corners = [
            wp.transform_point(tf, wp.vec3(i * 0.04, j * 0.03, k * 0.02))[2]
            for i in (-1, 1)
            for j in (-1, 1)
            for k in (-1, 1)
        ]
        return -min(corners)

    decay = {"contact_warmstart": True, "contact_warmstart_decay": 0.5}
    # Plain decay sinks 1.9 mm on CPU and 0.055 mm on CUDA (momentum sweeps); the seed keeps both below 1e-8 m.
    test.assertGreater(depth(**decay), 2.0e-5)
    test.assertLess(depth(**decay, contact_warmstart_support_sweeps=4), 2.0e-6)


def test_support_seed_off_is_the_plain_warm_start(test, device):
    """Zero support sweeps allocate nothing and step exactly like the plain warm start."""
    dt = 1.0 / 240.0
    model = _tall_stack(device, n=3)
    # CUDA steps repeat bit for bit only in RUN_TO_RUN mode.
    det = wp.DeterministicMode.RUN_TO_RUN if model.device.is_cuda else None
    options = {"iterations": 8, "contact_warmstart": True, "contact_warmstart_decay": 0.7, "deterministic": det}
    a = newton.solvers.SolverSteel(model, **options)
    b = newton.solvers.SolverSteel(model, **options, contact_warmstart_support_sweeps=0)
    test.assertFalse(hasattr(b, "_mf_support_impulses"))
    sa, _, _ = _run(model, a, dt, 60, deterministic=det)
    sb, _, _ = _run(model, b, dt, 60, deterministic=det)
    np.testing.assert_array_equal(sa.body_q.numpy(), sb.body_q.numpy())


def _pushed_articulated_box(device, decay):
    """A 10 cm box on a three-axis prismatic joint, resting on the ground under a sideways gravity component."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.7))
    xform = wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
    body = builder.add_link(xform=xform)
    axes = [newton.ModelBuilder.JointDofConfig(axis=axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    joint = builder.add_joint_d6(-1, body, linear_axes=axes, parent_xform=xform)
    builder.add_articulation([joint])
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.7))
    model = builder.finalize(device=device)
    model.set_gravity((3.0, 0.0, -_G))
    solver = newton.solvers.SolverSteel(
        model,
        iterations=12,
        contact_warmstart=True,
        contact_warmstart_decay=decay,
        contact_warmstart_support_sweeps=4,
    )
    return model, solver


def test_support_seed_keeps_articulated_anchor_friction(test, device):
    """With the support seed, articulated rows carry their impulses fully, the friction anchors' seed included.

    The box sits on dense rows with friction anchors (the default). With no sweep (``iterations = 0``) the solved
    impulses are the seeds, so the normal and the friction seeds must both equal the previous step's impulses.
    """
    for decay in (0.5, 0.0):
        with test.subTest(decay=decay):
            model, solver = _pushed_articulated_box(device, decay)
            test.assertTrue(solver._friction_anchors_enabled)
            pipeline = _pipeline(model, wp.DeterministicMode.RUN_TO_RUN)
            contacts = pipeline.contacts()
            state_0, state_1 = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
            control = model.control()
            dt = 1.0 / 120.0
            for _ in range(60):
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                state_0, state_1 = state_1, state_0
            n = int(solver._constraint_count.numpy()[0])
            row_type = solver._row_type.numpy()[0, :n]
            normal = row_type == PGS_CONSTRAINT_TYPE_CONTACT
            friction = row_type == PGS_CONSTRAINT_TYPE_FRICTION
            test.assertTrue(normal.any() and friction.any())
            previous = solver._impulses.numpy()[0, :n].copy()
            # The sideways load is held by friction.
            test.assertGreater(
                float(np.linalg.norm(previous[friction])), 0.5 * 3.0 * float(model.body_mass.numpy()[0]) * dt
            )

            solver._iterations = 0
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            test.assertEqual(int(solver._constraint_count.numpy()[0]), n)
            seeded = solver._impulses.numpy()[0, :n]
            np.testing.assert_allclose(seeded[normal], previous[normal], rtol=1.0e-5, atol=1.0e-8)
            test.assertAlmostEqual(
                float(np.linalg.norm(seeded[friction])) / float(np.linalg.norm(previous[friction])), 1.0, delta=1.0e-4
            )


def test_support_body_radius_follows_shape_properties(test, device):
    """Resizing a shape and notifying ``SHAPE_PROPERTIES`` resizes the body radius of the 1 % touch tolerance."""
    model = _tall_stack(device, n=2)
    solver = newton.solvers.SolverSteel(model, contact_warmstart=True, contact_warmstart_support_sweeps=2)
    radius = solver._ws_support_body_radius.numpy().copy()
    np.testing.assert_allclose(radius[:2], model.shape_collision_radius.numpy()[1:3], rtol=1.0e-6)
    grown = model.shape_collision_radius.numpy()
    grown[2] *= 2.0
    model.shape_collision_radius.assign(grown)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    np.testing.assert_allclose(solver._ws_support_body_radius.numpy()[:2], [radius[0], 2.0 * radius[1]], rtol=1.0e-6)
    # The friction patches size their bodies the same way.
    np.testing.assert_array_equal(
        solver._ws_support_body_radius.numpy()[:2], solver._friction_patches.body_radius.numpy()[:2]
    )


def test_support_seed_skips_reused_substep_rows(test, device):
    """Substeps that reuse the first substep's rows run no support seed: they skip the gather that carries it."""
    builder = newton.ModelBuilder()
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.03, hy=0.03, hz=0.03, cfg=cfg)
    model = builder.finalize(device=device)
    # Free-body velocity limits keep free-body rows (and so the support seed) under the propagation response.
    for name in ("rigid_body_max_linear_velocity", "rigid_body_max_angular_velocity"):
        getattr(model.steel, name).fill_(50.0)
    with test.assertWarnsRegex(NewtonWarning, _UNREACHED_SUPPORT_WARNING):
        solver = newton.solvers.SolverSteel(
            model,
            substeps=4,
            contact_warmstart=True,
            contact_warmstart_support_sweeps=2,
            articulated_contact_response="propagation",
        )
    test.assertTrue(solver._support_warmstart_active)
    reused, seeded = [], []
    begin, seed = solver._begin_dense_rows, solver._seed_support_warmstart

    def record_begin(reuse_rows=False):
        reused.append(bool(reuse_rows))
        return begin(reuse_rows)

    def record_seed(*args):
        seeded.append(reused[-1])
        return seed(*args)

    solver._begin_dense_rows = record_begin
    solver._seed_support_warmstart = record_seed
    steps = 3
    _run(model, solver, 1.0 / 60.0, steps)
    test.assertEqual(reused.count(True), steps * 3)
    test.assertEqual(seeded, [False] * steps)


def test_support_seed_keeps_decay_on_propagation_rows(test, device):
    """Under the propagation response the free bodies' contacts are propagation rows, which the seed does not reach:
    they keep ``contact_warmstart_decay``, so the sweeps change nothing and the stack steps as without them."""
    dt = 1.0 / 60.0
    det = wp.DeterministicMode.RUN_TO_RUN if wp.get_device(device).is_cuda else None
    for velocity_limits in (False, True):
        with test.subTest(velocity_limits=velocity_limits):
            builder = newton.ModelBuilder()
            newton.solvers.SolverSteel.register_custom_attributes(builder)
            cfg = newton.ModelBuilder.ShapeConfig(mu=0.6)
            builder.add_ground_plane(cfg=cfg)
            for k in range(3):
                xform = wp.transform(wp.vec3(0.002 * (k % 2), 0.0, 0.03 + k * 0.0601), wp.quat_identity())
                builder.add_shape_box(builder.add_body(xform=xform), hx=0.03, hy=0.03, hz=0.03, cfg=cfg)
            model = builder.finalize(device=device)
            if velocity_limits:
                # Free-body velocity-limit rows make the seed active, but they hold no contacts.
                for name in ("rigid_body_max_linear_velocity", "rigid_body_max_angular_velocity"):
                    getattr(model.steel, name).fill_(50.0)
            options = {
                "substeps": 4,
                "contact_warmstart": True,
                "contact_warmstart_decay": 0.5,
                "articulated_contact_response": "propagation",
                "deterministic": det,
            }
            plain = newton.solvers.SolverSteel(model, **options)
            with test.assertWarnsRegex(NewtonWarning, _UNREACHED_SUPPORT_WARNING):
                seeded = newton.solvers.SolverSteel(model, **options, contact_warmstart_support_sweeps=4)
            test.assertEqual(seeded._support_warmstart_active, velocity_limits)
            sa, _, _ = _run(model, plain, dt, 60, deterministic=det)
            sb, _, _ = _run(model, seeded, dt, 60, deterministic=det)
            np.testing.assert_array_equal(sb.body_q.numpy(), sa.body_q.numpy())
            np.testing.assert_array_equal(sb.body_qd.numpy(), sa.body_qd.numpy())


def _propagation_normal_impulses(solver, contacts, art):
    """Per-contact normal impulse on the propagation rows (NaN for a contact off them) and whether a side of the
    contact is articulation ``art``, in the contact order of the last step."""
    count = int(contacts.rigid_contact_count.numpy()[0])
    path = solver._contact_path.numpy()[:count]
    world = solver._contact_world.numpy()[:count]
    slot = solver._contact_slot.numpy()[:count]
    on_rows = (path == 2) & (slot >= 0)
    values = np.full(count, np.nan)
    values[on_rows] = solver._propagation_impulses.numpy()[world[on_rows], slot[on_rows]]
    of_art = (solver._contact_art_a.numpy()[:count] == art) | (solver._contact_art_b.numpy()[:count] == art)
    return values, of_art


def test_support_seed_decays_per_contact_under_propagation(test, device):
    """Propagation rows hold articulated and free-body contacts together: with the seed on, each contact keeps its own
    decay, so an unrelated free body (same world or another) does not make the articulated contacts decay.

    The seeds are compared per contact with the previous impulse of the contact it matched: the stacked boxes' faces
    are aligned, so a manifold point can jump to another clip feature between steps (with platform rounding or a
    10 um offset), and the matcher then starts that contact cold.
    """
    dt = 1.0 / 120.0
    det = wp.DeterministicMode.RUN_TO_RUN if wp.get_device(device).is_cuda else None
    for same_world in (True, False):
        for offset in (0.0, 1.0e-5):
            with test.subTest(same_world=same_world, offset=offset):
                builder = newton.ModelBuilder()
                cfg = newton.ModelBuilder.ShapeConfig(mu=0.7)
                builder.add_ground_plane(cfg=cfg)
                # A 10 cm box on a three-axis prismatic joint and a free two-box stack 3 m away (or in world 1).
                builder.begin_world()
                xform = wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
                link = builder.add_link(xform=xform)
                axes = [newton.ModelBuilder.JointDofConfig(axis=axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
                builder.add_articulation([builder.add_joint_d6(-1, link, linear_axes=axes, parent_xform=xform)])
                builder.add_shape_box(
                    link, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.7)
                )
                if not same_world:
                    builder.end_world()
                    builder.begin_world()
                x = 3.0 if same_world else 0.0
                for k in range(2):
                    xform = wp.transform(wp.vec3(x + offset * (k + 1), 0.0, 0.03 + k * 0.0601), wp.quat_identity())
                    builder.add_shape_box(builder.add_body(xform=xform), hx=0.03, hy=0.03, hz=0.03, cfg=cfg)
                builder.end_world()
                model = builder.finalize(device=device)
                model.set_gravity((3.0, 0.0, -_G))
                with test.assertWarnsRegex(NewtonWarning, _UNREACHED_SUPPORT_WARNING):
                    solver = newton.solvers.SolverSteel(
                        model,
                        iterations=12,
                        contact_warmstart=True,
                        contact_warmstart_decay=0.5,
                        contact_warmstart_support_sweeps=4,
                        articulated_contact_response="propagation",
                        deterministic=det,
                    )
                pipeline = _pipeline(model, det)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                control = model.control()
                for _ in range(60):
                    pipeline.collide(state_0, contacts)
                    solver.step(state_0, state_1, control, contacts, dt)
                    state_0, state_1 = state_1, state_0
                link_art = int(solver._body_to_articulation.numpy()[link])

                previous, _ = _propagation_normal_impulses(solver, contacts, link_art)
                # With no sweep the solved impulses are the seeds.
                solver._iterations = 0
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, dt)
                seeded, of_art = _propagation_normal_impulses(solver, contacts, link_art)
                match = contacts.rigid_contact_match_index.numpy()[: seeded.size]
                on_rows = ~np.isnan(seeded)
                matched = on_rows & (match >= 0)
                carried = previous[match[matched]]
                test.assertFalse(np.isnan(carried).any())
                art = of_art[matched]
                test.assertGreater(float(carried[art].sum()), 0.0)
                test.assertGreater(float(carried[~art].sum()), 0.0)
                np.testing.assert_allclose(seeded[matched][art], carried[art], rtol=1.0e-5, atol=0.0)
                np.testing.assert_allclose(seeded[matched][~art], 0.5 * carried[~art], rtol=1.0e-5, atol=0.0)
                # Contacts the matcher did not match start cold.
                np.testing.assert_array_equal(seeded[on_rows & (match < 0)], 0.0)


class TestSteelWarmstartSupport(unittest.TestCase):
    pass


for _fn in (
    test_support_sweeps_validation,
    test_support_seed_warns_when_it_cannot_reach_free_bodies,
    test_support_estimate_holds_the_weight,
    test_support_estimate_survives_history_restore,
    test_support_seed_settles_a_tall_stack,
    test_support_seed_rests_a_box_without_sinking,
    test_support_seed_off_is_the_plain_warm_start,
    test_support_seed_keeps_articulated_anchor_friction,
    test_support_body_radius_follows_shape_properties,
    test_support_seed_skips_reused_substep_rows,
    test_support_seed_keeps_decay_on_propagation_rows,
    test_support_seed_decays_per_contact_under_propagation,
):
    add_function_test(TestSteelWarmstartSupport, _fn.__name__, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()
