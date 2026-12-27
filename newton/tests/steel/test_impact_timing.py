# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Tests of ``SolverSteel(restitution_time_of_impact=True)``: isolated impacts timed within the step."""

import unittest

import numpy as np
import warp as wp

import newton
from newton.tests.steel._fixtures import RADIUS, _diagonal_inertia, _shape_cfg, _sphere_inertia
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

GRAVITY = 9.81


def _solver(model, timed, **kwargs):
    """A deterministic restitution solver without angular damping, with or without impact timing."""
    options = {
        "iterations": 32,
        "cfm": 0.0,
        "relaxation": 1.0,
        "restitution_velocity_threshold": 0.0,
        "restitution_time_of_impact": timed,
    }
    options.update(kwargs)
    solver = newton.solvers.SolverSteel(model, **options)
    solver._rigid_body_angular_damping.zero_()
    return solver


def _run(model, joint_qd, timed, dt, steps=1, run_to_run=False, **kwargs):
    """Step from the authored pose and ``joint_qd``; return the start state, the end state and the contact count.

    ``run_to_run`` makes the collision pipeline and the solve bitwise reproducible, so runs compare bit for bit.
    """
    mode = wp.DeterministicMode.RUN_TO_RUN if run_to_run else None
    solver = _solver(model, timed, deterministic=mode, **kwargs)
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.assign(np.asarray(joint_qd, dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    start = model.state()
    start.assign(state_0)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=mode)
    contacts = pipeline.contacts()
    count = 0
    for _ in range(steps):
        contacts.clear()
        pipeline.collide(state_0, contacts)
        count = int(contacts.rigid_contact_count.numpy()[0])
        solver.step(state_0, state_1, model.control(), contacts, dt)
        state_0, state_1 = state_1, state_0
    return start, state_0, count


def _material(restitution, mu=0.0):
    cfg = _shape_cfg(restitution)
    cfg.mu = mu
    return cfg


def _drop_worlds(device, separations, restitution, gravity, mu=0.0):
    """One sphere above a plane per world, at the given gaps."""
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
    for separation in separations:
        world = newton.ModelBuilder(gravity=(0.0, 0.0, -gravity))
        body = world.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, RADIUS + float(separation)), wp.quat_identity()),
            mass=1.0,
            inertia=_sphere_inertia(1.0),
            lock_inertia=True,
        )
        world.add_shape_sphere(body, radius=RADIUS, cfg=_material(restitution, mu))
        world.add_ground_plane(cfg=_material(restitution, mu))
        scene.add_world(world)
    return scene.finalize(device=device)


def _timed_impact(phi, u0, u_free, restitution, dt):
    """Reference of the time-of-impact law: ``(t_c, end-of-step rebound, end gap)`` in float64.

    Velocities are read at half steps: ``u(t) = u0 + (t / dt + 1/2) D``, ``D = u_free - u0``.
    """
    d = u_free - u0
    b, a = u0 + 0.5 * d, 0.5 * d / dt
    t_c = phi / -b if a == 0.0 else 2.0 * phi / (-b + np.sqrt(b * b - 4.0 * a * phi))
    s = t_c / dt
    u_impact = u0 + (s + 0.5) * d
    rebound = -restitution * u_impact + (0.5 - s) * d
    gap = -restitution * u_impact * (dt - t_c) + 0.5 * d * (dt - t_c) ** 2 / dt
    return t_c, rebound, gap


def test_time_of_impact_is_off_by_default_and_read_only(test, device):
    """Keep the default whole-step law unless the option is constructed on."""
    model = _drop_worlds(device, [1.0e-3], 0.5, 0.0)
    solver = newton.solvers.SolverSteel(model)
    test.assertFalse(solver.restitution_time_of_impact)
    test.assertIsNone(solver._impact_timing_buffers)
    with test.assertRaises(AttributeError):
        solver.restitution_time_of_impact = True
    test.assertTrue(newton.solvers.SolverSteel(model, restitution_time_of_impact=True).restitution_time_of_impact)
    # Without restitution nothing rebounds, so nothing is timed and no buffers are allocated.
    test.assertIsNone(
        newton.solvers.SolverSteel(
            model, restitution_time_of_impact=True, enable_restitution=False
        )._impact_timing_buffers
    )


def test_time_of_impact_lands_the_rebound_at_every_phase(test, device):
    """End a force-free impact where free flight to the surface and the rebound put it, at every step phase.

    The default law ends ``(1 + e) * phi`` farther out; the option leaves the rebound velocity unchanged.
    """
    dt, speed = 1.0e-3, 3.0
    for restitution in (0.25, 0.65, 1.0):
        fractions = np.array([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
        model = _drop_worlds(device, fractions * speed * dt, restitution, 0.0)
        joint_qd = np.zeros(6 * len(fractions))
        joint_qd[2::6] = -speed
        results = {}
        for timed in (False, True):
            _start, end, count = _run(model, joint_qd, timed, dt, run_to_run=True)
            test.assertEqual(count, len(fractions))
            results[timed] = (end.body_q.numpy()[:, 2] - RADIUS, end.body_qd.numpy()[:, 2])
        phi = fractions * speed * dt
        physical = restitution * (speed * dt - phi)
        gap_default, v_default = results[False]
        gap_timed, v_timed = results[True]
        label = f"e={restitution}"
        np.testing.assert_allclose(gap_default - physical, (1.0 + restitution) * phi, rtol=5.0e-3, err_msg=label)
        np.testing.assert_allclose(gap_timed, physical, atol=2.0e-8, err_msg=label)
        np.testing.assert_allclose(v_timed, restitution * speed, rtol=1.0e-5, err_msg=label)
        np.testing.assert_array_equal(v_timed, v_default, err_msg=label)


def test_time_of_impact_follows_the_half_step_law_under_gravity(test, device):
    """Rebound and land a falling impact by the half-step law in every world, with and without velocity passes."""
    dt, speed, restitution = 1.0e-3, 3.0, 0.65
    fractions = (np.arange(8) + 0.5) / 8.0
    model = _drop_worlds(device, fractions * speed * dt, restitution, GRAVITY)
    joint_qd = np.zeros(6 * len(fractions))
    joint_qd[2::6] = -speed
    expected = [_timed_impact(f * speed * dt, -speed, -speed - GRAVITY * dt, restitution, dt) for f in fractions]
    for velocity_iterations in (0, 2):
        with test.subTest(velocity_iterations=velocity_iterations):
            _start, end, count = _run(model, joint_qd, True, dt, velocity_iterations=velocity_iterations)
            test.assertEqual(count, len(fractions))
            np.testing.assert_allclose(end.body_q.numpy()[:, 2] - RADIUS, [e[2] for e in expected], atol=2.0e-8)
            np.testing.assert_allclose(end.body_qd.numpy()[:, 2], [e[1] for e in expected], atol=2.0e-6)


def _parabola_gap(t, height, restitution):
    """Gap of a ball dropped from rest at ``height`` and bouncing with ``restitution`` (exact, float64)."""
    u = np.sqrt(2.0 * GRAVITY * height)
    t_hit = u / GRAVITY
    if t < t_hit:
        return height - 0.5 * GRAVITY * t * t
    t -= t_hit
    for k in range(1, 200):
        u_out = restitution**k * u
        flight = 2.0 * u_out / GRAVITY
        if t < flight:
            return u_out * t - 0.5 * GRAVITY * t * t
        t -= flight
    return 0.0


def test_time_of_impact_bouncing_ball_matches_the_exact_bounces(test, device):
    """Bounce a dropped ball three times on the exact bouncing parabola of the integrator's free flight.

    Semi-implicit Euler moves a ball dropped from rest along the exact parabola shifted by half a step and raised
    by ``g dt^2 / 8``; the timed impacts keep every bounce on it, at every impact phase. The default law
    deviates by a phase-dependent fraction of ``v dt`` per bounce.
    """
    dt, restitution, steps = 1.0 / 60.0, 0.8, 96
    heights = 0.5 + 0.05 * np.arange(8) / 8.0
    model = _drop_worlds(device, heights, restitution, GRAVITY)
    raised = heights + GRAVITY * dt * dt / 8.0
    worst = {}
    for timed in (False, True):
        solver = _solver(model, timed, restitution_velocity_threshold=0.05)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        error = 0.0
        for i in range(steps):
            contacts.clear()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, model.control(), contacts, dt)
            state_0, state_1 = state_1, state_0
            gap = state_0.body_q.numpy()[:, 2] - RADIUS
            reference = [_parabola_gap((i + 1.5) * dt, h, restitution) for h in raised]
            error = max(error, float(np.max(np.abs(gap - reference))))
        worst[timed] = error
    # Three bounces of 1.0-1.4 m/s fit in 96 steps: the reference reaches the third rebound.
    test.assertLess(worst[True], 5.0e-6, f"timed impacts left the exact bounce by {worst[True]:.3e} m")
    test.assertGreater(worst[False], 5.0e-2, f"default law unexpectedly tracked the bounce ({worst[False]:.3e} m)")


def _two_spheres(device, separation, masses, restitution):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    bodies = []
    for k, mass in enumerate(masses):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(k * (2.0 * RADIUS + separation), 0.0, 1.0), wp.quat_identity()),
            mass=mass,
            inertia=_sphere_inertia(mass),
            lock_inertia=True,
        )
        builder.add_shape_sphere(body, radius=RADIUS, cfg=_material(restitution))
        bodies.append(body)
    return builder.finalize(device=device), bodies


def test_time_of_impact_pair_conserves_momentum_in_every_frame(test, device):
    """Time a two-body impact of moving bodies: exact end gap, momentum and centre of mass, frame invariant."""
    dt, restitution, closing, fraction = 2.0e-3, 0.6, 3.0, 0.42
    separation = fraction * closing * dt
    for masses in ((1.0, 1.0), (1.0, 3.0), (5.0, 0.5)):
        model, (body_a, body_b) = _two_spheres(device, separation, masses, restitution)
        gaps = []
        for boost in ((0.0, 0.0, 0.0), (5.0, -3.0, 2.0)):
            label = f"masses={masses}, boost={boost}"
            joint_qd = np.zeros(12)
            joint_qd[0:3] = np.array([2.0, 0.0, 0.0]) + boost
            joint_qd[6:9] = np.array([-1.0, 0.0, 0.0]) + boost
            start, end, count = _run(model, joint_qd, True, dt)
            test.assertEqual(count, 1, label)
            q0 = start.body_q.numpy().astype(np.float64)
            q = end.body_q.numpy().astype(np.float64)
            v = end.body_qd.numpy().astype(np.float64)
            m = np.array(masses)
            u_plus = v[body_b][0] - v[body_a][0]
            test.assertAlmostEqual(u_plus, restitution * closing, delta=1.0e-5, msg=label)
            gap = q[body_b][0] - q[body_a][0] - 2.0 * RADIUS
            gaps.append(gap)
            test.assertAlmostEqual(gap, u_plus * (dt - separation / closing), delta=2.0e-8, msg=label)
            momentum = m[0] * v[body_a][:3] + m[1] * v[body_b][:3]
            np.testing.assert_allclose(momentum, m[0] * joint_qd[0:3] + m[1] * joint_qd[6:9], atol=2.0e-5)
            com = (m[0] * q[body_a][:3] + m[1] * q[body_b][:3]) / m.sum()
            com_free = (m[0] * (q0[body_a][:3] + joint_qd[0:3] * dt) + m[1] * (q0[body_b][:3] + joint_qd[6:9] * dt)) / (
                m.sum()
            )
            np.testing.assert_allclose(com, com_free, atol=1.0e-6, err_msg=label)
        test.assertAlmostEqual(gaps[0], gaps[1], delta=2.0e-8, msg=f"masses={masses}: frame dependent")


def test_time_of_impact_times_oblique_spinning_impacts_with_friction(test, device):
    """Move an oblique, spinning, rubbing impact along its free flight until the impact and its result after it.

    Also with a FREE joint whose parent anchor is rotated, which expresses ``joint_qd`` in that frame.
    """
    dt, restitution, mu, fraction = 2.0e-3, 0.6, 0.4, 0.37
    v = np.array([1.2, -0.7, -3.0])
    w = np.array([4.0, 2.0, -6.0])
    separation = fraction * 3.0 * dt
    anchors = (None, wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 1.0, 0.2)), 1.1))
    for anchor in anchors:
        label = "world anchor" if anchor is None else "rotated anchor"
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        xform = wp.transform(wp.vec3(0.0, 0.0, RADIUS + separation), wp.quat_identity())
        joint_qd = np.concatenate([v, w])
        if anchor is None:
            body = builder.add_body(xform=xform, mass=1.0, inertia=_sphere_inertia(1.0), lock_inertia=True)
        else:
            body = builder.add_link(xform=xform, mass=1.0, inertia=_sphere_inertia(1.0), lock_inertia=True)
            joint = builder.add_joint_free(child=body, parent_xform=wp.transform(wp.vec3(), anchor))
            builder.add_articulation([joint])
            inverse = wp.quat_inverse(anchor)
            joint_qd = np.concatenate([wp.quat_rotate(inverse, wp.vec3(*v)), wp.quat_rotate(inverse, wp.vec3(*w))])
        builder.add_shape_sphere(body, radius=RADIUS, cfg=_material(restitution, mu))
        builder.add_ground_plane(cfg=_material(restitution, mu))
        model = builder.finalize(device=device)
        ends = {}
        for timed in (False, True):
            start, end, count = _run(model, joint_qd, timed, dt, run_to_run=True)
            test.assertEqual(count, 1, label)
            ends[timed] = (start.body_q.numpy()[body][:3].astype(np.float64), end)
        x0, timed = ends[True]
        x1 = timed.body_q.numpy()[body][:3].astype(np.float64)
        v1 = timed.body_qd.numpy()[body][:3].astype(np.float64)
        t_c = separation / 3.0
        np.testing.assert_allclose(x1, x0 + v * t_c + v1 * (dt - t_c), atol=2.0e-8, err_msg=label)
        np.testing.assert_array_equal(timed.body_qd.numpy(), ends[False][1].body_qd.numpy(), err_msg=label)
        test.assertAlmostEqual(float(v1[2]), restitution * 3.0, delta=1.0e-5, msg=label)


def test_time_of_impact_times_a_flat_box_landing_on_four_contacts(test, device):
    """Treat the four simultaneous corner contacts of a flat landing as one impact."""
    dt, restitution, fraction, half = 2.0e-3, 0.5, 0.63, 0.05
    separation = fraction * 2.0 * dt
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    box = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, half + separation), wp.quat_identity()),
        mass=1.0,
        inertia=_diagonal_inertia(1.0 / 6.0 * 4.0 * half * half),
        lock_inertia=True,
    )
    builder.add_shape_box(box, hx=half, hy=half, hz=half, cfg=_material(restitution))
    builder.add_ground_plane(cfg=_material(restitution))
    model = builder.finalize(device=device)
    _start, end, count = _run(model, [0.0, 0.0, -2.0, 0.0, 0.0, 0.0], True, dt)
    test.assertEqual(count, 4)
    vz = float(end.body_qd.numpy()[box][2])
    test.assertAlmostEqual(vz, restitution * 2.0, delta=1.0e-5)
    test.assertAlmostEqual(float(end.body_q.numpy()[box][2]) - half, vz * (dt - separation / 2.0), delta=2.0e-8)
    np.testing.assert_allclose(end.body_q.numpy()[box][3:], [0.0, 0.0, 0.0, 1.0], atol=1.0e-7)


def _mixed_world(builder, restitution):
    """A world with a resting box, an articulated pendulum touching the ground, a ball wedged between the ground
    and a wall, a ball about to hit the pendulum, and a free ball impact, all with friction."""
    cfg = _material(restitution, 0.5)
    builder.add_ground_plane(cfg=cfg)
    resting = builder.add_body(
        xform=wp.transform(wp.vec3(0.5, 0.0, 0.05), wp.quat_identity()),
        mass=2.0,
        inertia=_diagonal_inertia(2.0 * 0.1**2 / 6.0),
        lock_inertia=True,
    )
    builder.add_shape_box(resting, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    wall = wp.transform(wp.vec3(-0.5 - 0.1 - RADIUS - 1.0e-3, 0.0, 0.5), wp.quat_identity())
    builder.add_shape_box(-1, xform=wall, hx=0.1, hy=0.5, hz=0.5, cfg=cfg)
    wedged = builder.add_body(
        xform=wp.transform(wp.vec3(-0.5, 0.0, RADIUS + 1.0e-3), wp.quat_identity()),
        mass=1.0,
        inertia=_sphere_inertia(1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(wedged, radius=RADIUS, cfg=cfg)
    link = builder.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.2), wp.quat_identity()),
        mass=1.0,
        inertia=_sphere_inertia(1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(link, radius=RADIUS, cfg=cfg)
    hinge = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 0.2), wp.quat_identity()),
    )
    builder.add_articulation([hinge])
    striker = builder.add_body(
        xform=wp.transform(wp.vec3(1.0, 0.0, 0.2 + 2.0 * RADIUS + 1.0e-3), wp.quat_identity()),
        mass=1.0,
        inertia=_sphere_inertia(1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(striker, radius=RADIUS, cfg=cfg)
    free = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.8, RADIUS + 1.0e-3), wp.quat_identity()),
        mass=1.0,
        inertia=_sphere_inertia(1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(free, radius=RADIUS, cfg=cfg)
    return {"resting": resting, "wedged": wedged, "link": link, "striker": striker, "free": free}


def test_time_of_impact_leaves_shared_and_articulated_contacts_on_the_default_law(test, device):
    """Change only isolated free-body impacts: other bodies of the same worlds step bit for bit as by default."""
    dt, restitution, worlds = 1.0e-3, 0.7, 3
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
    for _ in range(worlds):
        world = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
        names = _mixed_world(world, restitution)
        scene.add_world(world)
    model = scene.finalize(device=device)
    per_world = model.body_count // worlds
    joint_qd = model.joint_qd.numpy().copy()
    joint_child = model.joint_child.numpy()
    qd_start = model.joint_qd_start.numpy()
    for w in range(worlds):
        for name, velocity in (
            ("wedged", (-2.0, 0.0, -2.0)),
            ("striker", (0.0, 0.0, -2.0)),
            ("free", (0.0, 0.0, -2.0)),
        ):
            joint = int(np.flatnonzero(joint_child == w * per_world + names[name])[0])
            joint_qd[qd_start[joint] : qd_start[joint] + 3] = velocity
    ends = {timed: _run(model, joint_qd, timed, dt, run_to_run=True)[1] for timed in (False, True)}
    q_default, q_timed = ends[False].body_q.numpy(), ends[True].body_q.numpy()
    qd_default, qd_timed = ends[False].body_qd.numpy(), ends[True].body_qd.numpy()
    for w in range(worlds):
        for name in ("resting", "wedged", "link", "striker"):
            body = w * per_world + names[name]
            np.testing.assert_array_equal(q_timed[body], q_default[body], err_msg=f"world {w}: {name}")
            np.testing.assert_array_equal(qd_timed[body], qd_default[body], err_msg=f"world {w}: {name}")
        free = w * per_world + names["free"]
        test.assertFalse(np.array_equal(q_timed[free], q_default[free]), f"world {w}: the free impact was not timed")


def test_time_of_impact_elastic_bounces_stay_on_the_exact_bounce_without_double_bounces(test, device):
    """Bounce an elastic ball for many periods on the exact bounce of the integrator's free flight, once per impact.

    The default law snaps every elastic bounce to whole steps: its bounce period drifts by up to a step per bounce.
    """
    dt, steps = 1.0 / 240.0, 1200
    heights = 0.3 + 0.013 * np.arange(4)
    model = _drop_worlds(device, heights, 1.0, GRAVITY)
    raised = heights + GRAVITY * dt * dt / 8.0
    worst = {}
    for timed in (False, True):
        solver = _solver(model, timed, restitution_velocity_threshold=0.05)
        state_0, state_1 = model.state(), model.state()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        vz = np.zeros((steps, len(heights)))
        error = 0.0
        for i in range(steps):
            contacts.clear()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, model.control(), contacts, dt)
            state_0, state_1 = state_1, state_0
            vz[i] = state_0.body_qd.numpy()[:, 2]
            gap = state_0.body_q.numpy()[:, 2] - RADIUS
            error = max(error, float(np.max(np.abs(gap - [_parabola_gap((i + 1.5) * dt, h, 1.0) for h in raised]))))
        worst[timed] = error
        bounces = (vz[:-1] < 0.0) & (vz[1:] > 0.0)
        for w in range(len(heights)):
            steps_at = np.flatnonzero(bounces[:, w])
            test.assertGreaterEqual(steps_at.size, 8)
            # A double bounce would show as a second rebound a step or two after the first.
            test.assertGreater(int(np.diff(steps_at).min()), 100)
    test.assertLess(worst[True], 5.0e-5, f"timed bounces left the exact bounce by {worst[True]:.3e} m")
    test.assertGreater(worst[False], 5.0e-2, f"default law unexpectedly tracked the bounce ({worst[False]:.3e} m)")


def test_time_of_impact_leaves_impacts_on_moving_kinematic_bodies_on_the_default_law(test, device):
    """Keep the default law for a ball hit by a moving kinematic paddle, whose motion the timing cannot see."""
    dt = 1.0e-3
    for fraction in (0.25, 0.5, 0.75):
        separation = fraction * 3.0 * dt
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        paddle = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()),
            mass=1.0,
            inertia=_diagonal_inertia(0.01),
            lock_inertia=True,
        )
        builder.add_shape_box(paddle, hx=0.5, hy=0.5, hz=0.05, cfg=_material(0.5))
        ball = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, RADIUS + separation), wp.quat_identity()),
            mass=1.0,
            inertia=_sphere_inertia(1.0),
            lock_inertia=True,
        )
        builder.add_shape_sphere(ball, radius=RADIUS, cfg=_material(0.5))
        builder.body_flags[paddle] = int(newton.BodyFlags.KINEMATIC)
        model = builder.finalize(device=device)
        joint_qd = np.zeros(12)
        joint_qd[2] = 2.0
        joint_qd[8] = -1.0
        ends = {timed: _run(model, joint_qd, timed, dt, run_to_run=True)[1] for timed in (False, True)}
        label = f"fraction={fraction}"
        np.testing.assert_array_equal(ends[True].body_q.numpy(), ends[False].body_q.numpy(), err_msg=label)
        np.testing.assert_array_equal(ends[True].body_qd.numpy(), ends[False].body_qd.numpy(), err_msg=label)
        qd = ends[True].body_qd.numpy()
        test.assertAlmostEqual(float(qd[ball][2] - qd[paddle][2]), 1.5, delta=1.0e-4, msg=label)


def test_time_of_impact_neighbours_timed_at_different_phases_keep_their_gap(test, device):
    """Keep two sliding boxes apart when they land in one step at different impact phases.

    The boxes are 2 mm apart and both move at 1 m/s along +x and downward, from gaps of 9 mm and 1 mm. Timed
    alone, the trailing box would move with fraction 0.9 and the leading one with 0.1, which would end their
    centres 6 mm closer than a box width. Their side contact, which neither motion reaches, must block both.
    """
    dt, restitution, half, gap = 1.0e-2, 1.0, 0.05, 2.0e-3
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _material(restitution, 1.0)
    cfg.gap = 0.02
    boxes = []
    for k, height in enumerate((9.0e-3, 1.0e-3)):
        box = builder.add_body(
            xform=wp.transform(wp.vec3(k * (2.0 * half + gap), 0.0, half + height), wp.quat_identity()),
            mass=1.0,
            inertia=_diagonal_inertia(1.0 / 6.0 * 4.0 * half * half),
            lock_inertia=True,
        )
        builder.add_shape_box(box, hx=half, hy=half, hz=half, cfg=cfg)
        boxes.append(box)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device)
    joint_qd = np.zeros(12)
    joint_qd[[0, 6]] = 1.0
    joint_qd[[2, 8]] = -1.0
    ends = {timed: _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)[1] for timed in (False, True)}
    for timed, end in ends.items():
        q = end.body_q.numpy().astype(np.float64)
        separation = q[boxes[1]][0] - q[boxes[0]][0] - 2.0 * half
        test.assertAlmostEqual(separation, gap, delta=1.0e-5, msg=f"timed={timed}: boxes interpenetrate")
    np.testing.assert_array_equal(ends[True].body_q.numpy(), ends[False].body_q.numpy())
    np.testing.assert_array_equal(ends[True].body_qd.numpy(), ends[False].body_qd.numpy())


def _two_landing_boxes(device, spacing, box_gap, ground_gap):
    """Two boxes sliding along +x side by side above the ground, at gaps of 9 mm and 1 mm, ``spacing`` apart."""
    half = 0.05
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    box_cfg = _material(1.0, 1.0)
    box_cfg.gap = box_gap
    boxes = []
    for k, height in enumerate((9.0e-3, 1.0e-3)):
        box = builder.add_body(
            xform=wp.transform(wp.vec3(k * (2.0 * half + spacing), 0.0, half + height), wp.quat_identity()),
            mass=1.0,
            inertia=_diagonal_inertia(1.0 / 6.0 * 4.0 * half * half),
            lock_inertia=True,
        )
        builder.add_shape_box(box, hx=half, hy=half, hz=half, cfg=box_cfg)
        boxes.append(box)
    ground_cfg = _material(1.0, 1.0)
    ground_cfg.gap = ground_gap
    builder.add_ground_plane(cfg=ground_cfg)
    return builder.finalize(device=device), boxes, half


def _box_shapes(model, boxes):
    shape_body = model.shape_body.numpy()
    return [int(np.flatnonzero(shape_body == box)[0]) for box in boxes]


def test_time_of_impact_neighbours_without_a_reported_contact_keep_their_gap(test, device):
    """Keep two boxes timed at different phases apart when the collision pass reports no contact between them.

    The boxes are 3 mm apart with a shape gap of 1 mm, so no side contact is reported: nothing in the step that
    the contacts see brings them together. Timed alone, the trailing box would move 9 mm and the leading one 1 mm
    along x (their friction stops them), which would end them 5 mm into each other. The guard must not need a
    reported contact: the boxes are close enough for the timing to reach, so both keep the default law.
    """
    dt, spacing = 1.0e-2, 3.0e-3
    model, boxes, half = _two_landing_boxes(device, spacing, 1.0e-3, 0.02)
    joint_qd = np.zeros(12)
    joint_qd[[0, 6]] = 1.0
    joint_qd[[2, 8]] = -1.0
    # Non-vacuity: the collision pass reports the ground contacts but none between the boxes.
    state = model.state()
    state.joint_qd.assign(joint_qd.astype(np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(count, 0)
    pairs = {
        frozenset((int(a), int(b)))
        for a, b in zip(
            contacts.rigid_contact_shape0.numpy()[:count], contacts.rigid_contact_shape1.numpy()[:count], strict=True
        )
    }
    test.assertNotIn(frozenset(_box_shapes(model, boxes)), pairs)
    ends = {timed: _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)[1] for timed in (False, True)}
    for timed, end in ends.items():
        q = end.body_q.numpy().astype(np.float64)
        separation = q[boxes[1]][0] - q[boxes[0]][0] - 2.0 * half
        test.assertAlmostEqual(separation, spacing, delta=1.0e-5, msg=f"timed={timed}: boxes pushed together")
    np.testing.assert_array_equal(ends[True].body_q.numpy(), ends[False].body_q.numpy())
    np.testing.assert_array_equal(ends[True].body_qd.numpy(), ends[False].body_qd.numpy())


def test_time_of_impact_keeps_a_timed_box_off_an_unreported_static_wall(test, device):
    """Keep a timed box out of a static wall that the collision pass reports no contact with.

    The box slides at 1 m/s along +x toward the wall, 3 mm away, and lands from a gap of 9 mm; the shape gaps of
    1 mm report no wall contact. Timed, its friction-stopped motion would carry it 9 mm along x, 6 mm into the wall.
    The ground it lands on is what its impact hits, so only the wall untimes it; a wall-free scene stays timed.
    """
    dt, half, spacing = 1.0e-2, 0.05, 3.0e-3
    for layout in ("single", "globals_first", "globals_last", "no_wall"):
        with_wall = layout != "no_wall"
        replicated = layout.startswith("globals")
        joint_qd = np.tile([1.0, 0.0, -1.0, 0.0, 0.0, 0.0], 2 if replicated else 1)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        cfg = _material(1.0, 1.0)
        cfg.gap = 1.0e-3
        box = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, half + 9.0e-3), wp.quat_identity()),
            mass=1.0,
            inertia=_diagonal_inertia(1.0 / 6.0 * 4.0 * half * half),
            lock_inertia=True,
        )
        builder.add_shape_box(box, hx=half, hy=half, hz=half, cfg=cfg)
        if replicated:
            scene = builder
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            if layout == "globals_last":
                builder.replicate(scene, 2)
        if with_wall:
            wall = wp.transform(wp.vec3(half + spacing + 0.05, 0.0, 0.5), wp.quat_identity())
            wall_shape = builder.add_shape_box(-1, xform=wall, hx=0.05, hy=0.5, hz=0.5, cfg=cfg)
        ground_cfg = _material(1.0, 1.0)
        ground_cfg.gap = 0.02
        builder.add_ground_plane(cfg=ground_cfg)
        if layout == "globals_first":
            builder.replicate(scene, 2)
        model = builder.finalize(device=device)
        label = layout
        if with_wall:
            # Non-vacuity: the ground contacts are reported, the wall contact is not.
            state = model.state()
            state.joint_qd.assign(joint_qd.astype(np.float32))
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
            contacts = pipeline.contacts()
            pipeline.collide(state, contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            test.assertGreater(count, 0)
            touched = set(contacts.rigid_contact_shape0.numpy()[:count]) | set(
                contacts.rigid_contact_shape1.numpy()[:count]
            )
            test.assertNotIn(wall_shape, touched)
        ends = {timed: _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)[1] for timed in (False, True)}
        q_default = ends[False].body_q.numpy().astype(np.float64)
        q_timed = ends[True].body_q.numpy().astype(np.float64)
        if with_wall:
            # The wall's face is at x = half + spacing, the box's at its center + half.
            clearance = (half + spacing) - (q_timed[:, 0] + half)
            np.testing.assert_allclose(clearance, spacing, atol=1.0e-5, err_msg=label)
            np.testing.assert_array_equal(q_timed, q_default, err_msg=label)
        else:
            test.assertLess(q_timed[box][2], q_default[box][2] - 1.0e-3, label)


def test_time_of_impact_times_neighbours_out_of_reach(test, device):
    """Still time the same two landings when the boxes are too far apart for the timing to bring them together."""
    dt, spacing = 1.0e-2, 0.5
    model, boxes, _half = _two_landing_boxes(device, spacing, 1.0e-3, 0.02)
    joint_qd = np.zeros(12)
    joint_qd[[0, 6]] = 1.0
    joint_qd[[2, 8]] = -1.0
    ends = {timed: _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)[1] for timed in (False, True)}
    q_default = ends[False].body_q.numpy().astype(np.float64)
    q_timed = ends[True].body_q.numpy().astype(np.float64)
    for box in boxes:
        test.assertFalse(np.array_equal(q_timed[box], q_default[box]), f"box {box} was not timed")
    # Each box ends lower than by the default law, which ends (1 + e) phi farther out.
    test.assertLess(q_timed[boxes[0]][2], q_default[boxes[0]][2] - 1.0e-3)


def test_time_of_impact_cuda_graph_replay_matches_eager(test, device):
    """Replay a captured timed step over several bounces bit for bit like eager stepping."""
    dt, steps = 1.0 / 120.0, 120
    heights = 0.2 + 0.011 * np.arange(4)

    def make():
        model = _drop_worlds(device, heights, 0.8, GRAVITY)
        solver = _solver(model, True, restitution_velocity_threshold=0.05)
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        pipeline = newton.CollisionPipeline(model, broad_phase="nxn")
        contacts = pipeline.contacts()
        control = model.control()

        def step():
            contacts.clear()
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, control, contacts, dt)
            # Keep addresses stable for graph replay.
            wp.copy(state_in.body_q, state_out.body_q)
            wp.copy(state_in.body_qd, state_out.body_qd)
            wp.copy(state_in.joint_q, state_out.joint_q)
            wp.copy(state_in.joint_qd, state_out.joint_qd)

        return state_in, step

    graph_state, graph_step = make()
    eager_state, eager_step = make()
    # The first step compiles the kernels; both fixtures take it eagerly.
    graph_step()
    eager_step()
    # Capturing records the step without running it.
    with wp.ScopedCapture(device) as capture:
        graph_step()
    for _ in range(steps - 1):
        wp.capture_launch(capture.graph)
        eager_step()
    np.testing.assert_array_equal(graph_state.body_q.numpy(), eager_state.body_q.numpy())
    np.testing.assert_array_equal(graph_state.body_qd.numpy(), eager_state.body_qd.numpy())
    # Non-vacuity: every ball has bounced and is moving up or down again.
    test.assertTrue(np.all(graph_state.body_q.numpy()[:, 2] - RADIUS > 1.0e-3))


def _spinning_ball_with_probe(device, probe_height, wall_face):
    """A spinning ball landing on the ground, with a small probe sphere on it and an optional static wall along +x.

    The probe is authored ``probe_height`` above the ball's center; the wall's face is at ``x = wall_face``.
    """
    dt = 1.0e-2
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    ball_cfg = _material(0.5, 1.0)
    ball_cfg.gap = 0.02
    side_cfg = _material(0.5, 1.0)
    side_cfg.gap = 1.0e-3
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, RADIUS + 0.8 * 3.0 * dt), wp.quat_identity()),
        mass=1.0,
        inertia=_sphere_inertia(1.0),
        lock_inertia=True,
    )
    builder.add_shape_sphere(body, radius=RADIUS, cfg=ball_cfg)
    probe = builder.add_shape_sphere(
        body, xform=wp.transform(wp.vec3(0.0, 0.0, probe_height), wp.quat_identity()), radius=0.01, cfg=side_cfg
    )
    wall = None
    if wall_face is not None:
        wall_xform = wp.transform(wp.vec3(wall_face + 0.05, 0.0, 0.5), wp.quat_identity())
        wall = builder.add_shape_box(-1, xform=wall_xform, hx=0.05, hy=0.5, hz=0.5, cfg=side_cfg)
    builder.add_ground_plane(cfg=ball_cfg)
    return builder.finalize(device=device), body, probe, wall, dt


def _step_after_moving_probe(model, body, probe, wall, dt, timed, probe_height, probe_radius=None):
    """Construct the solver, move the probe to ``probe_height`` (and resize it to ``probe_radius``), notify, and
    take one step from a spinning landing.

    Returns the probe's end position and whether the collision pass reported a wall contact.
    """
    mode = wp.DeterministicMode.RUN_TO_RUN
    solver = _solver(model, timed, iterations=64, deterministic=mode)
    xform = model.shape_transform.numpy()
    xform[probe, :3] = (0.0, 0.0, probe_height)
    model.shape_transform.assign(xform)
    if probe_radius is not None:
        scale = model.shape_scale.numpy()
        scale[probe] = (probe_radius, probe_radius, probe_radius)
        model.shape_scale.assign(scale)
        radius = model.shape_collision_radius.numpy()
        radius[probe] = probe_radius
        model.shape_collision_radius.assign(radius)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.assign(np.array([0.0, 0.0, -3.0, 0.0, 100.0, 0.0], dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=mode)
    contacts = pipeline.contacts()
    contacts.clear()
    pipeline.collide(state_0, contacts)
    count = int(contacts.rigid_contact_count.numpy()[0])
    touched = set(contacts.rigid_contact_shape0.numpy()[:count]) | set(contacts.rigid_contact_shape1.numpy()[:count])
    solver.step(state_0, state_1, model.control(), contacts, dt)
    q = state_1.body_q.numpy()[body].astype(np.float64)
    end = wp.transform(wp.vec3(*q[:3]), wp.quat(*q[3:]))
    return np.array(wp.transform_point(end, wp.vec3(0.0, 0.0, probe_height))), wall is not None and wall in touched


def test_time_of_impact_guard_follows_a_shape_moved_after_construction(test, device):
    """Keep a timed body off an unreported wall when one of its shapes was moved outward after construction.

    The probe is authored at the ball's center and moved 0.6 m above it after the solver was built, with a
    SHAPE_PROPERTIES notification. The ball lands spinning at 100 rad/s, so its friction changes its spin and the
    timing turns the probe about 0.3 m farther along +x than the default law. The guard bounds that turn by the
    body's extent: an extent kept from construction (the ball alone) would let the probe end 74 mm inside the wall.
    """
    height, face = 0.6, 0.367
    # Non-vacuity: without the wall, the moved probe is timed and ends past the wall's face.
    model, body, probe, wall, dt = _spinning_ball_with_probe(device, 0.0, None)
    default = _step_after_moving_probe(model, body, probe, wall, dt, False, height)[0]
    timed = _step_after_moving_probe(model, body, probe, wall, dt, True, height)[0]
    test.assertGreater(timed[0] + 0.01, face + 0.05)
    test.assertLess(default[0] + 0.01, face - 0.2)
    ends = {}
    for is_timed in (False, True):
        model, body, probe, wall, dt = _spinning_ball_with_probe(device, 0.0, face)
        ends[is_timed], wall_contact = _step_after_moving_probe(model, body, probe, wall, dt, is_timed, height)
        test.assertFalse(wall_contact, f"timed={is_timed}: the wall contact is reported")
    penetration = ends[True][0] + 0.01 - face
    test.assertLess(penetration, 0.0, "timed probe pushed into the wall")
    np.testing.assert_array_equal(ends[True], ends[False])


def test_time_of_impact_guard_follows_a_shape_grown_after_construction(test, device):
    """Keep a timed body off an unreported wall when one of its shapes was grown after construction.

    The probe, 1.5 m above the ball, grows from a radius of 10 mm to 1.0 m by ``shape_scale`` with a
    SHAPE_PROPERTIES notification. The broad and narrow phases follow the new radius, but the model's local
    collision AABBs keep the authored one. A guard that bounds the probe by those would let the timing end the
    grown probe 175 mm inside the wall. The timed probe ends 0.1 m above the ground, which does not untime it.
    """
    height, radius, face = 1.5, 1.0, 1.9
    model, body, probe, wall, dt = _spinning_ball_with_probe(device, height, None)
    default = _step_after_moving_probe(model, body, probe, wall, dt, False, height, radius)[0]
    timed = _step_after_moving_probe(model, body, probe, wall, dt, True, height, radius)[0]
    # Non-vacuity: without the wall, the grown probe is timed and ends past the wall's face.
    test.assertGreater(timed[0] + radius, face + 0.05)
    test.assertLess(default[0] + radius, face - 0.5)
    ends = {}
    for is_timed in (False, True):
        model, body, probe, wall, dt = _spinning_ball_with_probe(device, height, face)
        ends[is_timed], wall_contact = _step_after_moving_probe(model, body, probe, wall, dt, is_timed, height, radius)
        test.assertFalse(wall_contact, f"timed={is_timed}: the wall contact is reported")
    test.assertLess(ends[True][0] + radius - face, 0.0, "timed grown probe pushed into the wall")
    np.testing.assert_array_equal(ends[True], ends[False])


def test_time_of_impact_extent_follows_model_notifications(test, device):
    """Refresh the guard's per-body extent on every notification that changes one of its inputs."""
    model, body, probe, _wall, _dt = _spinning_ball_with_probe(device, 0.0, None)
    solver = _solver(model, True)

    def extent(s):
        return s._impact_timing_buffers["body_extent"].numpy()[body]

    built = extent(solver)
    edits = (
        ("shape_transform", newton.ModelFlags.SHAPE_PROPERTIES, lambda a: a.__setitem__((probe, 2), 0.5)),
        ("shape_margin", newton.ModelFlags.SHAPE_PROPERTIES, lambda a: a.__setitem__(probe, 0.2)),
        ("shape_scale", newton.ModelFlags.SHAPE_PROPERTIES, lambda a: a.__setitem__(probe, (0.3, 0.3, 0.3))),
        ("body_com", newton.ModelFlags.BODY_INERTIAL_PROPERTIES, lambda a: a.__setitem__(body, (0.0, 0.0, -0.3))),
    )
    for name, flag, edit in edits:
        array = getattr(model, name)
        values = array.numpy()
        edit(values)
        array.assign(values)
        solver.notify_model_changed(flag)
        fresh = extent(_solver(model, True))
        test.assertGreater(fresh, built, name)
        test.assertAlmostEqual(float(extent(solver)), float(fresh), delta=1.0e-6, msg=name)
        built = fresh


def test_time_of_impact_rejects_temporal_iterations(test, device):
    """Raise at construction instead of silently leaving every impact on the default law."""
    model = _drop_worlds(device, [1.0e-3], 0.5, 0.0)
    options = {"articulated_contact_response": "propagation", "contact_hertz": 20.0, "temporal_iterations": True}
    # Non-vacuity: the same options construct without the timing.
    newton.solvers.SolverSteel(model, **options)
    with test.assertRaisesRegex(ValueError, "restitution_time_of_impact=True does not support temporal_iterations"):
        newton.solvers.SolverSteel(model, restitution_time_of_impact=True, **options)


def test_time_of_impact_with_substeps_times_each_substep(test, device):
    """Time an impact inside either substep as two plain steps of ``dt / 2`` time it, under gravity."""
    dt, speed, restitution = 2.0e-3, 3.0, 0.5
    # Impacts in the first and in the second substep.
    fractions = np.array([0.05, 0.2, 0.4, 0.6, 0.8, 0.95])
    model = _drop_worlds(device, fractions * speed * dt, restitution, GRAVITY)
    joint_qd = np.zeros(6 * len(fractions))
    joint_qd[2::6] = -speed
    ends = {}
    for timed in (False, True):
        for substeps, step_dt, steps in ((2, dt, 1), (1, 0.5 * dt, 2)):
            _start, end, count = _run(model, joint_qd, timed, step_dt, steps=steps, run_to_run=True, substeps=substeps)
            test.assertEqual(count, len(fractions))
            ends[timed, substeps] = (end.body_q.numpy()[:, 2] - RADIUS, end.body_qd.numpy()[:, 2])
    for timed in (False, True):
        for k in range(2):
            np.testing.assert_allclose(ends[timed, 2][k], ends[timed, 1][k], atol=1.0e-7, err_msg=f"timed={timed}")
    # The half-step law of the substep that holds the impact; a second-substep impact starts from the
    # first substep's free drift.
    half = 0.5 * dt
    expected = []
    for phi in fractions * speed * dt:
        u0 = -speed
        if phi + half * (u0 - GRAVITY * half) > 0.0:
            next_phi, u0 = phi + half * (u0 - GRAVITY * half), u0 - GRAVITY * half
            _t, _rebound, gap = _timed_impact(next_phi, u0, u0 - GRAVITY * half, restitution, half)
        else:
            _t, rebound, gap = _timed_impact(phi, u0, u0 - GRAVITY * half, restitution, half)
            gap += half * (rebound - GRAVITY * half)
        expected.append(gap)
    np.testing.assert_allclose(ends[True, 2][0], expected, atol=2.0e-8)
    # Non-vacuity: the default law ends farther out.
    test.assertTrue(np.all(ends[False, 2][0] - ends[True, 2][0] > 1.0e-5))


def _surface_impact(device, phi, speed, surface_velocity, timed):
    """Step a sphere closing on the ground at ``speed`` from gap ``phi`` with a caller-filled surface velocity."""
    model = _drop_worlds(device, [phi], 0.5, 0.0)
    mode = wp.DeterministicMode.RUN_TO_RUN
    solver = _solver(model, timed, deterministic=mode, contact_surface_normal_velocity=True)
    state_0, state_1 = model.state(), model.state()
    state_0.joint_qd.assign(np.array([0.0, 0.0, -speed, 0.0, 0.0, 0.0], dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    pipeline = newton.CollisionPipeline(model, broad_phase="nxn", deterministic=mode)
    contacts = pipeline.contacts()
    pipeline.collide(state_0, contacts)
    test_count = int(contacts.rigid_contact_count.numpy()[0])
    contacts.rigid_contact_surface_velocity = wp.full(
        contacts.rigid_contact_max, wp.vec3(*surface_velocity), device=device
    )
    solver.step(state_0, state_1, model.control(), contacts, 1.0e-3)
    return state_1.body_q.numpy()[0, 2] - RADIUS, state_1.body_qd.numpy()[0, 2], test_count


def test_time_of_impact_leaves_impacts_on_normally_moving_surfaces_on_the_default_law(test, device):
    """Keep an impact on a surface moving along its normal on the default law, which rebounds from that surface.

    A tangential surface velocity (a conveyor) leaves the normal law and the timing as on a still surface.
    """
    dt, speed, restitution = 1.0e-3, 2.0, 0.5
    phi = 0.4 * speed * dt
    for surface in (-0.5, 0.5):
        ends = {timed: _surface_impact(device, phi, speed, (0.0, 0.0, surface), timed) for timed in (False, True)}
        test.assertEqual(ends[True][2], 1)
        test.assertEqual(ends[True][:2], ends[False][:2], f"surface={surface}")
        # The ground is shape 0, so the surface moves at -s along +z and the ball closes on it at s - speed:
        # it leaves at -s + e (speed - s).
        test.assertAlmostEqual(float(ends[True][1]), -surface + restitution * (speed - surface), delta=1.0e-4)
    for surface in ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0)):
        gap, velocity, count = _surface_impact(device, phi, speed, surface, True)
        default_gap = _surface_impact(device, phi, speed, surface, False)[0]
        test.assertEqual(count, 1)
        # Timed: free flight to the surface, then the rebound, as on a still surface.
        test.assertAlmostEqual(float(gap), restitution * (speed * dt - phi), delta=2.0e-8, msg=str(surface))
        test.assertAlmostEqual(float(velocity), restitution * speed, delta=1.0e-5, msg=str(surface))
        test.assertGreater(float(default_gap - gap), 1.0e-4, str(surface))


def _ball_with_low_probe(device, partner, probe=True):
    """A spinning, sliding ball landing on a plane or on a heavy free slab, with a small massless probe sphere on it.

    The ball (gap 10 mm) starts 5 mm above the surface; the probe and the surface have gaps of 0.1 mm, so only the
    ball reports a contact. The probe starts 3.55 mm above the surface. Returns the model, the ball, the slab (or
    None) and the probe's local position.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    ball_cfg = _material(0.5, 2.0)
    ball_cfg.gap = 1.0e-2
    side_cfg = _material(0.5, 2.0)
    side_cfg.gap = 1.0e-4
    ball = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.055), wp.quat_identity()),
        mass=1.0,
        inertia=_diagonal_inertia(1.0e-3),
        lock_inertia=True,
    )
    builder.add_shape_sphere(ball, radius=RADIUS, cfg=ball_cfg)
    local = (-0.045 * np.sin(0.4), 0.07, -0.045 * np.cos(0.4))
    if probe:
        builder.add_shape_sphere(
            ball, xform=wp.transform(wp.vec3(*local), wp.quat_identity()), radius=0.01, cfg=side_cfg
        )
    slab = None
    if partner == "plane":
        builder.add_ground_plane(cfg=side_cfg)
    else:
        slab = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()),
            mass=1.0e4,
            inertia=_diagonal_inertia(1.0e3),
            lock_inertia=True,
        )
        builder.add_shape_box(slab, hx=1.0, hy=1.0, hz=0.05, cfg=side_cfg)
    return builder.finalize(device=device), ball, slab, local


def test_time_of_impact_guard_scopes_a_reported_hit_to_the_hitting_shape(test, device):
    """Keep another shape of a timed body out of the surface that only the body's impacting shape hits.

    The ball's timed impact hits the plane (or a heavy free slab, its timed partner). Timing turns the ball less
    than the default law, which would carry the probe from 3.55 mm above the surface to 2.5 mm below it, although
    the probe ends 14.5 mm clear by the default law. A reported hit exempts the hit shape from the neighbour guard
    only for the shape that hit it, so the probe untimes the ball. Without the probe the ball stays timed.
    """
    dt = 1.0e-2
    for partner in ("plane", "slab"):
        model, ball, slab, local = _ball_with_low_probe(device, partner)
        joint_qd = np.zeros(6 * model.body_count)
        joint_qd[:6] = (-9.2, 0.0, -1.0, 0.0, 40.0, 0.0)
        ends = {}
        for timed in (False, True):
            _start, end, count = _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)
            test.assertEqual(count, 1, partner)
            ends[timed] = end
        q = ends[True].body_q.numpy().astype(np.float64)
        pose = wp.transform(wp.vec3(*q[ball][:3]), wp.quat(*q[ball][3:]))
        surface = 0.0 if slab is None else q[slab][2] + 0.05
        clearance = float(wp.transform_point(pose, wp.vec3(*local))[2]) - 0.01 - surface
        test.assertGreater(clearance, 1.0e-2, f"{partner}: probe ends {clearance * 1.0e3:+.3f} mm from the surface")
        # Untimed: the default law's end pose (the solve took the timed rebound target, equal here up to rounding).
        np.testing.assert_allclose(
            q, ends[False].body_q.numpy().astype(np.float64), rtol=0.0, atol=1.0e-6, err_msg=partner
        )
        # Non-vacuity: without the probe the same landing is timed.
        model, ball, _slab, _local = _ball_with_low_probe(device, partner, probe=False)
        q_default, q_timed = (
            _run(model, joint_qd, timed, dt, iterations=64, run_to_run=True)[1].body_q.numpy()[ball]
            for timed in (False, True)
        )
        test.assertFalse(np.array_equal(q_default, q_timed), f"{partner}: the ball was not timed")


def test_time_of_impact_adds_no_kinetic_energy_through_the_timed_orientation(test, device):
    """Publish a timed spinning rebound with no more kinetic energy than the default law, in its timed pose.

    An elastic, frictionless impact of an anisotropic body with an offset sphere: the timing turns it to another
    end orientation than the default law, for which the published angular velocity was computed. With the same
    world angular velocity the kinetic energy ``w . R I R^T w`` in the timed pose was 2.2 % above the start energy
    with ``free_rigid_rotation="midpoint"``.
    """
    dt = 1.0e-2
    inertia = np.diag([0.004, 0.004, 0.001])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    cfg = _material(1.0)
    cfg.gap = 0.012
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.058), wp.quat_identity()),
        mass=1.0,
        inertia=wp.mat33(*inertia.flatten()),
        lock_inertia=True,
    )
    builder.add_shape_sphere(
        body, xform=wp.transform(wp.vec3(0.03, 0.0, 0.0), wp.quat_identity()), radius=RADIUS, cfg=cfg
    )
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device)
    joint_qd = np.array([0.0, 0.0, -1.0, 0.0, 0.0, 30.0])
    start_energy = 0.5 * 1.0 + 0.5 * 1.0e-3 * 30.0**2

    def energy_and_momentum(end):
        q = end.body_q.numpy()[body].astype(np.float64)
        v = end.body_qd.numpy()[body].astype(np.float64)
        rotation = np.array(wp.quat_to_matrix(wp.quat(*q[3:]))).reshape(3, 3)
        momentum = rotation @ inertia @ rotation.T @ v[3:]
        return 0.5 * v[:3] @ v[:3] + 0.5 * v[3:] @ momentum, momentum

    for rotation in ("midpoint", "end"):
        for velocity_iterations in (0, 2):
            label = f"{rotation}, velocity_iterations={velocity_iterations}"
            ends = {
                timed: _run(
                    model,
                    joint_qd,
                    timed,
                    dt,
                    iterations=64,
                    run_to_run=True,
                    free_rigid_rotation=rotation,
                    velocity_iterations=velocity_iterations,
                )[1]
                for timed in (False, True)
            }
            # Non-vacuity: the impact is timed and ends in another orientation.
            q_default = ends[False].body_q.numpy()[body]
            q_timed = ends[True].body_q.numpy()[body]
            test.assertGreater(float(np.max(np.abs(q_default[3:] - q_timed[3:]))), 1.0e-2, label)
            default_energy, default_momentum = energy_and_momentum(ends[False])
            timed_energy, timed_momentum = energy_and_momentum(ends[True])
            test.assertLessEqual(default_energy, start_energy * (1.0 + 1.0e-6), label)
            test.assertLessEqual(timed_energy, default_energy * (1.0 + 1.0e-6), label)
            if rotation == "midpoint":
                # The energy cap is inactive here. Rotating momentum with the body would also pass the energy check.
                np.testing.assert_allclose(timed_momentum, default_momentum, atol=1.0e-7, rtol=0.0, err_msg=label)
            # The rebound's linear velocity is the default law's.
            np.testing.assert_array_equal(
                ends[True].body_qd.numpy()[body][:3], ends[False].body_qd.numpy()[body][:3], err_msg=label
            )


class TestSteelImpactTiming(unittest.TestCase):
    pass


for _fn in (
    test_time_of_impact_is_off_by_default_and_read_only,
    test_time_of_impact_lands_the_rebound_at_every_phase,
    test_time_of_impact_follows_the_half_step_law_under_gravity,
    test_time_of_impact_bouncing_ball_matches_the_exact_bounces,
    test_time_of_impact_pair_conserves_momentum_in_every_frame,
    test_time_of_impact_times_oblique_spinning_impacts_with_friction,
    test_time_of_impact_times_a_flat_box_landing_on_four_contacts,
    test_time_of_impact_leaves_shared_and_articulated_contacts_on_the_default_law,
    test_time_of_impact_elastic_bounces_stay_on_the_exact_bounce_without_double_bounces,
    test_time_of_impact_leaves_impacts_on_moving_kinematic_bodies_on_the_default_law,
    test_time_of_impact_neighbours_timed_at_different_phases_keep_their_gap,
    test_time_of_impact_neighbours_without_a_reported_contact_keep_their_gap,
    test_time_of_impact_times_neighbours_out_of_reach,
    test_time_of_impact_keeps_a_timed_box_off_an_unreported_static_wall,
    test_time_of_impact_guard_follows_a_shape_moved_after_construction,
    test_time_of_impact_guard_follows_a_shape_grown_after_construction,
    test_time_of_impact_extent_follows_model_notifications,
    test_time_of_impact_rejects_temporal_iterations,
    test_time_of_impact_with_substeps_times_each_substep,
    test_time_of_impact_leaves_impacts_on_normally_moving_surfaces_on_the_default_law,
    test_time_of_impact_guard_scopes_a_reported_hit_to_the_hitting_shape,
    test_time_of_impact_adds_no_kinetic_energy_through_the_timed_orientation,
):
    add_function_test(TestSteelImpactTiming, _fn.__name__, _fn, devices=get_test_devices())
add_function_test(
    TestSteelImpactTiming,
    "test_time_of_impact_cuda_graph_replay_matches_eager",
    test_time_of_impact_cuda_graph_replay_matches_eager,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
