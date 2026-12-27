# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction patches, anchors, directions and friction modes of SolverSteel."""

import functools
import itertools
import math
import unittest
import unittest.mock
import warnings

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.friction import (
    FRICTION_PAIR_CUDA,
    PATCH_ELLIPSOID_CUDA,
    contact_pair_reversed,
    contact_plane_basis,
    contact_tangent_basis,
    coupled_contact_cuda,
    patch_ellipsoid_solve,
)
from newton._src.solvers.steel.friction_patches import (
    _pose_motion,
    finish_patch_impulses,
    link_patch_rows,
    seed_patch_impulses,
)
from newton._src.solvers.steel.kernels import (
    MF_META_ROW_TYPE_BITS,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    compute_mf_effective_mass_and_rhs,
    compute_mf_velocity_rhs,
    compute_world_contact_velocity_bias,
    momentum_beta,
    prepare_world_dense_rows,
)
from newton._src.solvers.steel.solver_steel import (
    _colored_staging_supported,
    _get_pgs_solve_mf_gs_kernel,
)
from newton.solvers import SolverSteel
from newton.tests.steel._fixtures import (
    _DEVICE,
    _SQUEEZE_SOLVER,
    COLORED_VARIANTS,
    _build_v_jaws,
    _patch_fixture,
    fixture,
    select_colored_variant,
    set_torsion_radius,
)
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices


def _response_options(response):
    """Return the solver options of a contact response; ``"colored"`` is the colored sweep of ``"propagation"``."""
    if response == "colored":
        return {"solve_mode": "colored", "articulated_contact_response": "propagation"}
    return {"articulated_contact_response": response}


def _run_squeeze(tilt_deg, steps, dt=0.005, matching="latest", substeps=1, device=None, **solver_kwargs):
    """Return the object's z drift relative to the jaws [m] (positive = up), the solver and the state."""
    model, jaws, box = _build_v_jaws(tilt_deg, device=device)
    kwargs = dict(_SQUEEZE_SOLVER)
    kwargs.update(solver_kwargs)
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn", contact_matching=matching)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    rel = []
    for _ in range(steps):
        pipeline.collide(s0, contacts)
        for _sub in range(substeps):
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, dt / substeps)
            s0, s1 = s1, s0
        bq = s0.body_q.numpy()
        rel.append(bq[box][2] - bq[jaws[0]][2])
    rel = np.asarray(rel)
    settle = int(0.5 / dt)
    return rel[-1] - rel[settle], solver, s0


def _build_incline(theta_deg: float, mu: float):
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    b.rigid_gap = 0.005
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(np.radians(theta_deg)))
    # A static slab on the world body is the incline.
    b.add_shape_box(
        -1,
        hx=2.0,
        hy=0.5,
        hz=0.05,
        xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), rot),
        cfg=newton.ModelBuilder.ShapeConfig(mu=mu),
    )
    n = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    box = b.add_body(xform=wp.transform(n * (0.05 + 0.0002), rot), label="box")
    b.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=mu))
    model = b.finalize()
    return model, box, rot


def _run_incline(steps: int, dt: float, **solver_kwargs):
    theta, mu = 30.0, 0.3
    model, box, _rot = _build_incline(theta, mu)
    solver = newton.solvers.SolverSteel(model, iterations=32, baumgarte=0.05, **solver_kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, broad_phase="nxn", contact_matching="latest")
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    for _ in range(steps):
        pipeline.collide(s0, contacts)
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
    v = s0.body_qd.numpy()[box][:3]
    down_slope = np.array([np.cos(np.radians(theta)), 0.0, -np.sin(np.radians(theta))])
    return float(np.dot(v, down_slope)), float(np.linalg.norm(v - np.dot(v, down_slope) * down_slope)), solver, contacts


def _mesh_incline_model(mus):
    """Boxes released on 15-degree static mesh slabs, one world per friction coefficient.

    Each slab's top face is two triangles whose shared diagonal runs under the box, so the box's footprint
    gets redundant contacts. Returns the model and the down-slope direction.
    """
    rot = wp.quat_from_axis_angle(wp.vec3(0.0, -1.0, 0.0), float(np.radians(15.0)))
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    for mu in mus:
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        world.add_shape_mesh(
            -1,
            mesh=newton.Mesh.create_box(1.0, 0.1, 0.025, compute_inertia=False),
            xform=wp.transform(wp.vec3(0.0), rot),
            cfg=newton.ModelBuilder.ShapeConfig(mu=mu, restitution=0.0),
        )
        start = wp.quat_rotate(rot, wp.vec3(-0.3, 0.0, 0.025 + 0.04 + 0.0005))
        box = world.add_body(xform=wp.transform(start, rot))
        world.add_shape_box(box, hx=0.05, hy=0.05, hz=0.04, cfg=newton.ModelBuilder.ShapeConfig(mu=mu, density=500.0))
        builder.add_world(world)
    return builder.finalize(), -np.array(wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0)))


def _run_mesh_incline(model, seconds: float, dt: float, iterations: int):
    """Step the inclines with friction patches; return per-step body poses and velocities, and the solver."""
    solver = newton.solvers.SolverSteel(model, iterations=iterations, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    control = model.control()
    steps, bodies = round(seconds / dt), model.body_count
    poses = wp.empty(steps * bodies, dtype=wp.transform)
    velocities = wp.empty(steps * bodies, dtype=wp.spatial_vector)
    for step in range(steps):
        pipeline.collide(s0, contacts)
        s0.clear_forces()
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
        wp.copy(poses, s0.body_q, dest_offset=step * bodies, count=bodies)
        wp.copy(velocities, s0.body_qd, dest_offset=step * bodies, count=bodies)
    return poses.numpy().reshape(steps, bodies, 7), velocities.numpy().reshape(steps, bodies, 6), solver


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchors(unittest.TestCase):
    def test_explicit_opt_out_keeps_friction_rows_velocity_only(self):
        """Preserve velocity-only rows and omit anchor state with ``friction_anchor_beta=0``."""
        model, _jaws, _box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, **_SQUEEZE_SOLVER, friction_anchor_beta=0.0)
        self.assertFalse(solver._friction_anchors_enabled)
        self.assertFalse(hasattr(solver._friction_patches, "fixed_normal"))
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn")
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
        for _ in range(40):
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, 0.005)
            s0, s1 = s1, s0
        self.assertEqual(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 0.0)
        row_type = solver._row_type.numpy()
        friction = row_type == PGS_CONSTRAINT_TYPE_FRICTION
        self.assertGreater(int(friction.sum()), 0)
        self.assertEqual(float(np.abs(solver._phi.numpy()[friction]).max()), 0.0)

    def test_anchors_do_not_require_contact_matching(self):
        """Keep patch history owned by the solver, independently of collision matching."""
        model, _jaws, _box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, **_SQUEEZE_SOLVER, friction_anchor_beta=0.2)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256)
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        solver.step(state, model.state(), model.control(), contacts, 0.005)

    def test_warmstarted_anchors_hold_a_skewed_card_pair(self):
        """Hold two inclined cards on a bridge supported by two other pairs for two seconds."""
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.002
        material = newton.ModelBuilder.ShapeConfig(mu=0.7, density=0.002 / (0.094 * 0.064 * 0.0007))
        builder.add_ground_plane(cfg=material)

        def card(y, z, pitch, yaw):
            rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), math.radians(pitch)) * wp.quat_from_axis_angle(
                wp.vec3(0, 0, 1), math.radians(yaw)
            )
            body = builder.add_body(xform=wp.transform(wp.vec3(0, y, z), rotation))
            builder.add_shape_box(body, hx=0.047, hy=0.032, hz=0.00035, cfg=material)

        def pair(y, z, skew=0):
            for side in (1, -1):
                card(y - side * 0.01375, z, side * 65, side * skew)

        pair(-0.035, 0.029)
        pair(0.035, 0.029)
        card(0, 0.05848, 0, 90)
        pair(0, 0.08775, 0.5)
        model = builder.finalize(device=_DEVICE)
        solver = SolverSteel(model, iterations=4, contact_warmstart=True, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        pipeline = newton.CollisionPipeline(model, contact_matching="latest")
        state, output = model.state(), model.state()
        control, contacts = model.control(), pipeline.contacts()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        start = state.body_q.numpy()[:, :3]
        dt = 1 / 480
        pipeline.collide(state, contacts, dt=dt)
        with wp.ScopedCapture(device=model.device) as capture:
            for _ in range(8):
                pipeline.collide(state, contacts, dt=dt)
                solver.step(state, output, control, contacts, dt)
                state, output = output, state
        for _ in range(120):
            wp.capture_launch(capture.graph)
        solver.check_constraint_capacity()
        shift = np.linalg.norm(state.body_q.numpy()[:, :3] - start, axis=1)
        self.assertLess(shift.max(), 0.005)

    def test_anchors_stop_tangential_drift_of_a_held_box(self):
        """Bound tangential drift in a tilted pinch while leaving flat-jaw behavior unaffected."""
        self._check_anchor_drift(momentum=False)

    def test_anchors_stop_tangential_drift_with_momentum(self):
        self._check_anchor_drift(momentum=True)

    def _check_anchor_drift(self, momentum):
        squeeze = functools.partial(_run_squeeze, nesterov_momentum=momentum)

        steps = int(3.0 / 0.005)
        drift_off, _, _ = squeeze(5.0, steps, friction_anchor_beta=0.0)
        drift_on, solver_on, _ = squeeze(5.0, steps, friction_anchor_beta=0.05)
        drift_on_02, _, _ = squeeze(5.0, steps, friction_anchor_beta=0.2)
        if not momentum:
            self.assertGreater(
                abs(drift_off), 5.0e-4, f"plain sweeps should leak drift without anchors, got {drift_off:.2e} m"
            )
        self.assertLess(
            abs(drift_on),
            0.03 * abs(drift_off),
            f"anchored pinch (beta 0.05) drifted {drift_on:.2e} m vs {drift_off:.2e} m",
        )
        self.assertLess(abs(drift_on_02), 2.0e-5, f"anchored pinch (beta 0.2) drifted {drift_on_02:.2e} m")
        # The held contacts are anchored (not sliding) at the end of the hold.
        valid = solver_on._friction_patches.current.valid.numpy()
        self.assertGreater(int(valid.sum()), 0)
        # Sticky matching replays body-local witness points; anchors must still hold.
        drift_sticky, _, _ = squeeze(5.0, steps, matching="sticky", friction_anchor_beta=0.2)
        self.assertLess(abs(drift_sticky), 2.0e-5, f"anchored pinch (sticky matching) drifted {drift_sticky:.2e} m")
        # Two solver substeps per collision pass: anchors map one to one on the reused
        # contact buffer instead of through its stale match index.
        drift_sub, _, _ = squeeze(5.0, steps, substeps=2, friction_anchor_beta=0.2)
        self.assertLess(abs(drift_sub), 2.0e-5, f"anchored pinch with 2 substeps per collide drifted {drift_sub:.2e} m")
        flat_on, _, _ = squeeze(0.0, steps, friction_anchor_beta=0.05)
        self.assertLess(
            abs(flat_on), 0.03 * abs(drift_off), f"anchored flat pinch drifted {flat_on:.2e} m vs {drift_off:.2e} m"
        )
        self.assertLess(abs(flat_on), 5.0e-5, f"anchored flat pinch drifted {flat_on:.2e} m")
        flat_off, _, _ = squeeze(0.0, steps, friction_anchor_beta=0.0)
        if momentum:
            # Momentum leaks drift of its own (1.9e-4 m at 8 iterations) and shrinks the tilted reference (4.3e-4 m),
            # so the flat pinch gets an absolute bound. Jaws tilted by 5 degrees drift 4.3e-4 m and fail it.
            self.assertLess(abs(flat_off), 3.0e-4, f"flat pinch without anchors drifted {flat_off:.2e} m")
        else:
            # Without anchors only the tilt should leak drift.
            self.assertLess(abs(flat_off), 0.25 * abs(drift_off))

    def test_anchors_hold_a_pinched_box_at_a_coarse_timestep(self):
        """Hold the tilted pinch at 60 Hz without re-anchoring below the Baumgarte equilibrium separation."""
        dt = 1.0 / 60.0
        drift, solver, _ = _run_squeeze(5.0, int(3.0 / dt), dt=dt, friction_anchor_beta=0.05)
        self.assertLess(abs(drift), 1.0e-3, f"anchored pinch at 60 Hz drifted {drift:.2e} m")
        sources = solver._friction_patches.current.source.numpy()
        self.assertGreater(int((sources >= 0).sum()), 0, "anchors were re-created instead of carried")

    def test_anchors_do_not_oppose_genuine_sliding(self):
        """Release saturated anchors on a 30-degree incline and preserve sliding acceleration."""
        dt, steps = 0.005, 200
        v_off, _lat_off, _, _ = _run_incline(steps, dt, friction_anchor_beta=0.0)
        v_on, lat_on, solver, contacts = _run_incline(steps, dt, friction_anchor_beta=0.2)
        g, th, mu = 9.81, np.radians(30.0), 0.3
        v_ref = g * (np.sin(th) - mu * np.cos(th)) * steps * dt
        self.assertGreater(v_off, 0.5 * v_ref)
        self.assertAlmostEqual(v_on, v_off, delta=0.05 * v_ref)
        self.assertLess(lat_on, 1.0e-3)
        # Every loaded contact slid this step, so its anchor was dropped.
        n = int(contacts.rigid_contact_count.numpy()[0])
        if n > 0:
            self.assertEqual(int(solver._friction_patches.current.valid.numpy()[:n].sum()), 0)

    def test_anchors_release_on_a_sliding_mesh_footprint(self):
        """Slide down a mesh incline at the Coulomb acceleration when the footprint has redundant contacts."""
        dt, mu = 1.0 / 120.0, 0.25
        model, down_slope = _mesh_incline_model([mu])
        _, velocities, _ = _run_mesh_incline(model, 2.0, dt, iterations=32)
        speed = velocities[:, 0, :3] @ down_slope
        t = dt * np.arange(1, len(speed) + 1)
        window = t > 0.5
        accel = np.polyfit(t[window], speed[window], 1)[0]
        theta = np.radians(15.0)
        expected = 9.81 * (np.sin(theta) - mu * np.cos(theta))
        self.assertAlmostEqual(accel, expected, delta=0.01 * expected)

    def test_anchors_hold_near_the_cone_on_a_mesh_incline(self):
        """Hold boxes that need 95 to 99% of their Coulomb budget on a mesh incline, within bounded creep.

        At 8 and 12 iterations and 240 Hz the boxes hold and carry their anchors. A coarser step can release a
        near-cone anchor during the landing; the accepted creep there is bounded.
        """
        demands = (0.95, 0.97, 0.99)
        model, down_slope = _mesh_incline_model([np.tan(np.radians(15.0)) / demand for demand in demands])
        # (iterations, rate [Hz], measured window after 0.5 s [s], creep bound [m])
        for iterations, rate, window, bound in (
            (8, 240, 0.5, 1.0e-5),
            (12, 240, 0.5, 1.0e-5),
            (8, 120, 1.0, 6.0e-4),
        ):
            dt = 1.0 / rate
            poses, _, solver = _run_mesh_incline(model, 0.5 + window, dt, iterations)
            creep = (poses[-1, :, :3] - poses[round(0.5 / dt) - 1, :, :3]) @ down_slope
            for demand, distance in zip(demands, creep, strict=True):
                with self.subTest(iterations=iterations, rate=rate, demand=demand):
                    self.assertLess(abs(distance), bound)
            if bound > 1.0e-5:
                continue
            anchors = solver._friction_patches.view.weight.numpy() > 0.0
            boxes = solver._friction_patches.current.body_a.numpy()
            sources = solver._friction_patches.current.source.numpy()
            valid = solver._friction_patches.current.valid.numpy()
            for box, demand in enumerate(demands):
                with self.subTest(iterations=iterations, rate=rate, demand=demand):
                    held = anchors & (boxes == box)
                    self.assertTrue(held.any())
                    self.assertTrue((sources[held] >= 0).all())
                    self.assertTrue((valid[held] != 0).all())

    def test_row_builders_store_anchor_separation_per_route(self):
        """Store raw separation in dense rows and gain-scaled separation in free-body rows."""
        beta = 0.3

        def check(model, solver_kwargs, steps=120):
            solver = newton.solvers.SolverSteel(model, friction_anchor_beta=beta, **solver_kwargs)
            self.assertEqual(solver.friction_anchor_beta, beta)
            pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=256, broad_phase="nxn", contact_matching="latest"
            )
            contacts = pipeline.contacts()
            s0, s1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
            for _ in range(steps):
                pipeline.collide(s0, contacts)
                s0.clear_forces()
                solver.step(s0, s1, control, contacts, 0.005)
                s0, s1 = s1, s0
            n = int(contacts.rigid_contact_count.numpy()[0])
            self.assertGreater(n, 0)
            fa = solver._friction_patches.view.phi.numpy()[:n]
            slot = solver._contact_slot.numpy()[:n]
            path = solver._contact_path.numpy()[:n]
            checked = {0: 0, 1: 0}
            for c in range(n):
                if slot[c] < 0 or path[c] < 0:
                    continue
                if path[c] == 0:
                    rt, ph = solver._row_type.numpy()[0], solver._phi.numpy()[0]
                    if rt[slot[c] + 1] != PGS_CONSTRAINT_TYPE_FRICTION:
                        continue
                    np.testing.assert_allclose(ph[slot[c] + 1 : slot[c] + 3], fa[c], rtol=1.0e-6, atol=1.0e-9)
                else:
                    ph, rt = solver._mf_phi.numpy()[0], solver._mf_row_type.numpy()[0]
                    if rt[slot[c] + 1] != PGS_CONSTRAINT_TYPE_FRICTION:
                        continue
                    np.testing.assert_allclose(ph[slot[c] + 1 : slot[c] + 3], beta * fa[c], rtol=1.0e-5, atol=1.0e-9)
                checked[int(path[c])] += 1
            return checked

        # Dense rows: articulated jaws against a free box.
        model, _, _ = _build_v_jaws(5.0)
        self.assertGreater(check(model, _SQUEEZE_SOLVER)[0], 0)
        # Free-body rows: a free box resting on a static slab.
        model, _, _ = _build_incline(0.0, 0.5)
        self.assertGreater(check(model, {"iterations": 16, "baumgarte": 0.05})[1], 0)

    def test_graph_capture_replays(self):
        """Capture and replay two steps with device-side anchor history under a CUDA graph."""
        model, jaws, box = _build_v_jaws(5.0)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.05, **_SQUEEZE_SOLVER)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn", contact_matching="latest")
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, s0)

        def step():
            nonlocal s0, s1
            pipeline.collide(s0, contacts)
            s0.clear_forces()
            solver.step(s0, s1, control, contacts, 0.005)
            s0, s1 = s1, s0

        for _ in range(4):
            step()
        with wp.ScopedCapture(device=model.device) as capture:
            step()
            step()
        for _ in range(200):
            wp.capture_launch(capture.graph)
        bq = s0.body_q.numpy()
        self.assertTrue(np.all(np.isfinite(bq)))
        self.assertLess(abs(bq[box][2] - bq[jaws[0]][2]), 0.01)

    def test_compact_history_matches_the_full_frame(self):
        """Carry the anchor history as a packed table of live locations without changing the solve."""
        steps = int(1.5 / 0.005)
        drift_full, solver_full, state_full = _run_squeeze(5.0, steps, friction_anchor_beta=0.05)
        drift_compact, solver_compact, state_compact = _run_squeeze(
            5.0, steps, friction_anchor_beta=0.05, friction_history_compact=True
        )
        np.testing.assert_array_equal(state_compact.body_q.numpy(), state_full.body_q.numpy())
        self.assertEqual(drift_compact, drift_full)
        self.assertEqual(solver_full.friction_history_status(), {})
        status = solver_compact.friction_history_status()
        pool = solver_compact._friction_patches.capacity
        self.assertEqual(status["friction_history_max"], pool)
        self.assertGreater(status["friction_history_high_water"], 0)
        self.assertEqual(status["friction_history_dropped"], 0)
        # The packed table has one key per record; the mirrored frame keeps the sort's second key half.
        self.assertEqual(solver_compact._friction_patches.previous.keys.shape[0], pool)
        self.assertEqual(solver_full._friction_patches.previous.keys.shape[0], 2 * pool)

    def test_compact_history_budget_counts_dropped_records(self):
        """A table smaller than the live friction locations drops the excess, counted, never silently."""
        steps = int(1.0 / 0.005)
        _drift, solver, state = _run_squeeze(
            5.0, steps, friction_anchor_beta=0.05, friction_history_compact=True, friction_locations_max=1
        )
        self.assertTrue(np.all(np.isfinite(state.body_q.numpy())))
        status = solver.friction_history_status()
        self.assertEqual(status["friction_history_max"], 1)
        self.assertGreater(status["friction_history_high_water"], 1)
        self.assertGreater(status["friction_history_dropped"], 0)
        model, _jaws, _box = _build_v_jaws(5.0)
        with self.assertRaises(ValueError):
            newton.solvers.SolverSteel(model, **_SQUEEZE_SOLVER, friction_anchor_beta=0.05, friction_locations_max=4)
        model.rigid_contact_max = 256
        with self.assertRaises(ValueError):
            newton.solvers.SolverSteel(
                model,
                **_SQUEEZE_SOLVER,
                friction_anchor_beta=0.05,
                friction_history_compact=True,
                friction_locations_max=0,
            )

    def test_compact_history_graph_capture_replays(self):
        """Replay the packed history store (flags, scan, compact store) under a CUDA graph with pose parity."""

        def captured_run(compact):
            model, jaws, box = _build_v_jaws(5.0)
            solver = newton.solvers.SolverSteel(
                model, friction_anchor_beta=0.05, friction_history_compact=compact, **_SQUEEZE_SOLVER
            )
            pipeline = newton.CollisionPipeline(
                model, rigid_contact_max=256, broad_phase="nxn", contact_matching="latest"
            )
            contacts = pipeline.contacts()
            s0, s1 = model.state(), model.state()
            control = model.control()
            newton.eval_fk(model, model.joint_q, model.joint_qd, s0)

            def step():
                nonlocal s0, s1
                pipeline.collide(s0, contacts)
                s0.clear_forces()
                solver.step(s0, s1, control, contacts, 0.005)
                s0, s1 = s1, s0

            for _ in range(4):
                step()
            with wp.ScopedCapture(device=model.device) as capture:
                step()
                step()
            for _ in range(200):
                wp.capture_launch(capture.graph)
            return s0.body_q.numpy(), solver, jaws, box

        mirrored, _, _, _ = captured_run(False)
        packed, solver, jaws, box = captured_run(True)
        self.assertTrue(np.all(np.isfinite(packed)))
        self.assertLess(abs(packed[box][2] - packed[jaws[0]][2]), 0.01)
        self.assertEqual(solver.friction_history_status()["friction_history_dropped"], 0)
        np.testing.assert_array_equal(packed, mirrored)

    def test_compact_history_geometry_invalidation_follows_the_table(self):
        """Retire packed records whose supporting shape changed, as the mirrored frame does."""
        counts = {}
        for compact in (False, True):
            _drift, solver, _state = _run_squeeze(
                5.0, int(0.8 / 0.005), friction_anchor_beta=0.05, friction_history_compact=compact
            )
            patches = solver._friction_patches
            before = int(patches.previous.valid.numpy().sum())
            self.assertGreater(before, 0)
            # Move the box's collision shape: every carried record touches the box, so all retire.
            model = solver.model
            transforms = model.shape_transform.numpy()
            transforms[-1][0] += 0.01
            model.shape_transform.assign(transforms)
            patches.update_geometry(model)
            counts[compact] = (before, int(patches.previous.valid.numpy().sum()))
        self.assertEqual(counts[True][1], 0)
        self.assertEqual(counts[False][1], 0)
        self.assertEqual(counts[True][0], counts[False][0])


def _position_rhs(family: str, *, phi, baumgarte, friction_anchor_beta, dt, device):
    """Position-solve RHS of one world with rows ``[CONTACT, FRICTION, FRICTION]``.

    ``phi`` holds what the row builders store: raw separation for dense rows, and
    gain-premultiplied separation for free-body rows.
    """
    count = wp.array([3], dtype=wp.int32, device=device)
    row_type = wp.array(
        [[PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]],
        dtype=wp.int32,
        device=device,
    )
    phi_arr = wp.array([list(phi)], dtype=wp.float32, device=device)

    def zeros3():
        return wp.zeros((1, 3), dtype=wp.float32, device=device)

    def zero_jacobian():
        return wp.zeros((1, 3, 6), dtype=wp.float32, device=device)

    neg1 = wp.full((1, 3), -1, dtype=wp.int32, device=device)
    rhs = zeros3()
    if family == "dense":
        wp.launch(
            prepare_world_dense_rows,
            dim=3,
            inputs=[
                count,
                3,
                phi_arr,
                row_type,
                zeros3(),
                wp.full((1, 3), wp.inf, dtype=wp.float32, device=device),
                0.0,
                baumgarte,
                friction_anchor_beta,
                1.0,
                1.0,
                dt,
                0,
            ],
            outputs=[zeros3(), rhs, zeros3(), zeros3()],
            device=device,
        )
    else:
        wp.launch(
            compute_mf_effective_mass_and_rhs,
            dim=3,
            inputs=[
                count,
                neg1,
                neg1,
                zero_jacobian(),
                zero_jacobian(),
                wp.zeros((1,), dtype=wp.spatial_matrix, device=device),
                phi_arr,
                row_type,
                zeros3(),
                zeros3(),
                0,
                wp.array([-1], dtype=wp.int32, device=device),
                wp.array([0], dtype=wp.int32, device=device),
                wp.zeros((1,), dtype=wp.float32, device=device),
                wp.full((1, 3), wp.inf, dtype=wp.float32, device=device),
                1.0e-6,
                baumgarte,
                1.0,
                dt,
                1.0,
                3,
            ],
            outputs=[zeros3(), zero_jacobian(), zero_jacobian(), rhs, zeros3()],
            device=device,
        )
    return rhs.numpy()[0], count, row_type, phi_arr


def _build_two_world_free_model(device):
    template = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = template.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    joint = template.add_joint_free(parent=-1, child=body)
    template.add_articulation([joint])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(template, 2)
    return builder.finalize(device=device)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchorKernels(unittest.TestCase):
    """Kernel-level checks of the anchor bookkeeping."""

    def test_rhs_bias_matches_on_every_row_family_and_vanishes_in_velocity_pass(self):
        """Apply equal positional bias on all row families and drop it in velocity-only passes."""
        device = "cuda:0"
        baumgarte, fa_beta, dt = 0.05, 0.3, 0.005
        phi_n, e0, e1 = -2.0e-3, 1.0e-4, -2.5e-4
        expect_pos = np.array([baumgarte * phi_n / dt, fa_beta * e0 / dt, fa_beta * e1 / dt], dtype=np.float32)
        dense, count, row_type, phi_dense = _position_rhs(
            "dense", phi=[phi_n, e0, e1], baumgarte=baumgarte, friction_anchor_beta=fa_beta, dt=dt, device=device
        )
        np.testing.assert_allclose(dense, expect_pos, rtol=1.0e-5)
        free, _, _, phi_free = _position_rhs(
            "free",
            phi=[phi_n, fa_beta * e0, fa_beta * e1],
            baumgarte=baumgarte,
            friction_anchor_beta=fa_beta,
            dt=dt,
            device=device,
        )
        np.testing.assert_allclose(free, expect_pos, rtol=1.0e-5)

        # The velocity-only iterations drop every position bias, including the anchors'.
        zeros3 = wp.zeros((1, 3), dtype=wp.float32, device=device)
        velocity = wp.zeros((1,), dtype=wp.float32, device=device)
        rhs = wp.zeros((1, 3), dtype=wp.float32, device=device)
        wp.launch(
            compute_world_contact_velocity_bias,
            dim=3,
            inputs=[
                count,
                3,
                wp.zeros((1,), dtype=wp.int32, device=device),
                phi_dense,
                row_type,
                zeros3,
                zeros3,
                velocity,
                velocity,
                wp.zeros((1, 1), dtype=wp.int32, device=device),
                wp.zeros((1, 3, 1), dtype=wp.float32, device=device),
                dt,
            ],
            outputs=[rhs],
            device=device,
        )
        np.testing.assert_allclose(rhs.numpy()[0], 0.0, atol=1.0e-9)
        neg1 = wp.full((1, 3), -1, dtype=wp.int32, device=device)
        rhs.fill_(1.0)
        wp.launch(
            compute_mf_velocity_rhs,
            dim=3,
            inputs=[
                count,
                neg1,
                neg1,
                wp.zeros((1, 3, 6), dtype=wp.float32, device=device),
                wp.zeros((1, 3, 6), dtype=wp.float32, device=device),
                wp.zeros((1, 1), dtype=wp.int32, device=device),
                phi_free,
                row_type,
                zeros3,
                zeros3,
                0,
                dt,
                velocity,
                velocity,
                3,
            ],
            outputs=[rhs],
            device=device,
        )
        np.testing.assert_allclose(rhs.numpy()[0], 0.0, atol=1.0e-9)

    def test_reset_clears_anchor_history_full_and_masked(self):
        """Drop carried anchors of selected worlds on reset, including without warm starting."""
        device = "cuda:0"
        model = _build_two_world_free_model(device)
        solver = newton.solvers.SolverSteel(
            model,
            friction_anchor_beta=0.2,
            articulation_constraint_max=4,
            free_body_constraint_max=4,
        )
        self.assertFalse(solver.contact_warmstart)
        previous = solver._friction_patches.previous
        n = previous.valid.shape[0]
        body_world = model.body_world.numpy()
        bodies = np.arange(n, dtype=np.int32) % model.body_count
        worlds = body_world[bodies]
        previous.body_a.assign(bodies)
        previous.body_b.fill_(-1)
        for mask, expect_cleared in (
            (None, (True, True)),
            ((True, False, False), (True, False)),
            ((False, True, False), (False, True)),
            ((False, False, True), (False, False)),
        ):
            previous.valid.fill_(1)
            wm = None if mask is None else wp.array(mask, dtype=wp.bool, device=device)
            solver.reset(model.state(), wm)
            valid = previous.valid.numpy()
            for world, cleared in enumerate(expect_cleared):
                sel = valid[worlds == world]
                np.testing.assert_array_equal(sel, 0 if cleared else 1, err_msg=f"mask={mask} world={world}")


def _slide(
    device, beta, mesh, angle, articulated=False, *, locked_tangent=False, response="immediate", mode="fixed_normal"
):
    """Slide a symmetric, explicitly massed box under a force above the friction limit.

    Returns the final planar velocity, the push direction and the capacity status.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, gap=0.0, restitution=0.0)
    builder.add_shape_box(-1, hx=2.0, hy=2.0, hz=0.05, xform=wp.transform((0, 0, -0.05)), cfg=cfg)
    inertia = np.diag([(0.2**2 + 0.05**2) / 12] * 2 + [2 * 0.2**2 / 12]).astype(np.float32)
    add_body = builder.add_link if articulated else builder.add_body
    body = add_body(xform=wp.transform((0, 0, 0.025)), mass=1.0, inertia=wp.mat33(inertia), lock_inertia=True)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=body,
            parent_xform=wp.transform((0, 0, 0.025)),
            linear_axes=[
                newton.ModelBuilder.JointDofConfig(axis=axis)
                for axis in ((newton.Axis.X, newton.Axis.Z) if locked_tangent else newton.Axis)
            ],
        )
        builder.add_articulation([joint])
    if mesh:
        builder.add_shape_mesh(body, mesh=newton.Mesh.create_box(0.1, 0.1, 0.025), cfg=cfg)
    else:
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.025, cfg=cfg)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(
        model,
        friction_anchor_beta=beta,
        iterations=64,
        cfm=0.0 if locked_tangent else 1.0e-6,
        free_body_constraint_max=128,
        articulation_constraint_max=32,
        **_response_options(response),
        friction_mode=mode,
    )
    solver._rigid_body_angular_damping.zero_()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=128, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state, next_state = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    direction = np.array([np.cos(angle), np.sin(angle)])
    force = np.zeros((1, 6), dtype=np.float32)
    force[0, :2] = direction * 1.2 * 0.3 * 9.81
    hz = 240
    for step in range(hz // 5 + hz // 2):
        state.clear_forces()
        if step >= hz // 5:
            state.body_f.assign(force)
        pipeline.collide(state, contacts)
        solver.step(state, next_state, control, contacts, 1.0 / hz)
        state, next_state = next_state, state
    return state.body_qd.numpy()[0, :2], direction, solver.constraint_overflow.numpy()


def test_articulated_sliding_direction(test, device):
    """Preserve the sliding direction of an articulated box on the dense rows."""
    velocity, direction, overflow = _slide(device, 0.2, False, np.pi / 4, articulated=True)
    np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
    test.assertFalse(overflow.any())


def test_locked_tangent_preserves_other_friction_direction(test, device):
    """Retain friction along a slider when its first tangent has zero response."""
    for beta in (0.0, 0.2):
        with test.subTest(beta=beta):
            velocity, direction, overflow = _slide(device, beta, False, 0.0, articulated=True, locked_tangent=True)
            np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
            test.assertFalse(overflow.any())


def _solve_contact_block(device, tangent_mass, rhs, initial, capacity=32):
    """Sweep one contact's normal and two tangent rows once through the fused matrix-free kernel.

    The world has three DOFs whose rows are the unit Jacobians ``J = I`` with responses
    ``Y = M`` (``M[0, 0] = 1``, tangent block ``tangent_mass``), so the rows see the
    Delassus matrix ``M``. The starting velocity ``M @ initial`` is consistent with the
    initial impulses, as after a warm start.
    """
    matrix = np.eye(3, dtype=np.float32)
    matrix[1:3, 1:3] = tangent_mass
    J = np.zeros((1, capacity, 3), dtype=np.float32)
    Y = np.zeros((1, capacity, 3), dtype=np.float32)
    J[0, :3] = np.eye(3)
    Y[0, :3] = matrix
    row_type = np.full((1, capacity), -1, dtype=np.int32)
    row_type[0, :3] = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    parents = np.full((1, capacity), -1, dtype=np.int32)
    parents[0, 1:3] = 0
    rhs_rows = np.zeros((1, capacity), dtype=np.float32)
    rhs_rows[0, :3] = rhs
    diag = np.zeros((1, capacity), dtype=np.float32)
    diag[0, :3] = np.diag(matrix)
    impulses_np = np.zeros((1, capacity), dtype=np.float32)
    impulses_np[0, :3] = initial
    impulses = wp.array(impulses_np, dtype=float, device=device)
    v_out = wp.array((matrix @ np.asarray(initial, dtype=np.float32)).astype(np.float32), dtype=float, device=device)
    kernel = _get_pgs_solve_mf_gs_kernel(
        capacity, 1, 3, wp.get_device(device).arch, has_dense_velocity_limit_rows=False, shared_metadata=True
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            None,  # No global torsion lists.
            wp.array([3], dtype=int, device=device),
            wp.array([[0, 1, 2]], dtype=int, device=device),
            wp.array(rhs_rows, dtype=float, device=device),
            wp.array(diag, dtype=float, device=device),
            impulses,
            wp.array(J, dtype=float, device=device),
            wp.array(Y, dtype=float, device=device),
            wp.array(row_type, dtype=int, device=device),
            wp.array(parents, dtype=int, device=device),
            wp.full((1, capacity), 0.3, dtype=float, device=device),
            # Drive-row parameters: no drive rows.
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(5)),
            # Velocity-limit slot tables: no velocity-limit rows.
            wp.full((2,), -1, dtype=int, device=device),
            wp.zeros((2,), dtype=float, device=device),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1, 4), dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            # Compliance coefficients: no compliant rows.
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            None,  # No momentum scratch.
            None,  # No split-sweep velocity history.
            None,  # No per-world symmetric momentum flags.
            1,
            1.0,
            0,
            0,
            0,
            0,
            0,
        ],
        outputs=[v_out],
        block_dim=32,
        device=device,
    )
    return impulses.numpy()[0, :3]


def test_unequal_tangent_masses(test, device):
    """Solve sticking and sliding blocks with rotated, unequal tangent masses in one sweep."""
    for angle, small_eigenvalue in (
        (0.0, 1.0),
        (0.37, 1.0),
        (1.1, 1.0),
        (0.37, 0.0),
        (0.0, 0.0),
        (0.0, 1.0e-4),
        (0.0, 1.0e-6),
        (0.0, 1.0e-8),
    ):
        for regime in ("sticking", "sliding", "fixed", "weak_sliding", "sliding_fixed"):
            if regime == "weak_sliding" and small_eigenvalue == 0.0:
                continue
            sliding = regime in ("sliding", "weak_sliding", "sliding_fixed")
            with test.subTest(angle=angle, small_eigenvalue=small_eigenvalue, regime=regime):
                rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
                tangent_mass = (rotation @ np.diag([small_eigenvalue, 7.0]) @ rotation.T).astype(np.float32)
                direction = np.array([0.6, 0.8])
                expected = -(0.3 if sliding else 0.1) * direction
                if regime == "fixed":
                    expected = np.array([0.125, 0.0])
                velocity = 2.0 * direction if sliding else np.zeros(2)
                if regime == "weak_sliding":
                    # A tiny positive KKT multiplier still requires a boundary impulse.
                    velocity = small_eigenvalue * direction
                rhs = np.array([-1.0, *(velocity - tangent_mass @ expected)], dtype=np.float32)
                initial = np.zeros(3, dtype=np.float32)
                if regime in ("fixed", "sliding_fixed"):
                    # The installed velocity M @ initial carries these impulses.
                    initial[:] = [1.0, *expected]
                if regime == "fixed":
                    # Power-of-two impulses make the row residual exactly zero.
                    rhs[1:3] = -(tangent_mass @ expected)
                actual = _solve_contact_block(device, tangent_mass, rhs, initial)
                if regime in ("fixed", "sliding_fixed"):
                    np.testing.assert_allclose(actual, initial, rtol=0.0, atol=1.0e-6)
                elif small_eigenvalue == 0.0 and not sliding:
                    # A singular sticking block has multiple impulse solutions.
                    np.testing.assert_allclose(tangent_mass @ actual[1:] + rhs[1:3], 0.0, atol=1.0e-6)
                    test.assertLessEqual(float(np.linalg.norm(actual[1:])), 0.300001)
                else:
                    np.testing.assert_allclose(actual, [1.0, *expected], atol=1.0e-6)


def test_sliding_direction(test, device):
    """Oppose sliding in every direction for analytic and mesh boxes, with and without patches."""
    for beta in (0.0, 0.2):
        for mesh in (False, True):
            for angle in (0.0, np.pi / 6, np.pi / 4, 2 * np.pi / 3):
                with test.subTest(beta=beta, mesh=mesh, angle=angle):
                    velocity, direction, overflow = _slide(device, beta, mesh, angle)
                    np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
                    test.assertFalse(overflow.any())


class TestSteelFrictionDirection(unittest.TestCase):
    pass


devices = get_cuda_test_devices()


for _fn in (
    test_articulated_sliding_direction,
    test_locked_tangent_preserves_other_friction_direction,
    test_unequal_tangent_masses,
    test_sliding_direction,
):
    add_function_test(TestSteelFrictionDirection, _fn.__name__, _fn, devices=devices)


MODES = ("fixed_normal", "bisection", "bisection_desaxce", "coulomb_newton")


DT = 1.0 / 240.0


G = 9.81


def _box_on_slope(device, slope_angle, mu, articulated, half_extents=(0.1, 0.1, 0.1), rotating=False):
    """A box on the ground under gravity tilted by ``slope_angle``, free or on a D6 joint.

    The D6 joint has three prismatic axes, and three revolute axes as well when ``rotating``.
    """
    builder = newton.ModelBuilder(gravity=(G * np.sin(slope_angle), 0.0, -G * np.cos(slope_angle)))
    builder.default_shape_cfg.mu = mu
    hx, hy, hz = half_extents
    xform = wp.transform(wp.vec3(0.0, 0.0, hz), wp.quat_identity())
    if articulated:
        link = builder.add_link(xform=xform)
        builder.add_shape_box(link, hx=hx, hy=hy, hz=hz)
        axis = newton.ModelBuilder.JointDofConfig
        axes = [axis(axis=newton.Axis.X), axis(axis=newton.Axis.Y), axis(axis=newton.Axis.Z)]
        joint = builder.add_joint_d6(
            -1, link, linear_axes=axes, angular_axes=list(axes) if rotating else [], parent_xform=xform
        )
        builder.add_articulation([joint])
    else:
        body = builder.add_body(xform=xform)
        builder.add_shape_box(body, hx=hx, hy=hy, hz=hz)
    builder.add_ground_plane()
    return builder.finalize(device=device)


def _slide_friction_mode(device, mode, slope_angle, mu, articulated, steps=120):
    """Return the box's final body velocity and height."""
    model = _box_on_slope(device, slope_angle, mu, articulated)
    solver = SolverSteel(model, iterations=32, friction_mode=mode, friction_anchor_beta=0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    return state_0.body_qd.numpy()[0], float(state_0.body_q.numpy()[0, 2])


def test_every_mode_holds_inside_the_cone(test, device):
    """Hold a free and an articulated box at rest inside the friction cone in every mode."""
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                velocity, height = _slide_friction_mode(device, mode, slope_angle=0.3, mu=0.5, articulated=articulated)
                test.assertLess(float(np.abs(velocity).max()), 1.0e-3)
                test.assertAlmostEqual(height, 0.1, delta=1.0e-3)


def test_coupled_modes_hold_near_the_cone_boundary(test, device):
    """Hold a slab at 97% of its friction limit, free and on a six-axis D6 joint.

    A contact off the center of mass has an anisotropic tangent block; each bisection probe must minimize the
    tangent quadratic on the friction disk, since scaling the sticking impulse onto it lets the slab slide away.
    """
    mu, ratio, steps = 0.5, 0.97, 240
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                model = _box_on_slope(
                    device, math.atan(ratio * mu), mu, articulated, half_extents=(0.12, 0.08, 0.06), rotating=True
                )
                solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
                pipeline = newton.CollisionPipeline(model)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                start = state_0.body_q.numpy()[0, :3].copy()
                control = model.control()
                for _ in range(steps):
                    pipeline.collide(state_0, contacts)
                    solver.step(state_0, state_1, control, contacts, DT)
                    state_0, state_1 = state_1, state_0
                slip = float(np.linalg.norm(state_0.body_q.numpy()[0, :3] - start))
                test.assertLess(slip, 1.0e-3)


def test_sliding_follows_each_modes_coulomb_update(test, device):
    """Slide outside the friction cone at ``g (sin a - mu cos a)``, the exact sliding acceleration, in every mode.

    The de Saxce bias also lifts a sliding free body off the ground.
    """
    slope_angle, mu, steps = 0.6, 0.3, 120
    expected = G * (np.sin(slope_angle) - mu * np.cos(slope_angle)) * steps * DT
    results = {}
    for articulated in (False, True):
        for mode in MODES:
            results[(articulated, mode)] = _slide_friction_mode(device, mode, slope_angle, mu, articulated, steps)
    for articulated in (False, True):
        for mode in MODES:
            with test.subTest(articulated=articulated, mode=mode):
                velocity, height = results[(articulated, mode)]
                test.assertAlmostEqual(float(velocity[0]), expected, delta=0.005 * expected)
                if articulated or mode != "bisection_desaxce":
                    test.assertAlmostEqual(height, 0.1, delta=1.0e-3)
    for mode, tolerance in (("bisection", 1.0e-5), ("bisection_desaxce", 1.2e-3)):
        velocity, _ = results[(False, mode)]
        test.assertGreater(float(velocity[0]), 0.0)
        test.assertAlmostEqual(float(velocity[0]), expected, delta=tolerance)
    # The de Saxce bias raises the normal target velocity of a sliding free-body contact.
    test.assertAlmostEqual(results[(False, "bisection")][1], 0.1, delta=1.0e-4)
    test.assertGreater(results[(False, "bisection_desaxce")][1], 0.1 + 1.0e-3)
    test.assertGreater(float(results[(False, "bisection_desaxce")][0][2]), 1.0e-3)


def test_modes_select_distinct_kernels(test, device):
    """Build one matrix-free kernel per friction mode and use fixed_normal by default."""
    model = _box_on_slope(device, 0.3, 0.5, articulated=False)
    kernels = {
        mode: SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)._pgs_solve_mf_gs_kernel for mode in MODES
    }
    for mode, kernel in kernels.items():
        test.assertEqual(kernel.key.endswith(mode), mode != "fixed_normal", kernel.key)
    test.assertEqual(len(set(kernels.values())), len(MODES))
    test.assertIs(SolverSteel(model, friction_anchor_beta=0.0)._pgs_solve_mf_gs_kernel, kernels["fixed_normal"])


def test_unsupported_combinations_raise(test, device):
    """Reject the options the non-default modes do not implement."""
    model = _box_on_slope(device, 0.3, 0.5, articulated=True)
    with test.assertRaisesRegex(ValueError, "friction_mode"):
        SolverSteel(model, friction_mode="bad")
    for mode in MODES[1:]:
        with test.subTest(mode=mode):
            # An omitted friction_anchor_beta selects point friction, with a warning.
            with test.assertWarnsRegex(newton.NewtonWarning, "point friction"):
                solver = SolverSteel(model, friction_mode=mode)
            test.assertEqual(solver.friction_anchor_beta, 0.0)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.2)
            set_torsion_radius(model, 0.01)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
            set_torsion_radius(model, 0.0)
            with test.assertRaisesRegex(ValueError, "friction_mode"):
                SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, contact_compliance=True)
            with test.assertRaisesRegex(NotImplementedError, "friction_mode"):
                SolverSteel(model, friction_mode=mode, articulated_contact_response="propagation")
            if mode != "coulomb_newton":
                with test.assertRaisesRegex(ValueError, "contact_warmstart"):
                    SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, contact_warmstart=True)


def test_sparse_factors_require_the_current_mode(test, device):
    """Select sparse mass factors only for the default friction update."""
    builder = newton.ModelBuilder()
    root = builder.add_link()
    builder.add_shape_box(root, hx=0.1, hy=0.1, hz=0.1)
    joints = [builder.add_joint_revolute(-1, root, axis=newton.Axis.Z)]
    for side in (-1.0, 1.0):
        leg = builder.add_link()
        builder.add_shape_box(leg, hx=0.05, hy=0.05, hz=0.05)
        joints.append(
            builder.add_joint_revolute(
                root, leg, axis=newton.Axis.Y, parent_xform=wp.transform(wp.vec3(side * 0.2, 0, 0), wp.quat_identity())
            )
        )
    builder.add_articulation(joints)
    model = builder.finalize(device=device)
    test.assertTrue(SolverSteel(model, friction_anchor_beta=0.0)._sparse_mass_matrix_active)
    for mode in MODES[1:]:
        with test.subTest(mode=mode):
            solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0)
            test.assertFalse(solver._sparse_mass_matrix_active)


# Coulomb Newton blocks whose finite root search ends below zero load; each exact root is a small positive
# normal impulse. Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_ZERO_LOAD_BLOCKS = {
    # Accepted by the tolerance test; the exact normal impulse is 4.3e-7.
    "accepted": (
        *(-1.7825292e-06, -2.6880344e-04, -4.4534505e-04),
        *(1.0999996, 3.4405608, 4.0508217, 26.797076, 23.640803, 28.558773),
        0.58055231,
    ),
    # Fast sliding against a tiny approach: the root lies past the bracket; the exact normal impulse is 6.7e-11.
    "unbracketed": (-1.0e-10, -1.0, 0.0, 1.0, 0.5, 0.0, 1.0, 0.0, 1.0, 1.0),
}


_COLORED_BLOCK_SOLVE = """
    const float* b = block.data;
    float n, t1, t2;
    contact_block_solve(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], 0.0f, b[9], b[10], b[11], b[12], n, t1, t2);
    out.data[0] = n;
    out.data[1] = t1;
    out.data[2] = t2;
#endif
"""


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n" + FRICTION_PAIR_CUDA + coupled_contact_cuda("coulomb_newton") + _COLORED_BLOCK_SOLVE
)
def _coulomb_newton_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n" + FRICTION_PAIR_CUDA + coupled_contact_cuda("bisection") + _COLORED_BLOCK_SOLVE
)
def _bisection_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.func_native(
    "#if defined(__CUDA_ARCH__)\n"
    + FRICTION_PAIR_CUDA
    + coupled_contact_cuda("bisection_desaxce")
    + _COLORED_BLOCK_SOLVE
)
def _bisection_desaxce_block_native(block: wp.array[float], out: wp.array[float]): ...


@wp.kernel
def _coulomb_newton_block_kernel(block: wp.array[float], out: wp.array[float]):
    _coulomb_newton_block_native(block, out)


@wp.kernel
def _bisection_block_kernel(block: wp.array[float], out: wp.array[float]):
    _bisection_block_native(block, out)


@wp.kernel
def _bisection_desaxce_block_kernel(block: wp.array[float], out: wp.array[float]):
    _bisection_desaxce_block_native(block, out)


_COLORED_BLOCK_KERNELS = {
    "coulomb_newton": _coulomb_newton_block_kernel,
    "bisection": _bisection_block_kernel,
    "bisection_desaxce": _bisection_desaxce_block_kernel,
}


def _colored_block(device, block, friction_mode="coulomb_newton"):
    """Solve one block with the colored sweep's ``contact_block_solve``; omitted old impulses are zero."""
    out = wp.zeros(3, dtype=float, device=device)
    padded = np.zeros(13, dtype=np.float32)
    padded[: len(block)] = block
    wp.launch(
        _COLORED_BLOCK_KERNELS[friction_mode],
        dim=1,
        inputs=[wp.array(padded, dtype=float, device=device), out],
        device=device,
    )
    return out.numpy()


def _mf_block(device, block, friction_mode="coulomb_newton"):
    """Solve one free-body contact block with the matrix-free kernel's coupled update; omitted old impulses are zero.

    Unit Jacobians ``J = e_i`` with responses ``M^-1 J^T = G e_i`` give the rows the Delassus block ``G``, and the
    body's velocity is ``u``. The contact row has no diagonal, so only the coupled update moves it.
    """
    u, (g_nn, g_nt1, g_nt2, g_11, g_12, g_22), mu = block[:3], block[3:9], block[9]
    delassus = np.array([[g_nn, g_nt1, g_nt2], [g_nt1, g_11, g_12], [g_nt2, g_12, g_22]], dtype=np.float32)
    J = np.zeros((1, 4, 6), dtype=np.float32)
    J[0, :3, :3] = np.eye(3)
    response = np.zeros((1, 4, 6), dtype=np.float32)
    response[0, :3, :3] = delassus
    meta = np.zeros((1, 4, 4), dtype=np.int32)
    meta[0, :3, 0] = 0xFFFF  # dof_a 0, no body b
    meta[0, :3, 1] = np.array([0.0, 1.0, 1.0], dtype=np.float32).view(np.int32)
    row_types = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    meta[0, :3, 3] = np.array(row_types, dtype=np.int64) | (
        np.array([-1, 0, 0], dtype=np.int64) << MF_META_ROW_TYPE_BITS
    )
    old = np.zeros(4, dtype=np.float32)
    old[: len(block) - 10] = block[10:13]
    impulses = wp.array([old], dtype=float, device=device)
    velocity = np.zeros(6, dtype=np.float32)
    velocity[:3] = u
    kernel = _get_pgs_solve_mf_gs_kernel(
        1,
        4,
        6,
        wp.get_device(device).arch,
        has_dense_velocity_limit_rows=False,
        shared_metadata=True,
        friction_mode=friction_mode,
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            None,  # No global torsion lists.
            wp.zeros((1,), dtype=int, device=device),
            wp.array([np.arange(6)], dtype=int, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(3)),
            *(wp.zeros((1, 1, 6), dtype=float, device=device) for _ in range(2)),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(6)),
            wp.full((2,), -1, dtype=int, device=device),
            wp.zeros((2,), dtype=float, device=device),
            wp.array([3], dtype=int, device=device),
            wp.array([3], dtype=int, device=device),
            wp.array(meta.reshape(1, 16), dtype=int, device=device),
            impulses,
            wp.array(J, dtype=float, device=device),
            wp.zeros((1, 4, 6), dtype=float, device=device),
            wp.array(response, dtype=float, device=device),
            wp.zeros((1, 4, 6), dtype=float, device=device),
            wp.full((1, 4), mu, dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.ones((1, 4), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 4), dtype=float, device=device),
            None,  # No momentum scratch.
            None,  # No split-sweep velocity history.
            None,  # No per-world symmetric momentum flags.
            1,
            1.0,
            0,
            0,
            0,
            0,
            0,
        ],
        outputs=[wp.array(velocity, dtype=float, device=device)],
        block_dim=32,
        device=device,
    )
    return impulses.numpy()[0, :3]


def test_coulomb_newton_normal_impulse_stays_nonnegative(test, device):
    """Keep the coupled Coulomb Newton normal impulse at or above zero where the root search ends below zero load."""
    for name, block in _ZERO_LOAD_BLOCKS.items():
        for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
            with test.subTest(block=name, route=route):
                normal, *tangent = solve(device, np.array(block, dtype=np.float32))
                test.assertGreaterEqual(normal, 0.0)
                test.assertLessEqual(float(np.linalg.norm(tangent)), block[9] * normal * (1.0 + 1.0e-6))


# Contact blocks whose sticking impulse leaves the friction disk along an anisotropic tangent block.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_SLIDING_BLOCKS = {
    "decoupled": (-0.5, 1.0, 0.3, 1.0, 0.0, 0.0, 1.0, 0.6, 0.5, 0.5),
    "coupled": (-0.5, 0.8, -0.4, 1.2, 0.3, -0.2, 0.9, -0.5, 0.6, 0.6),
}


def _disk_minimizer(tangent_block, velocity, radius):
    """Minimize ``0.5 x^T A x + velocity^T x`` over ``|x| <= radius`` in float64."""
    eigenvalues, basis = np.linalg.eigh(tangent_block)
    rotated = -basis.T @ velocity
    # A singular block skips the direct solve; the shifted search below also reaches its interior minimizer.
    if eigenvalues.min() > 0.0 and np.linalg.norm(rotated / eigenvalues) <= radius:
        return basis @ (rotated / eigenvalues)
    lo, hi = 0.0, np.linalg.norm(rotated) / radius
    for _ in range(200):
        alpha = 0.5 * (lo + hi)
        lo, hi = (alpha, hi) if np.linalg.norm(rotated / (eigenvalues + alpha)) > radius else (lo, alpha)
    return basis @ (rotated / (eigenvalues + hi))


def _bisection_reference(block, desaxce):
    """The normal impulse whose disk-minimizing tangent pair zeroes the normal velocity, in float64."""
    u_n, u_t, (g_nn, *g_nt), (g_11, g_12, g_22), mu = block[0], np.array(block[1:3]), block[3:6], block[6:9], block[9]
    g_nt, tangent_block = np.array(g_nt), np.array([[g_11, g_12], [g_12, g_22]])
    target = mu * np.linalg.norm(u_t) if desaxce else 0.0

    def solve(normal):
        tangent = _disk_minimizer(tangent_block, u_t + g_nt * normal, mu * normal)
        return u_n + g_nn * normal + g_nt @ tangent - target, tangent

    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if solve(mid)[0] < 0.0 else (lo, mid)
    return np.array([hi, *solve(hi)[1]])


def _first_load_reference(block, desaxce):
    """The frictionless load and its disk-minimizing tangent pair, which a jammed search without a root keeps."""
    u_n, u_t, (g_nn, *g_nt), (g_11, g_12, g_22), mu = block[0], np.array(block[1:3]), block[3:6], block[6:9], block[9]
    normal = ((mu * np.linalg.norm(u_t) if desaxce else 0.0) - u_n) / g_nn
    tangent = _disk_minimizer(np.array([[g_11, g_12], [g_12, g_22]]), u_t + np.array(g_nt) * normal, mu * normal)
    return np.array([normal, *tangent])


def test_bisection_solves_the_tangent_pair_on_the_disk(test, device):
    """Match the bisection modes' coupled update to the disk minimizer at the root normal impulse."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _SLIDING_BLOCKS.items():
            expected = _bisection_reference(block, mode == "bisection_desaxce")
            for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
                with test.subTest(mode=mode, block=name, route=route):
                    result = solve(device, np.array(block, dtype=np.float32), mode)
                    np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# An ill-conditioned block whose coupled sticking solution lies well inside the cone, reached from nonzero impulses.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu, old impulses (normal, tangent 1, tangent 2).
_ILL_CONDITIONED_STICKING_BLOCK = (
    *(25.8318977356, -25.1314468384, 32.4639778137),
    *(28.9735565186, -27.5162124634, 35.8052368164, 26.2391510010, -34.0760879517, 44.3519554138),
    1.08889448643,
    *(0.362457841635, -0.0915545076132, 0.380765765905),
)


def test_bisection_leaves_an_ill_conditioned_sticking_contact_at_rest(test, device):
    """Reach the sticking solution of an ill-conditioned block: the contact's velocity ends at zero."""
    block = np.array(_ILL_CONDITIONED_STICKING_BLOCK, dtype=np.float32)
    g_nn, g_nt1, g_nt2, g_11, g_12, g_22 = block[3:9].astype(np.float64)
    delassus = np.array([[g_nn, g_nt1, g_nt2], [g_nt1, g_11, g_12], [g_nt2, g_12, g_22]])
    for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
        with test.subTest(route=route):
            result = solve(device, block, "bisection").astype(np.float64)
            velocity = block[:3].astype(np.float64) + delassus @ (result - block[10:13].astype(np.float64))
            test.assertLess(float(np.abs(velocity).max()), 1.0e-3)


# Blocks whose tangent impulse cancels the normal one and sticks at every load, so no load zeroes u_n.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_JAMMED_BLOCKS = {
    "singular": (-0.5, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.2),
    "near_singular": (-0.5, 0.0, 0.0, 1.0000005, 1.0, 0.0, 1.0, 0.0, 1.0, 1.2),
    # Sticking pairs exactly on the cone, with a regular and a rank-one tangent block.
    "on_the_cone": (-1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0),
    "rank_one_on_the_cone": (-1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0),
    # A rank-one jam that also slips off its axis: the disk solve has no root at any load.
    "rank_one_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # The same jam slipping just slower than its limit: the residual tends to -1.85e-5 and never reaches zero.
    "rank_one_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # The residual tends to -1.04e-3 of the gap, below float32 rounding of its terms past 1e4 times the first load.
    "rank_one_slipping_near_its_limit": (-1.0, 0.0, 1.7303188, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # Near rank one, the second tangent eigenvalue bounds the off-axis impulse: the residual peaks below zero.
    "near_rank_one_slipping": (-0.001, 0.0, 0.001733, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-6, 2.0),
    # Regular near-singular blocks: the probe sticks again only at a load near 1e4 times the frictionless one.
    "stiff_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-5, 2.0),
    "stiffer_slipping_off_axis": (-1.0, 0.0, 0.1, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-4, 2.0),
    "stiff_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-5, 2.0),
    "stiffer_slipping_under_its_limit": (-0.001, 0.0, 0.0017, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0e-4, 2.0),
    # Exactly rank two: the first row is the sum of the others, so the Schur complement is zero, but float32
    # cofactors leave it slightly positive, and any root taken from it is false.
    "rank_two_sticking": (-1.0, -0.49995, -0.49995, 4712.0, 1548.0, 3164.0, 1275.0, 273.0, 2891.0, 4.0),
    "rank_two_sticking_b": (-1.0, -0.49995, -0.49995, 7973.0, 3543.0, 4430.0, 3726.0, -183.0, 4613.0, 4.0),
    "rank_two_sticking_c": (-1.0, -0.49995, -0.49995, 3325.0, 1123.0, 2202.0, 943.0, 180.0, 2022.0, 4.0),
}


def test_bisection_keeps_a_jammed_contact_near_the_frictionless_load(test, device):
    """Stop the bisection search at most at the frictionless load on a block that has no root."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _JAMMED_BLOCKS.items():
            for route, solve in (("colored", _colored_block), ("serial", _mf_block)):
                with test.subTest(mode=mode, block=name, route=route):
                    normal, *tangent = solve(device, np.array(block, dtype=np.float32), mode)
                    bias = block[9] * float(np.linalg.norm(block[1:3])) if mode == "bisection_desaxce" else 0.0
                    test.assertLessEqual(normal, (bias - block[0]) / block[3] * (1.0 + 1.0e-5))
                    test.assertLessEqual(float(np.linalg.norm(tangent)), block[9] * normal * (1.0 + 1.0e-6))


# The slipping jam with a positive normal complement s has a root near 0.95 / s times its first load. Roots up to
# 2^15 times that load are solved, unless the residual at the cap is within rounding; past it the search keeps the
# first load. Values as in _JAMMED_BLOCKS.
_ROOT_WITHIN_CAP_BLOCKS = {
    "complement_9e-5": (-1.0, 0.0, 0.1, 1.00009, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    "complement_3.5e-5": (-1.0, 0.0, 0.1, 1.000035, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
}
_ROOT_PAST_CAP_BLOCKS = {
    "complement_2.5e-5": (-1.0, 0.0, 0.1, 1.000025, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    "complement_2^-20": (-1.0, 0.0, 0.1, 1.0 + 2.0**-20, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
    # A sticking jam whose linear residual reaches zero near 2.1e5 times the first load.
    "sticking_complement_2^-21": (-1.0, -0.9, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0),
}


def test_bisection_solves_a_jammed_root_within_the_cap(test, device):
    """Solve the far root of a nearly jammed block when it lies within 2^15 times the first load."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _ROOT_WITHIN_CAP_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                normal, tangent1, tangent2 = (float(v) for v in _mf_block(device, np.array(block, np.float32), mode))
                bias = block[9] * float(np.linalg.norm(block[1:3])) if mode == "bisection_desaxce" else 0.0
                residual = block[0] + block[3] * normal + block[4] * tangent1 + block[5] * tangent2 - bias
                test.assertGreater(normal, 1.0e3)
                test.assertLessEqual(abs(residual), 1.0e-6 * normal)


def test_bisection_keeps_the_first_load_past_the_root_cap(test, device):
    """Keep the frictionless load and its disk pair on a nearly jammed block whose root lies beyond 2^15 times it."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _ROOT_PAST_CAP_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _first_load_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# Jams that stick at the first probe with a small positive complement, regular and rank one. Their sticking residual,
# u_n - u_t1 + (G_nn - 1) n, has a root at 209.75, but a complement this small is at float32 rounding on a jammed block,
# so the search keeps the first load.
_STICKING_COMPLEMENT_BLOCKS = {
    "regular": (-1.0, -0.9999, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0),
    "rank_one": (-1.0, -0.9999, 0.0, 1.0 + 2.0**-21, 1.0, 0.0, 1.0, 0.0, 0.0, 2.0),
}


def test_bisection_keeps_the_first_load_of_a_sticking_jam(test, device):
    """Keep the first load and its disk pair on a jam that sticks there, even with a slightly positive complement."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _STICKING_COMPLEMENT_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _first_load_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


# A jam whose sliding direction turns with the load: its residual starts flat but has a root, 0.232005 at rank one
# (from tan(theta) = 1.74378288 and mu = 2). The second tangent eigenvalue shifts it slightly.
_TURNING_SLIP_BLOCKS = {
    eps: (-0.001, 1.0, 1.74378288, 1.0, 1.0, 0.0, 1.0, 0.0, eps, 2.0) for eps in (0.0, 1.0e-5, 1.0e-4)
}


def test_bisection_finds_the_root_of_a_jam_whose_slip_turns(test, device):
    """Reach the root of a jam whose residual is flat at the first probe but rises as the slip turns."""
    for eps, block in _TURNING_SLIP_BLOCKS.items():
        with test.subTest(eps=eps):
            normal, tangent1, _ = (float(v) for v in _mf_block(device, np.array(block, np.float32), "bisection"))
            expected = 0.232005 if eps == 0.0 else _bisection_reference(block, False)[0]
            test.assertAlmostEqual(normal, expected, delta=1.0e-4 * expected)
            test.assertLessEqual(abs(block[0] + normal + tangent1), 1.0e-5 * normal)


# Blocks whose second tangent direction barely responds but slips at 1 m/s: friction must still oppose that slip,
# alone and alongside slip on the first direction.
# Values: u_n, u_t1, u_t2, G_nn, G_nt1, G_nt2, G_t1t1, G_t1t2, G_t2t2, mu.
_STIFF_SLIPPING_BLOCKS = {
    "along_the_stiff_direction": (-1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0e-7, 0.5),
    "oblique": (-1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0e-7, 0.5),
}


def test_bisection_keeps_friction_on_a_stiff_slipping_direction(test, device):
    """Oppose real slip along a tangent direction with a rounding-level response, as the disk minimizer does."""
    for mode in ("bisection", "bisection_desaxce"):
        for name, block in _STIFF_SLIPPING_BLOCKS.items():
            with test.subTest(mode=mode, block=name):
                expected = _bisection_reference(block, mode == "bisection_desaxce")
                result = _mf_block(device, np.array(block, dtype=np.float32), mode)
                np.testing.assert_allclose(result, expected, rtol=1.0e-4, atol=1.0e-5)


def _one_dof_contact_force(model, mode, joint_f=None, steps=120, **solver_kwargs):
    """Step ``model`` and return its reported contact force [N], averaged over the last quarter of the steps."""
    solver = SolverSteel(model, friction_mode=mode, friction_anchor_beta=0.0, **solver_kwargs)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    if joint_f is not None:
        control.joint_f.fill_(joint_f)
    forces = []
    for _ in range(steps):
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT, observables=observables)
        state_0, state_1 = state_1, state_0
        count = int(contacts.rigid_contact_count.numpy()[0])
        forces.append(observables.contact_f.numpy()[:count, :3].sum(axis=0))
    return np.mean(forces[-steps // 4 :], axis=0)


def _hinged_rod(device, mu, interference, yaw):
    """A link on a revolute joint, pivot 0.3 m up, whose sphere tip touches the ground 0.1 m ahead.

    The joint axis is +Y yawed by ``yaw`` about +Z. Statics give ``0.1 N + 0.3 T = 0.1 m g``, so friction locks
    the rod for ``mu >= 1/3``.
    """
    builder = newton.ModelBuilder()
    builder.default_shape_cfg.mu = mu
    builder.add_ground_plane()
    pivot = wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw))
    link = builder.add_link(xform=pivot)
    radius = 0.02
    tip = wp.transform(wp.vec3(0.1, 0.0, radius - 0.3 - interference), wp.quat_identity())
    builder.add_shape_sphere(link, xform=tip, radius=radius)
    builder.add_articulation([builder.add_joint_revolute(-1, link, axis=newton.Axis.Y, parent_xform=pivot)])
    return builder.finalize(device=device)


def test_bisection_bounds_the_normal_force_on_a_hinged_rod(test, device):
    """Keep the reported forces of a one-DoF link near its frictionless load where friction locks it.

    The rod's tangent block has rank one, and its coupled sticking solution leaves the contact approaching at
    every load: the search must not raise the load toward the stop tolerance, and the reported friction must
    balance the rod's statics. A self-locked load grows with every sweep in each mode, so it is compared on plain
    sweeps.
    """
    plain = {"nesterov_momentum": False}
    for yaw in (0.0, 1.0):
        locked = _hinged_rod(device, mu=1.0, interference=0.002, yaw=yaw)
        weight = float(locked.body_mass.numpy()[0]) * G
        reference = abs(_one_dof_contact_force(locked, "fixed_normal", **plain)[2]) / weight
        test.assertGreater(reference, 100.0)
        resting = _hinged_rod(device, mu=0.5, interference=0.0, yaw=yaw)
        for mode in ("bisection", "bisection_desaxce"):
            for case, model in (("locked with interference", locked), ("resting", resting)):
                with test.subTest(yaw=yaw, mode=mode, case=case):
                    force = _one_dof_contact_force(model, mode, **(plain if model is locked else {})) / weight
                    normal, friction = abs(force[2]), float(np.linalg.norm(force[:2]))
                    if model is locked:
                        test.assertAlmostEqual(normal, reference, delta=0.05 * reference)
                    else:
                        test.assertAlmostEqual(normal, 1.0, delta=0.05)
                    test.assertAlmostEqual(friction, abs(normal - 1.0) / 3.0, delta=0.01 * normal)


def test_bisection_reports_no_friction_without_tangential_mobility(test, device):
    """Report no friction on a slider pressed square onto a wall, on the dense rows and the colored sweep.

    The slider's axis is yawed off the world axes so that rounding leaves its tangent block a tiny response.
    """
    yaw = 0.3
    normal = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.default_shape_cfg.mu = 0.5
    rotation = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    radius, half_thickness = 0.05, 0.05
    wall = (radius + half_thickness) * normal + np.array([0.0, 0.0, 0.3])
    builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*wall), rotation), hx=half_thickness, hy=0.5, hz=0.5)
    frame = wp.transform(wp.vec3(0.0, 0.0, 0.3), rotation)
    link = builder.add_link(xform=frame)
    builder.add_shape_sphere(link, radius=radius)
    builder.add_articulation([builder.add_joint_prismatic(-1, link, axis=newton.Axis.X, parent_xform=frame)])
    model = builder.finalize(device=device)
    for response in ("immediate", "colored"):
        with test.subTest(response=response):
            force = _one_dof_contact_force(model, "bisection", joint_f=1.0, **_response_options(response))
            pressed = float(force @ normal)
            test.assertAlmostEqual(abs(pressed), 1.0, delta=1.0e-3)
            test.assertLess(float(np.linalg.norm(force - pressed * normal)), 1.0e-3)


class TestSteelFrictionMode(unittest.TestCase):
    pass


cuda_devices = get_cuda_test_devices()


for _fn in (
    test_every_mode_holds_inside_the_cone,
    test_sliding_follows_each_modes_coulomb_update,
    test_modes_select_distinct_kernels,
    test_unsupported_combinations_raise,
    test_sparse_factors_require_the_current_mode,
    test_coulomb_newton_normal_impulse_stays_nonnegative,
    test_coupled_modes_hold_near_the_cone_boundary,
    test_bisection_solves_the_tangent_pair_on_the_disk,
    test_bisection_leaves_an_ill_conditioned_sticking_contact_at_rest,
    test_bisection_keeps_a_jammed_contact_near_the_frictionless_load,
    test_bisection_keeps_friction_on_a_stiff_slipping_direction,
    test_bisection_solves_a_jammed_root_within_the_cap,
    test_bisection_keeps_the_first_load_past_the_root_cap,
    test_bisection_keeps_the_first_load_of_a_sticking_jam,
    test_bisection_finds_the_root_of_a_jam_whose_slip_turns,
    test_bisection_bounds_the_normal_force_on_a_hinged_rod,
    test_bisection_reports_no_friction_without_tangential_mobility,
):
    add_function_test(TestSteelFrictionMode, _fn.__name__, _fn, devices=cuda_devices)


def _box_on_support(device, mode, articulated, support_speed, steps=60, window=30, response="immediate"):
    """Step a box placed flat on a support moving at ``support_speed`` along x, with zero contact gap.

    A zero speed makes the support a static shape, otherwise a kinematic body. Returns the box's mean x
    velocity over the last ``window`` steps, its largest angular speed, the fewest contacts generated in a
    step and the matrix-free row count.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0, restitution=0.0, density=500.0)
    support_pose = wp.transform((0.0, 0.0, -0.05), wp.quat_identity())
    if support_speed == 0.0:
        builder.add_shape_box(-1, xform=support_pose, hx=2.0, hy=2.0, hz=0.05, cfg=cfg)
    else:
        belt = builder.add_body(xform=support_pose)
        builder.add_shape_box(belt, hx=2.0, hy=2.0, hz=0.05, cfg=cfg)
        builder.body_flags[belt] = int(newton.BodyFlags.KINEMATIC)
    pose = wp.transform((0.0, 0.0, 0.05), wp.quat_identity())
    box = (builder.add_link if articulated else builder.add_body)(xform=pose)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=box,
            parent_xform=pose,
            linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
        )
        builder.add_articulation([joint])
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        **_response_options(response),
        friction_mode=mode,
        friction_anchor_beta=0.0,
        iterations=32,
        free_body_constraint_max=64,
        articulation_constraint_max=64,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state, next_state, control = model.state(), model.state(), model.control()
    if support_speed != 0.0:
        # The belt's free joint comes first.
        joint_qd = state.joint_qd.numpy()
        joint_qd[0] = support_speed
        state.joint_qd.assign(joint_qd)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # Per-step history stays on the device until the end of the run.
    n = model.body_count
    body_q = wp.empty(steps * n, dtype=wp.transform, device=device)
    body_qd = wp.empty(steps * n, dtype=wp.spatial_vector, device=device)
    contact_count = wp.empty(steps, dtype=wp.int32, device=device)
    for step in range(steps):
        state.clear_forces()
        pipeline.collide(state, contacts)
        wp.copy(contact_count, contacts.rigid_contact_count, dest_offset=step, count=1)
        solver.step(state, next_state, control, contacts, DT)
        state, next_state = next_state, state
        wp.copy(body_q, state.body_q, dest_offset=step * n, count=n)
        wp.copy(body_qd, state.body_qd, dest_offset=step * n, count=n)
    box_x = body_q.numpy().reshape(steps, n, 7)[:, box, 0]
    mean_vx = (box_x[-1] - box_x[-1 - window]) / (window * DT)
    max_spin = float(np.linalg.norm(body_qd.numpy().reshape(steps, n, 6)[:, box, 3:], axis=1).max())
    return mean_vx, max_spin, int(contact_count.numpy().min()), int(solver._mf_constraint_count.numpy().sum())


def test_kinematic_belt_drags_the_box(test, device):
    """Verify that a box on a kinematic belt reaches the belt speed in the coupled modes, free and articulated.

    Covers the subtests that fail when the sliding rows' rhs is ignored; immediate's articulated
    ``coulomb_newton`` uses the fixed-normal pair and ``fixed_normal`` adds the rhs itself. The colored sweep
    folds the support's velocity into the sliding rows' rhs, which its coupled update reads.
    """
    cases = [("immediate", False, mode) for mode in MODES[1:]]
    cases += [("immediate", True, mode) for mode in ("bisection", "bisection_desaxce")]
    cases += [("colored", articulated, mode) for articulated in (False, True) for mode in MODES[1:]]
    for response, articulated, mode in cases:
        with test.subTest(response=response, articulated=articulated, mode=mode):
            mean_vx, _, _, mf_rows = _box_on_support(device, mode, articulated, 0.5, response=response)
            # Only immediate's free box has a matrix-free contact row.
            test.assertEqual(mf_rows == 0, articulated or response != "immediate")
            test.assertAlmostEqual(mean_vx, 0.5, delta=5.0e-3)


class TestSteelKinematicBeltFriction(unittest.TestCase):
    pass


add_function_test(
    TestSteelKinematicBeltFriction,
    "test_kinematic_belt_drags_the_box",
    test_kinematic_belt_drags_the_box,
    devices=cuda_devices,
)


def _surface_belt(device, *, stack=False, articulated=False, box_z=0.05, gap=0.0, restitution=0.0, **solver_kwargs):
    """Place a box on a static mesh belt with surface velocity; return the belt mesh and a stepping closure.

    The closure steps ``count`` times at ``dt`` and returns the state after the last step.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=gap, restitution=restitution, density=500.0)
    belt = newton.Mesh.create_box(2.0, 2.0, 0.05, compute_inertia=False)
    belt.enable_surface_velocity = True
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), mesh=belt, cfg=cfg)
    pose = wp.transform((0.0, 0.0, box_z), wp.quat_identity())
    box = (builder.add_link if articulated else builder.add_body)(xform=pose)
    if articulated:
        joint = builder.add_joint_d6(
            parent=-1,
            child=box,
            parent_xform=pose,
            linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
        )
        builder.add_articulation([joint])
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    if stack:
        top = builder.add_body(xform=wp.transform((0.0, 0.0, box_z + 0.1), wp.quat_identity()))
        builder.add_shape_box(top, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model,
        iterations=32,
        free_body_constraint_max=64,
        articulation_constraint_max=64,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        **solver_kwargs,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()

    def step(count, dt=DT, box_qd=None):
        for i in range(count):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, dt)
            states.reverse()
            if box_qd is not None:
                wp.copy(box_qd, states[0].body_qd, dest_offset=i, src_offset=box, count=1)
        return states[0]

    return belt, solver, box, step


def test_surface_velocity_belt_drags_the_box(test, device):
    """Verify that a box on a mesh belt with surface velocity reaches the surface speed.

    One case per row builder that adds the surface target: matrix-free (free box) with point friction and with
    persistent anchors, a coupled friction mode, dense (articulated immediate) with anchors, and both
    propagation routes.
    """
    for articulated, response, mode, anchor_beta in (
        (False, "immediate", "fixed_normal", 0.0),
        (False, "immediate", "fixed_normal", 0.2),
        (False, "immediate", "coulomb_newton", 0.0),
        (True, "immediate", "fixed_normal", 0.2),
        (True, "propagation", "fixed_normal", 0.2),
        (True, "colored", "fixed_normal", 0.0),
    ):
        with test.subTest(articulated=articulated, response=response, mode=mode, anchor_beta=anchor_beta):
            belt, _, box, step = _surface_belt(
                device,
                articulated=articulated,
                **_response_options(response),
                friction_mode=mode,
                friction_anchor_beta=anchor_beta,
            )
            belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
            x_start = step(30).body_q.numpy()[box, 0]
            mean_vx = (step(30).body_q.numpy()[box, 0] - x_start) / (30 * DT)
            test.assertAlmostEqual(mean_vx, 0.5, delta=5.0e-3)


def test_surface_velocity_anchor_history_follows_a_timestep_change(test, device):
    """Verify that a box riding a mesh belt with persistent anchors keeps no anchor error when the timestep changes."""
    belt, solver, box, step = _surface_belt(device, friction_anchor_beta=0.2)
    belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    step(120)
    x_start = step(1, dt=1.0 / 60.0).body_q.numpy()[box, 0]
    test.assertLess(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 1.0e-5)
    vx = (step(59, dt=1.0 / 60.0).body_q.numpy()[box, 0] - x_start) * 60.0 / 59
    test.assertAlmostEqual(vx, 0.5, delta=5.0e-3)


def test_surface_velocity_wakes_a_sleeping_box(test, device):
    """Wake the whole sleeping stack when the belt starts, then check that the lower box rides it."""
    belt, solver, box, step = _surface_belt(device, stack=True, enable_sleeping=True, sleep_quiet_time=0.1)
    step(240)
    np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), [0, 0])
    # Only the bottom box touches the belt. A command below the sleep threshold must wake both immediately.
    belt.mesh.velocities.fill_(wp.vec3(0.001, 0.0, 0.0))
    step(1)
    np.testing.assert_array_equal(solver._sleeping.body_awake.numpy(), [1, 1])
    belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    state = step(120)
    test.assertEqual(int(solver._sleeping.body_awake.numpy()[box]), 1)
    test.assertAlmostEqual(float(state.body_qd.numpy()[box, 0]), 0.5, delta=5.0e-3)


def test_surface_velocity_leaves_the_normal_response_alone(test, device):
    """Verify that a box dropped with restitution rebounds the same off a moving belt, even one with a normal velocity."""
    results = []
    for velocity in ((0.0, 0.0, 0.0), (0.5, 0.0, 1.0)):
        belt, _, _, step = _surface_belt(device, box_z=0.1, gap=None, restitution=0.5)
        belt.mesh.velocities.fill_(wp.vec3(*velocity))
        box_qd = wp.empty(240, dtype=wp.spatial_vector, device=device)
        step(240, box_qd=box_qd)
        qd = box_qd.numpy()
        results.append((float(qd[:, 2].max()), float(qd[-1, 0])))
    (rebound_static, _), (rebound, vx) = results
    test.assertGreater(rebound_static, 0.2)
    test.assertAlmostEqual(rebound, rebound_static, delta=1.0e-3)
    test.assertAlmostEqual(vx, 0.5, delta=5.0e-3)


def test_surface_velocity_normal_target(test, device):
    """Include the belt's normal motion in the impact speed and the separating velocity."""
    for articulated, response in ((False, "immediate"), (True, "immediate"), (True, "propagation")):
        with test.subTest(articulated=articulated, response=response):
            belt, _, box, step = _surface_belt(
                device,
                articulated=articulated,
                gap=0.005,
                contact_surface_normal_velocity=True,
                restitution=0.5,
                restitution_velocity_threshold=0.1,
                **_response_options(response),
            )
            belt.mesh.velocities.fill_(wp.vec3(0.0, 0.0, 0.5))
            test.assertAlmostEqual(step(1).body_qd.numpy()[box, 2], 0.75, delta=0.02)


def test_caller_surface_velocity_normal_target(test, device):
    """Use a caller-filled normal surface velocity as the contact target on both articulated routes."""
    for restitution, vz0, expected in ((0.0, 0.0, (0.5, 0.0, 0.0)), (0.5, -2.0, (1.75, 1.0, 0.25))):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.default_shape_cfg.restitution = restitution
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.1), wp.quat_identity()))
        builder.add_shape_sphere(body, radius=0.1)
        model = builder.finalize(device=device)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        for response in ("immediate", "propagation"):
            solver = SolverSteel(model, articulated_contact_response=response, contact_surface_normal_velocity=True)
            for surface, target in zip((-0.5, 0.0, 0.5), expected, strict=True):
                with test.subTest(restitution=restitution, response=response, surface=surface):
                    state_0, state_1 = model.state(), model.state()
                    state_0.body_qd.assign(np.array([[0.0, 0.0, vz0, 0.0, 0.0, 0.0]], dtype=np.float32))
                    newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
                    pipeline.collide(state_0, contacts)
                    # The ground is shape 0, so a negative z velocity moves its surface up into the sphere.
                    contacts.rigid_contact_surface_velocity = wp.full(
                        contacts.rigid_contact_max, wp.vec3(0.0, 0.0, surface), device=device
                    )
                    solver.step(state_0, state_1, None, contacts, DT)
                    test.assertAlmostEqual(float(state_1.body_qd.numpy()[body, 2]), target, delta=1.0e-3)


def test_surface_velocity_of_a_body_variant_mesh_drives_the_body(test, device):
    """Verify that a free box whose surface-velocity mesh is selected as a body variant after construction drives itself."""
    meshes = [newton.Mesh.create_box(0.1, 0.1, 0.05, compute_inertia=False) for _ in range(2)]
    meshes[1].enable_surface_velocity = True
    variants = []
    for mesh in meshes:
        variant = newton.ModelBuilder()
        variant.add_shape_mesh(variant.add_body(), mesh=mesh, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0))
        variants.append(variant)
    builder = newton.ModelBuilder()
    box = builder.add_body(xform=wp.transform((0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_body_variants(box, variants)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0))
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=32, friction_anchor_beta=0.2)
    solver.notify_model_changed(model.select_body_variants(wp.array([1], dtype=wp.int32, device=device)))
    meshes[1].mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    x = []
    for _ in range(2):
        for _ in range(30):
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, DT)
            states.reverse()
        x.append(float(states[0].body_q.numpy()[box, 0]))
    # The mesh's bottom face moves along +x against the ground, so the box moves along -x.
    test.assertAlmostEqual((x[1] - x[0]) / (30 * DT), -0.5, delta=5.0e-3)
    test.assertLess(float(np.abs(solver._friction_patches.view.phi.numpy()).max()), 1.0e-5)


class TestSteelSurfaceVelocity(unittest.TestCase):
    pass


for _fn in (
    test_surface_velocity_belt_drags_the_box,
    test_surface_velocity_anchor_history_follows_a_timestep_change,
    test_surface_velocity_wakes_a_sleeping_box,
    test_surface_velocity_leaves_the_normal_response_alone,
    test_surface_velocity_normal_target,
    test_caller_surface_velocity_normal_target,
    test_surface_velocity_of_a_body_variant_mesh_drives_the_body,
):
    add_function_test(TestSteelSurfaceVelocity, _fn.__name__, _fn, devices=cuda_devices)


def test_resting_box_keeps_its_contacts(test, device):
    """Verify that a box resting on four zero-gap contacts stays still in the bisection modes, free and articulated.

    A box lifted by one float32 ulp loses its zero-gap contacts on the next step and falls, so this checks
    that the coupled normal solve reaches the support load as exactly as fixed_normal does.
    """
    for mode in ("bisection", "bisection_desaxce"):
        for articulated in (False, True):
            with test.subTest(mode=mode, articulated=articulated):
                _, max_spin, min_contacts, _ = _box_on_support(device, mode, articulated, support_speed=0.0)
                test.assertGreaterEqual(min_contacts, 4)
                test.assertLess(max_spin, 1.0e-6)


class TestSteelCoupledFrictionRest(unittest.TestCase):
    pass


add_function_test(
    TestSteelCoupledFrictionRest,
    "test_resting_box_keeps_its_contacts",
    test_resting_box_keeps_its_contacts,
    devices=cuda_devices,
)


@wp.kernel(enable_backward=False)
def _pose_motion_probe(
    before: wp.array[wp.transform],
    after: wp.array[wp.transform],
    point: wp.array[wp.vec3],
    result: wp.array[wp.vec3],
):
    i = wp.tid()
    result[i] = _pose_motion(after, before, i, point[i])


def _ground_box(device, **solver_kwargs):
    """Return a resting 1 kg box on the ground with patch friction enabled."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5))
    model = builder.finalize(device=device)
    kwargs = {"iterations": 32}
    kwargs.update(solver_kwargs)
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()

    def step(observables=None):
        s0, s1 = states
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.005, observables=observables)
        states.reverse()

    return model, solver, contacts, step


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestFrictionPatchHistory(unittest.TestCase):
    def test_surface_motion_transports_with_relocated_anchors(self):
        """Keep zero anchor error on a co-rotating surface when the anchor points move inward."""
        theta, dt = 0.01, 1.0 / 240.0
        rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
        points = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=np.float32)
        moved = 0.8 * points
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                # Reversing the contact order swaps the points and negates the normal and the surface velocity.
                sign = -1.0 if reverse else 1.0
                model, state, contacts, patches = _patch_fixture(
                    points.tolist(),
                    shape0=[1, 1] if reverse else None,
                    normals=[[0.0, 0.0, -sign]] * 2,
                )
                if reverse:
                    contacts.rigid_contact_shape1.zero_()
                # The surface of the body-1 shape rotates about z; body 0 follows it exactly over the step.
                contacts.rigid_contact_surface_velocity = wp.array(
                    sign * (points @ rot.T - points) / dt, dtype=wp.vec3, device=_DEVICE
                )
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                patches.store(state)
                q = state.body_q.numpy()
                q[0, 3:] = (0.0, 0.0, np.sin(theta / 2), np.cos(theta / 2))
                state.body_q.assign(q)
                on_body0, on_body1 = moved, (moved @ rot.T).astype(np.float32)
                contacts.rigid_contact_point0.assign(on_body1 if reverse else on_body0)
                contacts.rigid_contact_point1.assign(on_body0 if reverse else on_body1)
                contacts.rigid_contact_surface_velocity.assign((sign * (moved @ rot.T - moved) / dt).astype(np.float32))
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                np.testing.assert_array_equal(patches.current.source.numpy()[:2] >= 0, True)
                self.assertLess(float(np.abs(patches.view.phi.numpy()).max()), 5.0e-6)

    def test_surface_motion_keeps_only_its_tangential_part_when_the_normal_turns(self):
        """Carry a surface step's tangential displacement at full length, and none of its normal part, across a turned normal."""
        dt, tilt = 1.0 / 60.0, 0.08
        for velocity, expected in (
            ((0.0, 0.0, 1.0), 0.0),
            ((0.0, 0.0, 0.0), 0.0),
            ((1.0, 0.0, 0.0), dt),
            ((0.0, 1.0, 0.0), dt),
        ):
            with self.subTest(velocity=velocity):
                model, state, contacts, patches = _patch_fixture([[0.0, 0.0, 0.0]])
                contacts.rigid_contact_surface_velocity = wp.array([velocity], dtype=wp.vec3, device=_DEVICE)
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                patches.store(state)
                contacts.rigid_contact_surface_velocity.zero_()
                contacts.rigid_contact_normal.assign([[-np.sin(tilt), 0.0, -np.cos(tilt)]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, dt=dt)
                self.assertEqual(patches.current.source.numpy()[0], 0)
                phi = float(np.linalg.norm(patches.view.phi.numpy()[0]))
                if expected == 0.0:
                    self.assertEqual(phi, 0.0)
                else:
                    self.assertAlmostEqual(phi, expected, delta=1.0e-6 * expected)

    def test_support_edge_centers_ignore_contact_order(self):
        """Keep the same edge centers when contact ordering changes at rest."""
        device = _DEVICE
        points = np.array(
            [[x, y, 0.0] for x in np.linspace(-0.001, 0.001, 128) for y in (-0.05, 0.05)], dtype=np.float32
        )
        expected = np.array([[0.0, -0.05, 0.0], [0.0, 0.05, 0.0]], dtype=np.float32)
        for seed in (0, 1, 2):
            with self.subTest(seed=seed):
                order = np.random.default_rng(seed).permutation(len(points))
                _, _, _, patches = _patch_fixture(points[order], device=device)
                locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
                locations = locations[np.argsort(locations[:, 1])]
                # Summation order perturbs the principal axis only by roundoff.
                np.testing.assert_allclose(locations, expected, rtol=0.0, atol=1.0e-12)

    def test_narrow_patch_preserves_footprint_reflection_symmetry(self):
        """Avoid a diagonal friction couple on a symmetric narrow contact footprint."""
        device = _DEVICE
        for angle in (0.0, 0.37, 1.1):
            axis = np.array([np.sin(angle), np.cos(angle), 0.0])
            across = np.array([np.cos(angle), -np.sin(angle), 0.0])
            points = [x * across + y * axis for x in (-0.001, 0.001) for y in (-0.025, 0.025)]
            with self.subTest(angle=angle):
                _, _, _, patches = _patch_fixture(points, device=device)
                active = patches.view.weight.numpy() > 0.0
                locations = patches.view.point_a.numpy()[active]
                self.assertEqual(len(locations), 2)
                np.testing.assert_allclose(locations @ across, 0.0, atol=1.0e-7)
                np.testing.assert_allclose(np.sort(locations @ axis), [-0.025, 0.025], atol=1.0e-7)

    def test_sheared_narrow_patch_keeps_anchors_at_its_support_edges(self):
        """Keep both anchors near the support-edge centers when a slight shear tilts the principal axis."""
        device = _DEVICE
        # A faceted wheel's line contact: three points across each cap edge, one cap
        # offset slightly along the edges. The principal axis then deviates from the
        # caps' normal, and keeping only each edge's extreme point anchors opposite
        # corners, a diagonal couple that steers a symmetric wheel. Anchors on the
        # principal line through the centroid move only in proportion to the shear.
        across_offsets = (-0.0145, 0.0, 0.0145)
        for angle in (0.0, 0.37):
            axis = np.array([np.sin(angle), np.cos(angle), 0.0])
            across = np.array([np.cos(angle), -np.sin(angle), 0.0])
            for shear in (1.0e-6, 1.0e-5, -1.0e-4, 1.0e-3):
                points = [x * across - 0.025 * axis for x in across_offsets]
                points += [(x + shear) * across + 0.025 * axis for x in across_offsets]
                with self.subTest(angle=angle, shear=shear):
                    _, _, _, patches = _patch_fixture(points, device=device)
                    active = patches.view.weight.numpy() > 0.0
                    locations = patches.view.point_a.numpy()[active]
                    self.assertEqual(len(locations), 2)
                    locations = locations[np.argsort(locations @ axis)]
                    tolerance = abs(shear) + 1.0e-7
                    np.testing.assert_allclose(locations @ axis, [-0.025, 0.025], rtol=0.0, atol=tolerance)
                    np.testing.assert_allclose(locations @ across, [0.0, shear], rtol=0.0, atol=tolerance)

    def test_aligned_narrow_patch_anchors_span_the_full_footprint(self):
        """Anchor aligned narrow footprints at their axial extremes, including near-extreme samples."""
        device = _DEVICE
        theta = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        footprints = {
            # Edge samples just inside each end must not pull the anchors inward.
            "intermediate_edge_samples": [[x, y, 0.0] for x in (-0.001, 0.001) for y in (-0.025, -0.023, 0.023, 0.025)],
            "sampled_ellipse": np.stack([0.019 * np.cos(theta), 0.025 * np.sin(theta), np.zeros_like(theta)], axis=1),
        }
        for name, points in footprints.items():
            with self.subTest(footprint=name):
                _, _, _, patches = _patch_fixture(np.asarray(points, dtype=np.float32), device=device)
                active = patches.view.weight.numpy() > 0.0
                locations = patches.view.point_a.numpy()[active]
                self.assertEqual(len(locations), 2)
                locations = locations[np.argsort(locations[:, 1])]
                np.testing.assert_allclose(locations[:, 0], 0.0, atol=1.0e-7)
                np.testing.assert_allclose(locations[:, 1], [-0.025, 0.025], rtol=0.0, atol=1.0e-6)

    def test_narrow_patch_anchors_keep_each_end_height(self):
        """Anchor each end of a narrow footprint at the height of its own support edge."""
        device = _DEVICE
        # A faceted wheel bouncing on one cap touches at different heights at the
        # two ends. Level anchors there see opposite slip at the ends of a rolling
        # wheel, and the friction answers with a yaw kick.
        footprints = {
            "two_levels": ([[x, -0.025, 0.0] for x in (-0.0145, 0.0, 0.0145)] + [[0.0, 0.025, 0.001]], [0.0, 0.001]),
            "three_levels": ([[-0.05, 0.0, 0.0], [0.0, 0.0, 0.0], [0.05, 0.0, 0.003]], [0.0, 0.003]),
        }
        for name, (members, heights) in footprints.items():
            with self.subTest(footprint=name):
                points = np.asarray(members, dtype=np.float32)
                _, _, _, patches = _patch_fixture(points, device=device)
                locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
                self.assertEqual(len(locations), 2)
                axis = points[-1] - points[0]
                locations = locations[np.argsort(locations @ axis)]
                np.testing.assert_allclose(locations[:, 2], heights, rtol=0.0, atol=1.0e-7)

    def test_thin_triangle_anchor_span_varies_continuously(self):
        """Keep the anchor span continuous as a triangle thins into a collinear footprint."""
        device = _DEVICE
        spans = []
        for height in np.linspace(1.0e-6, 4.0e-6, 41):
            points = np.array([[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, height, 0.0]], dtype=np.float32)
            _, _, _, patches = _patch_fixture(points, device=device)
            locations = patches.view.point_a.numpy()[patches.view.weight.numpy() > 0.0]
            self.assertEqual(len(locations), 2)
            spans.append(np.ptp(locations[:, 0]))
        # A switch between two anchor constructions near collinearity would jump by tens of mm.
        self.assertLess(np.abs(np.diff(spans)).max(), 2.0e-3)

    def test_pose_increment_preserves_fixed_pivots_and_no_slip_rolling(self):
        """Distinguish rigid rotation from slip without querying the collision shape."""
        device = _DEVICE
        pivot = wp.vec3(0.3, -0.2, 0.5)
        origin = wp.vec3(-0.1, 0.2, 0.3)
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(1, 2, 3)), 0.7)
        before = [wp.transform(origin, wp.quat_identity()), wp.transform_identity()]
        after = [
            wp.transform(pivot + wp.quat_rotate(rotation, origin - pivot), rotation),
            wp.transform(wp.vec3(0.002, 0, 0), wp.quat_identity()),
        ]
        points = [pivot, wp.vec3(0)]
        for rate in (60, 120, 240):
            advance = 1.0 / rate
            # The rigid integrator advances translation and normalizes its
            # first-order quaternion update. Its no-slip rolling pair has
            # this relative rotation; a material chord falsely reports slip.
            angle = float(2.0 * np.arctan(0.5 * 20.0 / rate))
            before.append(wp.transform(wp.vec3(0, 0, 0.05), wp.quat_identity()))
            after.append(wp.transform(wp.vec3(advance, 0, 0.05), wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)))
            points.append(wp.vec3(advance, 0, 0))
        result = wp.zeros(len(points), dtype=wp.vec3, device=device)
        wp.launch(
            _pose_motion_probe,
            dim=len(points),
            inputs=[
                wp.array(before, dtype=wp.transform, device=device),
                wp.array(after, dtype=wp.transform, device=device),
                wp.array(points, dtype=wp.vec3, device=device),
                result,
            ],
            device=device,
        )
        values = result.numpy()
        np.testing.assert_allclose(values[0], 0.0, atol=1.0e-7)
        np.testing.assert_allclose(values[1], [0.002, 0, 0], atol=1.0e-7)
        np.testing.assert_allclose(values[2:, :2], 0.0, atol=1.0e-7)

    def test_supported_normal_turn_preserves_friction_history(self):
        """Retain supported history during small relative rotations on either body."""
        for body in (0, 1):
            for axis, retained in ((wp.vec3(0, 1, 0), True), (wp.vec3(0, 0, 1), True)):
                with self.subTest(body=body, axis=axis):
                    model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
                    types = model.shape_type.numpy()
                    types[body] = int(newton.GeoType.SPHERE)
                    model.shape_type.assign(types)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    patches.store(state)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
                    transforms = [wp.transform_identity(), wp.transform_identity()]
                    transforms[body] = wp.transform(wp.vec3(0), wp.quat_from_axis_angle(axis, 0.01))
                    state.body_q.assign(transforms)
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    self.assertEqual(int(patches.current.source.numpy()[0]) >= 0, retained)

    def test_normal_turn_transports_tangent_error_without_decay(self):
        """Preserve spring length during supported rocking without additional slip."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        patches.store(state)
        pivot = wp.vec3(0.0005, 0, 0)
        local_point = wp.vec3(-0.0005, 0, 0)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([local_point])
        contacts.rigid_contact_point1.assign([pivot])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        for step in range(100):
            patches.store(state)
            rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), 0.025 if step % 2 else -0.025)
            state.body_q.assign(
                [wp.transform(pivot - wp.quat_rotate(rotation, local_point), rotation), wp.transform_identity()]
            )
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            self.assertAlmostEqual(float(np.linalg.norm(patches.view.phi.numpy()[0])), 0.001, delta=1.0e-7)

    def test_shared_pad_randomization_preserves_material_regions(self):
        """Pool one sampled pad material while keeping genuinely different coefficients separate."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]], shape0=[0, 2])
        for coefficient in np.random.default_rng(42).uniform(0.1, 1.0, 3):
            model.shape_material_mu.assign([coefficient, 0.5, coefficient])
            patches.update_geometry(model)
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
            np.testing.assert_allclose(patches.view.weight.numpy()[:2], [0.5, 0.5])
            patches.store(state)
        model.shape_material_mu.assign([0.2, 0.5, 0.8])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [1, 1])

    def test_pose_history_covers_bodies_beyond_contact_capacity(self):
        """Capture every body pose even when the contact buffer is smaller."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(9, 10, 9))
        transforms = state.body_q.numpy()
        transforms[10, 0] = 0.002
        state.body_q.assign(transforms)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        transforms[10, 0] = 0.003
        state.body_q.assign(transforms)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
        self.assertAlmostEqual(float(np.linalg.norm(patches.view.phi.numpy()[0])), 0.001, delta=1.0e-7)

    def test_rocking_face_retires_the_lifted_anchor(self):
        """Keep the supported edge's history and replace the opposite anchor after rocking."""
        points = [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]]
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        pivot = wp.vec3(-0.1, 0, 0)
        state.body_q.assign([wp.transform(pivot - wp.quat_rotate(rotation, pivot), rotation), wp.transform_identity()])
        contacts.rigid_contact_count.assign([2])
        edge = [points[0], points[2], points[0], points[2]]
        contacts.rigid_contact_point0.assign(edge)
        contacts.rigid_contact_point1.assign(edge)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=1.0e-7)
        self.assertEqual(np.count_nonzero(patches.current.source.numpy()[active] >= 0), 1)

    def test_unloading_penetration_keeps_supported_anchors(self):
        """Retain history while decompression leaves the actual surfaces in contact."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_point0.assign([[-0.1, 0, -0.005], [0.1, 0, -0.005]])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.003), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 2)

    def test_support_witnesses_use_existing_contact_gap_limits(self):
        """Keep supported history within the contact envelope and respect tighter solver gates."""
        for limits, carried in (
            ({}, True),
            ({"contact_gap_limit": 0.0001}, False),
            ({"friction_gap_limit": 0.0001}, True),
        ):
            with self.subTest(limits=limits):
                model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
                model.shape_gap.fill_(0.0005)
                patches.store(state)
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0002), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0004], [0.1, 0, -0.0004]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 2 if carried else 0)
                # A fresh sample on the supported region cannot retain history
                # whose old footprint has lifted beyond the shape gap envelope.
                state.body_q.assign([wp.transform(wp.vec3(0, 0, 0.0012), wp.quat_identity()), wp.transform_identity()])
                contacts.rigid_contact_point0.assign([[-0.1, 0, -0.0014], [0.1, 0, -0.0014]])
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, **limits)
                self.assertEqual(np.count_nonzero(patches.current.source.numpy() >= 0), 0)

    def test_geometry_edits_retire_only_affected_history(self):
        """Invalidate edited surfaces across carrier seams while preserving unrelated patches."""
        for field in ("shape_transform", "shape_scale", "shape_margin", "shape_source_ptr"):
            for static in (False, True):
                with self.subTest(field=field, static=static):
                    model, state, contacts, patches = _patch_fixture(
                        [[0, 0, 0], [0, 0, 0]],
                        shape0=[0, 3],
                        shape_bodies=(0, -1 if static else 1, 0, 2, 3),
                        materials=(0.5,) * 5,
                    )
                    contacts.rigid_contact_shape1.assign([1, 4])
                    patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                    patches.store(state)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [1, 1])
                    # Static geometry is identified by shape. A dynamic edit on
                    # shape 2 must also retire shape 0's anchor on the same body.
                    edited = 1 if static else 2
                    values = getattr(model, field).numpy()
                    if field == "shape_transform":
                        values[edited, 0] += 1
                    else:
                        values[edited] += 1
                    getattr(model, field).assign(values)
                    patches.update_geometry(model)
                    np.testing.assert_array_equal(patches.previous.valid.numpy()[:2], [0, 1])

    def test_geometry_updates_allow_contacts_without_a_shape(self):
        """Preserve implicit static contacts when an unrelated shape changes."""
        model, state, contacts, patches = _patch_fixture([[0, 0, 0]], shape_bodies=(0, 1, 1))
        contacts.rigid_contact_shape1.assign([-1])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        patches.store(state)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)
        # Editing the last shape must not alias the contact's -1 sentinel.
        transforms = model.shape_transform.numpy()
        transforms[-1, 0] = 1.0
        model.shape_transform.assign(transforms)
        patches.update_geometry(model)
        self.assertEqual(int(patches.previous.valid.numpy()[0]), 1)

    def test_reused_contacts_keep_anchors_across_substeps(self):
        """Accumulate slip across substeps regardless of stale collision match indices."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_match_index = wp.array([1, 0], dtype=int, device=model.device)
        active = patches.current.valid.numpy() != 0
        patches.store(state)
        for substep in range(1, 4):
            displacement = substep * 0.001
            state.body_q.assign(
                [wp.transform(wp.vec3(displacement, 0, 0), wp.quat_identity()), wp.transform_identity()]
            )
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            active = patches.current.valid.numpy() != 0
            np.testing.assert_allclose(
                np.linalg.norm(patches.view.phi.numpy()[active], axis=1), displacement, atol=1.0e-7
            )
            self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))
            patches.store(state)

    def test_connected_convex_chain_forms_one_region(self):
        """Join a chain into one friction region even when the two end shapes do not overlap."""
        model, state, contacts, patches = _patch_fixture(
            [[-0.15, 0, 0], [0.15, 0, 0], [-0.05, 0, 0], [0.05, 0, 0]],
            shape0=[0, 4, 2, 3],
            shape_bodies=(0, 1, 0, 0, 0),
            materials=(0.5,) * 5,
        )
        model.shape_transform.assign(
            [wp.transform(wp.vec3(x, 0, 0), wp.quat_identity()) for x in (-0.15, 0, -0.05, 0.05, 0.15)]
        )
        model.shape_collision_radius.assign([0.06, 0.3, 0.06, 0.06, 0.06])
        patches.update_geometry(model)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        np.testing.assert_allclose(patches.view.weight.numpy()[:4], [0.5, 0.5, 0, 0])

    def test_disconnected_convex_shapes_form_separate_regions(self):
        """Keep two separated pads on one body from pooling friction through empty space."""
        model, state, contacts, patches = _patch_fixture([[-0.15, 0, 0], [0.15, 0, 0]], shape0=[0, 2])
        model.shape_transform.assign(
            [
                wp.transform(wp.vec3(-0.15, 0, 0), wp.quat_identity()),
                wp.transform_identity(),
                wp.transform(wp.vec3(0.15, 0, 0), wp.quat_identity()),
            ]
        )
        model.shape_collision_radius.assign([0.03, 0.2, 0.03])
        patches.update_geometry(model)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [1, 1])

    def test_incomplete_frame_cannot_create_anchor_history(self):
        """Reject an overflowing contact frame before selecting or carrying anchors."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_count.assign([3])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(np.count_nonzero(patches.current.valid.numpy()), 0)
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 0)

    def test_reversed_contact_orientation_uses_same_patch(self):
        """Give a body pair one identity regardless of collision shape ordering."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        contacts.rigid_contact_shape0.assign([0, 1])
        contacts.rigid_contact_shape1.assign([1, 0])
        contacts.rigid_contact_normal.assign([[0, 0, -1], [0, 0, 1]])
        # Translating the pair must not quantize its body-local support witnesses.
        state.body_q.fill_(wp.transform((73.0, 43.0, 20.0), wp.quat(1.0, 0.0, 0.0, 0.0)))
        contacts.rigid_contact_margin0.fill_(0.001)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 1)
        np.testing.assert_allclose(patches.view.weight.numpy()[:2], [0.5, 0.5])
        # The margin belongs to the first input shape, which changes sides on the second contact.
        expected = contacts.rigid_contact_point0.numpy().copy()
        expected[0, 2] = 0.001
        np.testing.assert_array_equal(patches.current.surface_a.numpy()[:2], expected)
        expected[:, 2] = (0.0, -0.001)
        np.testing.assert_array_equal(patches.current.surface_b.numpy()[:2], expected)

    def test_saturation_only_releases_an_anchor_with_sliding_motion(self):
        """Keep history under impending slip; release it under motion against friction at or just inside the cone."""
        _, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        zeros = wp.zeros(1, dtype=int, device=_DEVICE)
        lengths = wp.array([3], dtype=int, device=_DEVICE)
        parents = wp.array([[0, 0, 0]], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5, 0.5, 0.5]], dtype=float, device=_DEVICE)
        impulses = wp.array([[2, 1, 0]], dtype=float, device=_DEVICE)
        velocity = wp.zeros(2, dtype=wp.spatial_vector, device=_DEVICE)
        articulation = wp.zeros(2, dtype=int, device=_DEVICE)
        args = [
            contacts.rigid_contact_count,
            patches.current,
            state.body_q,
            state.body_q,
            velocity,
            wp.zeros(2, dtype=wp.vec3, device=_DEVICE),
            articulation,
            None,
            zeros,
            zeros,
            zeros,
            lengths,
            0,
            parents,
            mu,
            impulses,
            0.005,
        ]
        impulses.zero_()
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 0, "unloaded speculative contacts must not accrue stiction")
        patches.current.valid.fill_(1)
        impulses.assign([[2, 1, 0]])
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 1)
        velocity.assign([[0, -0.1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 0)
        # Normal impulse 2 and mu 0.5 give a radius of 1. A slipping anchor a few percent inside it is
        # released; one well inside it keeps its history.
        for tangent, retained in ((0.97, 0), (0.5, 1)):
            with self.subTest(tangent=tangent):
                patches.current.valid.fill_(1)
                impulses.assign([[2, tangent, 0]])
                wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
                self.assertEqual(patches.current.valid.numpy()[0], retained)
        # Contact rows see a body outside every articulation at rest, so its passed-through velocity is not sliding.
        patches.current.valid.fill_(1)
        impulses.assign([[2, 1, 0]])
        articulation.fill_(-1)
        wp.launch(finish_patch_impulses, dim=1, inputs=args, device=_DEVICE)
        self.assertEqual(patches.current.valid.numpy()[0], 1)

    def test_convex_shapes_share_one_body_patch(self):
        """Pool friction load across adjacent convex pieces with compatible materials."""
        _, _, _, patches = _patch_fixture(
            [[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], shape0=[0, 2, 0, 2]
        )
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 2)
        self.assertEqual(len(np.unique(patches.current.owner.numpy()[:4])), 1)
        self.assertAlmostEqual(float(patches.view.weight.numpy().sum()), 1.0)

    def test_material_normal_and_disconnected_regions_stay_separate(self):
        """Keep friction from pooling across incompatible or spatially separate regions.

        A speculative region keeps its friction while another region of the same body pair touches.
        """
        cases = (
            {"points": [[0, 0, 0], [0.01, 0, 0]], "shape0": [0, 2], "materials": (0.5, 0.5, 0.8)},
            {"points": [[0, 0, 0], [0.01, 0, 0]], "normals": [[0, 0, -1], [0, -1, 0]]},
            {"points": [[0, 0, 0], [0, 0, 0.05]]},
            {"points": [[0, 0, 0], [1, 0, 0]]},
        )
        # The 3 mm gap exceeds the touching tolerance of these bodies (1% of their 0.2 m radius).
        for case, gaps in itertools.product(cases, ([0, 0], [0, 0.003])):
            with self.subTest(case=case, gaps=gaps):
                _, _, _, patches = _patch_fixture(**case, gaps=gaps)
                self.assertEqual(len(np.unique(patches.current.owner.numpy()[:2])), 2)
                np.testing.assert_array_equal(patches.view.weight.numpy()[:2], [1, 1])

    def test_warp_flood_gates_separated_members_like_the_serial_flood(self):
        """Gate a large pair's separated members on the warp flood exactly as the serial flood does."""
        floor = [[x, 0, 0] for x in np.linspace(-0.1, 0.1, 41)]
        wall = [[0.15, 0, 0.05], [0.15, 0, 0.1]]
        # The floor's end contacts lie 10 mm above the shared ground plane (> 0.04 * r), exercising the witness-plane rule in _FLOOD_CUDA; the wall region is speculative.
        gaps = [0.010] + [0] * 39 + [0.010] + [0.003] * 2
        normals = [[0, 0, -1]] * 41 + [[-1, 0, 0]] * 2
        model, state, contacts, patches = _patch_fixture(floor + wall, normals=normals, gaps=gaps)
        results = []
        for device_flood in (True, False):
            patches.device_flood = device_flood
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            results.append([patches.view.weight.numpy(), patches.view.point_a.numpy(), patches.current.owner.numpy()])
            if device_flood:
                self.assertEqual(int(patches._flood_pair_count.numpy()[0]), 1)
        expected = np.zeros(len(results[0][0]))
        expected[[1, 39, 41, 42]] = 0.5
        np.testing.assert_array_equal(results[0][0], expected)
        for flooded, serial in zip(*results, strict=True):
            np.testing.assert_array_equal(flooded, serial)

    def test_separated_carry_region_ignores_nearer_partner_history(self):
        """Carry a separated region's own anchor history without interpolating a nearer partner anchor's."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0.1, 0, 0]])
        self.assertEqual(int(patches.current.owner.numpy()[0]), int(patches.current.owner.numpy()[1]))
        patches.store(state)
        displacement = patches.previous.displacement.numpy()
        displacement[:2] = [[1.0e-3, 0, 0], [-1.0e-3, 0, 0]]
        patches.previous.displacement.assign(displacement)
        # Tilt the body and step the lifted contact onto a 5 mm ledge (> 0.02 * r) on rebuild so it forms a separate region while retaining the shared two-anchor history.
        angle = math.asin(0.05)
        pivot = wp.vec3(0.1, 0, 0)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), angle)
        lifted = wp.quat_rotate(rotation, wp.vec3(-0.2, 0, 0.006)) + pivot
        state.body_q.assign([wp.transform(pivot - wp.quat_rotate(rotation, pivot), rotation), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([[-0.1, 0, 0.006], [0.1, 0, 0]])
        contacts.rigid_contact_point1.assign([[lifted[0], 0, 0.005], [0.1, 0, 0]])
        for friction_gap_limit in (math.inf, 0.005):
            with self.subTest(friction_gap_limit=friction_gap_limit):
                displacements = []
                for partner_valid in (1, 0):
                    valid = patches.previous.valid.numpy()
                    valid[1] = partner_valid
                    patches.previous.valid.assign(valid)
                    patches.build(
                        model,
                        state,
                        contacts,
                        shape_material_mu=model.shape_material_mu,
                        friction_gap_limit=friction_gap_limit,
                    )
                    owner = patches.current.owner.numpy()
                    self.assertNotEqual(int(owner[0]), int(owner[1]))
                    self.assertEqual(int(patches.current.source.numpy()[0]), 0)
                    displacements.append(patches.current.displacement.numpy()[0])
                np.testing.assert_allclose(displacements[0], displacements[1], atol=1.0e-9)

    def test_contact_churn_preserves_error_at_current_points(self):
        """Preserve a sticking region's history even when every contact sample changes."""
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        points = points[[3, 1, 0, 2]] * 0.98
        contacts.rigid_contact_point0.assign(points)
        contacts.rigid_contact_point1.assign(points)
        state.body_q.assign([wp.transform(wp.vec3(0.001, 0, 0), wp.quat_identity()), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        np.testing.assert_allclose(patches.view.point_a.numpy()[active], patches.current.center.numpy()[active])
        np.testing.assert_allclose(patches.view.point_b.numpy()[active], patches.current.center.numpy()[active])
        np.testing.assert_allclose(np.linalg.norm(patches.view.phi.numpy()[active], axis=1), 0.001, atol=1.0e-7)
        self.assertTrue(np.all(patches.current.source.numpy()[active] >= 0))

    def test_contact_migration_transports_twist_to_new_lever_arms(self):
        """Preserve a region's twist rather than copying error from old lever arms."""
        points = np.array([[-0.1, 0, 0], [0.1, 0, 0]], dtype=np.float32)
        model, state, contacts, patches = _patch_fixture(points)
        patches.store(state)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.01)
        state.body_q.assign([wp.transform(wp.vec3(0), rotation), wp.transform_identity()])
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        before = patches.view.phi.numpy()[:2].copy()
        self.assertGreater(np.linalg.norm(before), 0.001)
        patches.store(state)
        points *= 0.8
        contacts.rigid_contact_point0.assign([wp.quat_rotate(wp.quat_inverse(rotation), wp.vec3(*p)) for p in points])
        contacts.rigid_contact_point1.assign(points)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        np.testing.assert_allclose(patches.view.phi.numpy()[:2], 0.8 * before, atol=1.0e-7)
        self.assertTrue((patches.current.source.numpy()[:2] >= 0).all())

    def test_short_anchor_span_does_not_extrapolate_twist_to_a_far_contact(self):
        """Carry translation only to a contact far beyond a short anchor span instead of amplifying its noise."""
        # Two anchors 0.1 mm apart whose histories differ by 1 um. A new contact 0.2 m away would take
        # 2000 times that difference as twist; a card-house apex collapsed under the 1 mm such an anchor pulled.
        model, state, contacts, patches = _patch_fixture([[0.0999, 0, 0], [0.1, 0, 0]])
        self.assertEqual(int(np.count_nonzero(patches.current.valid.numpy()[:2])), 2)
        patches.store(state)
        displacement = patches.previous.displacement.numpy()
        displacement[:2] = [[0, 1.0e-6, 0], [0, 0, 0]]
        patches.previous.displacement.assign(displacement)
        points = np.array([[-0.1, 0, 0], [0.1, 0, 0]], dtype=np.float32)
        contacts.rigid_contact_point0.assign(points)
        contacts.rigid_contact_point1.assign(points)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        np.testing.assert_array_equal(patches.current.source.numpy()[:2], [0, 1])
        self.assertEqual(int(patches.current.partner.numpy()[0]), -1)
        self.assertLessEqual(float(np.abs(patches.current.displacement.numpy()[:2]).max()), 1.0e-6)

    def test_coincident_contacts_use_one_anchor(self):
        """Reject duplicate witnesses that would create two coincident friction constraints."""
        _, _, _, patches = _patch_fixture([[0, 0, 0]] * 4)
        self.assertEqual(np.count_nonzero(patches.view.weight.numpy()), 1)
        self.assertEqual(float(patches.view.weight.numpy().sum()), 1.0)

    def test_warmstart_uses_patch_load_when_anchor_normal_is_unloaded(self):
        """Keep a cached tangent supported when other normals carry the load."""
        model, state, contacts, patches = _patch_fixture([[-0.1, 0, 0], [0, 0, 0], [0.1, 0, 0]])
        patches.current.tangent_impulse.assign([[0.8, 0, 0], [0, 0, 0], [0.8, 0, 0]] + [[0, 0, 0]] * 5)
        patches.store(state)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        slots = wp.array([0, 3, 4], dtype=int, device=_DEVICE)
        worlds = wp.zeros(3, dtype=int, device=_DEVICE)
        paths = wp.zeros(3, dtype=int, device=_DEVICE)
        lengths = wp.array([3, 1, 3], dtype=int, device=_DEVICE)
        parents = wp.array([[-1, 0, 0, -1, -1, 4, 4]], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5] * 7], dtype=float, device=_DEVICE)
        impulses = wp.array([[0, 0, 0, 4, 0, 0, 0]], dtype=float, device=_DEVICE)
        wp.launch(
            link_patch_rows,
            dim=3,
            inputs=[contacts.rigid_contact_count, patches.view, worlds, slots, paths, lengths, 0, parents, mu],
            device=_DEVICE,
        )
        wp.launch(
            seed_patch_impulses,
            dim=3,
            inputs=[
                contacts.rigid_contact_count,
                patches.current,
                patches.previous,
                state.body_q,
                worlds,
                slots,
                paths,
                lengths,
                0,
                parents,
                mu,
                impulses,
                1.0,
                1.0,
                wp.full(3, -1, dtype=int, device=_DEVICE),
                wp.full(3, -1, dtype=int, device=_DEVICE),
                wp.zeros(1, dtype=wp.int32, device=_DEVICE),
                1.0,
                wp.zeros(1, dtype=float, device=_DEVICE),
            ],
            device=_DEVICE,
        )
        result = impulses.numpy()[0]
        self.assertAlmostEqual(float(np.linalg.norm(result[1:3])), 0.8)
        self.assertAlmostEqual(float(np.linalg.norm(result[5:7])), 0.8)

    def test_seed_bounds_matched_warmstart_without_patch_history(self):
        """Keep a contact-matched friction seed inside the pooled patch cone on an anchor without patch history."""
        _model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        self.assertEqual(int(patches.current.source.numpy()[0]), -1)
        slots = wp.zeros(1, dtype=int, device=_DEVICE)
        lengths = wp.array([3], dtype=int, device=_DEVICE)
        mu = wp.array([[0.5, 0.25, 0.25] + [0.0] * 5], dtype=float, device=_DEVICE)
        # Cone radius is 0.25 times the region load: 1.0 or 0.0 on the anchor alone, or 0.5 on a linked row 3.
        unlinked = [-1] * 8
        linked = [3, -1, -1, 0] + [-1] * 4
        cases = (
            (unlinked, 1.0, 0.0, (0.15, -0.1), (0.15, -0.1)),
            (unlinked, 1.0, 0.0, (0.3, -0.2), (0.2080, -0.1387)),
            (linked, 0.0, 0.5, (0.3, -0.2), (0.1040, -0.0693)),
            (unlinked, 0.0, 0.0, (0.3, -0.2), (0.0, 0.0)),
        )
        for row_parents, anchor_normal, linked_normal, seeded_tangent, expected_tangent in cases:
            with self.subTest(anchor_normal=anchor_normal, linked_normal=linked_normal, seed=seeded_tangent):
                parents = wp.array([row_parents], dtype=int, device=_DEVICE)
                seeded = [anchor_normal, *seeded_tangent, linked_normal] + [0.0] * 4
                impulses = wp.array([seeded], dtype=float, device=_DEVICE)
                wp.launch(
                    seed_patch_impulses,
                    dim=1,
                    inputs=[
                        contacts.rigid_contact_count,
                        patches.current,
                        patches.previous,
                        state.body_q,
                        slots,
                        slots,
                        slots,
                        lengths,
                        0,
                        parents,
                        mu,
                        impulses,
                        1.0,
                        1.0,
                        wp.full(1, -1, dtype=int, device=_DEVICE),
                        wp.full(1, -1, dtype=int, device=_DEVICE),
                        wp.zeros(1, dtype=wp.int32, device=_DEVICE),
                        1.0,
                        wp.zeros(1, dtype=float, device=_DEVICE),
                    ],
                    device=_DEVICE,
                )
                result = impulses.numpy()[0]
                np.testing.assert_allclose(result[1:3], expected_tangent, atol=1.0e-4)
                np.testing.assert_array_equal(np.delete(result, [1, 2]), np.delete(np.float32(seeded), [1, 2]))

    def test_anchors_without_rows_keep_history(self):
        """Keep a valid anchor and its cached impulse when its region gets no friction rows this step."""
        _model, state, contacts, patches = _patch_fixture([[0, 0, 0]])
        cached = [[0.1, 0.2, 0.0]] + [[0.0, 0.0, 0.0]] * 7
        zeros = wp.zeros(1, dtype=int, device=_DEVICE)
        parents = wp.array([[-1] * 8], dtype=int, device=_DEVICE)
        mu = wp.zeros((1, 8), dtype=float, device=_DEVICE)
        impulses = wp.zeros((1, 8), dtype=float, device=_DEVICE)
        qd = wp.zeros(2, dtype=wp.spatial_vector, device=_DEVICE)
        com = wp.zeros(2, dtype=wp.vec3, device=_DEVICE)
        for slot, length, load, retained in ((-1, 3, 0.0, 1), (0, 1, 2.0, 1), (0, 1, 0.0, 0)):
            with self.subTest(slot=slot, slots_needed=length):
                impulses.assign([[load] + [0.0] * 7])
                patches.current.valid.assign([1] + [0] * 7)
                patches.current.tangent_impulse.assign(cached)
                wp.launch(
                    finish_patch_impulses,
                    dim=1,
                    inputs=[
                        contacts.rigid_contact_count,
                        patches.current,
                        state.body_q,
                        state.body_q,
                        qd,
                        com,
                        wp.zeros(2, dtype=int, device=_DEVICE),
                        None,
                        zeros,
                        wp.array([slot], dtype=int, device=_DEVICE),
                        zeros,
                        wp.array([length], dtype=int, device=_DEVICE),
                        0,
                        parents,
                        mu,
                        impulses,
                        0.005,
                    ],
                    device=_DEVICE,
                )
                self.assertEqual(int(patches.current.valid.numpy()[0]), retained)
                np.testing.assert_array_equal(
                    patches.current.tangent_impulse.numpy()[0], np.asarray(cached[0], dtype=np.float32)
                )

    def test_stationary_history_does_not_accumulate_roundoff(self):
        """Avoid accumulating world round-trip error while a transformed contact remains stationary."""
        model, state, contacts, patches = _patch_fixture([[0.02, -0.03, 0.0]])
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 0.5, 0.8)), 1.1)
        state.body_q.assign([wp.transform(wp.vec3(1.3, -0.7, 2.1), rotation), wp.transform_identity()])
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
        for _ in range(100):
            patches.store(state)
            patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
            self.assertGreaterEqual(int(patches.current.source.numpy()[0]), 0)
            # Each step's world round trip may round in float32 on the device, but the
            # carried displacement must not grow with the number of stationary steps.
            np.testing.assert_allclose(patches.view.phi.numpy()[0], [0.0, 0.0], atol=1.0e-7)

    def test_filtered_members_carry_history_without_starting_it(self):
        """Carry existing anchors through a friction-filtered step with zero weight, and never create new ones."""
        model, state, contacts, patches = _patch_fixture([[-0.05, 0, 0], [0.05, 0, 0]])
        patches.store(state)
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, friction_gap_limit=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 2)
        self.assertTrue((patches.current.source.numpy()[:2] >= 0).all())
        self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)
        patches.previous.valid.zero_()
        patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu, friction_gap_limit=-1.0)
        self.assertEqual(int(patches.current.valid.numpy().sum()), 0)
        self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)


def _run_rolling(
    geometry, device, launches=((0.0, 1, None),), *, friction_anchor_beta=None, segments=64, hz=240, deterministic=False
):
    """Roll one generated wheel per world for one second and average each world's speed over its final quarter.

    Each launch is a ``(phase, direction, mu)`` world: ``phase`` turns the wheel about its axle [rad] before launch,
    which selects the facet it first lands on, and ``mu`` overrides the default friction coefficient unless ``None``.
    Returns ``(pose, velocity, mean_velocity)`` per launch.
    """
    builder = newton.ModelBuilder()
    mesh = newton.Mesh.create_cylinder(radius=0.05, half_height=0.025, segments=segments)
    for phase, _direction, mu in launches:
        shape_kwargs = {} if mu is None else {"cfg": newton.ModelBuilder.ShapeConfig(mu=mu)}
        builder.begin_world()
        builder.add_ground_plane(**shape_kwargs)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(phase))
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.05), rotation))
        if geometry == "sphere":
            builder.add_shape_sphere(body, radius=0.05, **shape_kwargs)
        elif geometry in ("mesh", "convex_hull"):
            getattr(builder, "add_shape_" + geometry)(body, mesh=mesh, **shape_kwargs)
        else:
            rotation = wp.quat_from_axis_angle(wp.vec3(1, 0, 0), np.pi / 2)
            add_shape = getattr(builder, "add_shape_" + geometry)
            add_shape(body, radius=0.05, half_height=0.025, xform=wp.transform(wp.vec3(0), rotation), **shape_kwargs)
        builder.end_world()
    model = builder.finalize(device=device)
    kwargs = {} if friction_anchor_beta is None else {"friction_anchor_beta": friction_anchor_beta}
    solver = newton.solvers.SolverSteel(model, **kwargs)
    pipeline = newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN if deterministic else wp.DeterministicMode.NOT_GUARANTEED
    )
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    s0.joint_qd.assign(np.ravel([[direction, 0, 0, 0, 20 * direction, 0] for _phase, direction, _mu in launches]))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    control = model.control()
    final_velocity = []
    for step in range(hz):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 1.0 / hz)
        s0, s1 = s1, s0
        if step >= 3 * hz // 4:
            # CPU arrays expose their buffer; copy before the states swap.
            final_velocity.append(s0.body_qd.numpy().copy())
    poses, velocities, mean_velocities = s0.body_q.numpy(), s0.body_qd.numpy(), np.mean(final_velocity, axis=0)
    return [(poses[i], velocities[i], mean_velocities[i]) for i in range(len(launches))]


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionRolling(unittest.TestCase):
    """Rolling, resting and twisting bodies under default patch friction."""

    def test_default_friction_preserves_free_rolling(self):
        """Match velocity-only free rolling without adding a persistent rearward friction force."""
        device = _DEVICE
        for geometry in ("sphere", "capsule", "cylinder", "mesh", "convex_hull"):
            results = []
            # Isolate displacement persistence from row reduction on faceted
            # wheels: a negligible positive gain keeps the same patch rows with
            # effectively no positional correction. The separate tessellation
            # matrix compares default patches against full point friction.
            reference_beta = 1.0e-8 if geometry in ("mesh", "convex_hull") else 0.0
            # At 240 Hz the 64-facet wheel advances almost one facet per step.
            # Resolve facet crossings for this strict persistence comparison;
            # the tessellation matrix below retains the coarse-timestep cases.
            hz = 1920 if geometry in ("mesh", "convex_hull") else 240
            for kwargs in ({"friction_anchor_beta": reference_beta}, {}):
                (result,) = _run_rolling(geometry, device, hz=hz, deterministic=True, **kwargs)
                self.assertTrue(all(np.isfinite(value).all() for value in result))
                results.append(result)
            with self.subTest(geometry=geometry):
                reference, actual = results
                self.assertAlmostEqual(float(actual[0][0]), float(reference[0][0]), delta=0.01)
                # Patch rows on a faceted wheel wobble laterally (the point-friction wheel stays within
                # 0.3 mm); keep the lateral error inside the tessellation matrix's 3% travel bound.
                lateral_bound = 0.02 if geometry in ("mesh", "convex_hull") else 0.01
                self.assertLess(abs(float(actual[0][1] - reference[0][1])), lateral_bound)
                # Facet impacts lose energy even without positional correction;
                # compare averaged speed rather than individual impact phases.
                self.assertAlmostEqual(float(actual[2][0]), float(reference[2][0]), delta=0.02)
                self.assertAlmostEqual(float(actual[2][4]), float(reference[2][4]), delta=0.4)
                self.assertLess(abs(float(actual[2][1])), 0.01)
                if geometry not in ("mesh", "convex_hull"):
                    self.assertAlmostEqual(float(actual[1][0]), float(reference[1][0]), delta=0.01)
                    self.assertAlmostEqual(float(actual[1][4]), float(reference[1][4]), delta=0.2)
                    self.assertGreater(float(actual[1][0]), 0.9)
                    self.assertLess(abs(float(actual[1][0] - 0.05 * actual[1][4])), 0.01)

    def test_faceted_rolling_across_tessellation_direction_and_timestep(self):
        """Bound patch approximation error across coarse and fine faceted wheels."""
        device = _DEVICE
        # A coarse-timestep wheel bounces from facet to facet, so one trajectory is
        # chaotic: the starting facet, or a round-off change in contact order, moves
        # its one-second travel by centimetres, for point friction as much as for
        # patches. Fix the contact order and compare the means over evenly spaced
        # starting facet phases, so each case checks the approximation rather than
        # one draw of that spread. Phases and directions run as worlds of one model.
        phase_count = 4
        directions = (-1, 1)
        for geometry in ("mesh", "convex_hull"):
            for segments in (32, 64, 128):
                phases = [2.0 * np.pi / segments * k / phase_count for k in range(phase_count)]
                launches = [(phase, direction, None) for direction in directions for phase in phases]
                # Frictionless wheels launched forward must fail the same travel bound.
                controls = [(phase, 1, 0.0) for phase in phases]
                for hz in (120, 240):
                    case = {"segments": segments, "hz": hz, "deterministic": True}
                    references = _run_rolling(geometry, device, launches, friction_anchor_beta=0.0, **case)
                    actuals = _run_rolling(geometry, device, launches + controls, **case)
                    for i, direction in enumerate(directions):
                        runs = slice(i * phase_count, (i + 1) * phase_count)
                        reference = [np.mean([r[k] for r in references[runs]], axis=0) for k in range(3)]
                        actual = [np.mean([a[k] for a in actuals[runs]], axis=0) for k in range(3)]
                        with self.subTest(geometry=geometry, segments=segments, hz=hz, direction=direction):
                            for result in actuals[runs]:
                                self.assertTrue(all(np.isfinite(value).all() for value in result))
                            # A two-location friction wrench approximates the
                            # per-contact reference. Bound its one-second travel
                            # error to 3% and mean speed error to 6% of launch speed;
                            # include lateral motion so steering errors cannot hide.
                            self.assertLess(np.max(np.abs(actual[0][:2] - reference[0][:2])), 0.03)
                            self.assertLess(abs(float(actual[2][0] - reference[2][0])), 0.06)
                            # Facet rocking can change the phase of lateral
                            # oscillations; bound their absolute speed as well
                            # as the lateral displacement checked above.
                            self.assertLess(abs(float(actual[2][1])), 0.05)
                            # Same 6% margin on the 20 rad/s launch spin.
                            self.assertLess(abs(float(actual[2][4] - reference[2][4])), 1.2)
                        if direction == 1:
                            control = np.mean([a[0] for a in actuals[-phase_count:]], axis=0)
                            with self.subTest(geometry=geometry, segments=segments, hz=hz, control="frictionless"):
                                self.assertGreater(np.max(np.abs(control[:2] - reference[0][:2])), 0.03)

    def test_default_friction_keeps_a_box_stack_at_rest(self):
        """Settle an ordinary stack without grasp-specific settings or anchor opt-in."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        for height in (0.05, 0.151, 0.252):
            body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, height), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model)
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        control = model.control()
        for _ in range(240):
            s0.clear_forces()
            pipeline.collide(s0, contacts)
            solver.step(s0, s1, control, contacts, 1.0 / 240.0)
            s0, s1 = s1, s0
        poses, velocities = s0.body_q.numpy(), s0.body_qd.numpy()
        self.assertTrue(np.isfinite(poses).all() and np.isfinite(velocities).all())
        np.testing.assert_allclose(poses[:, 2], [0.05, 0.15, 0.25], atol=0.005)
        self.assertLess(float(np.max(np.abs(poses[:, :2]))), 0.005)
        self.assertLess(float(np.max(np.linalg.norm(velocities[:, :3], axis=1))), 0.05)
        self.assertGreater(np.count_nonzero(solver._friction_patches.previous.valid.numpy()), 0)

    def test_patch_resists_twist_and_releases_above_its_limit(self):
        """Resist a static yaw torque with separated anchors, but permit a larger torque to spin."""
        device = _DEVICE
        for torque in (0.2, 1.0):
            with self.subTest(torque=torque), wp.ScopedDevice(device):
                builder = newton.ModelBuilder()
                builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
                body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
                builder.add_shape_box(
                    body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(density=125, mu=0.5)
                )
                model = builder.finalize()
                solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, iterations=64)
                pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
                contacts = pipeline.contacts()
                s0, s1 = model.state(), model.state()
                control = model.control()
                for _ in range(100):
                    s0.body_f.assign([[0, 0, 0, 0, 0, torque]])
                    pipeline.collide(s0, contacts)
                    solver.step(s0, s1, control, contacts, 0.005)
                    s0, s1 = s1, s0
                angular_speed = abs(float(s0.body_qd.numpy()[0, 5]))
                self.assertTrue(np.isfinite(s0.body_q.numpy()).all())
                if torque == 0.2:
                    self.assertLess(angular_speed, 0.01)
                    self.assertLess(abs(float(s0.body_q.numpy()[0, 5])), 0.01)
                else:
                    self.assertGreater(angular_speed, 1.0)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionGraspHistory(unittest.TestCase):
    """Patch history through grasps, geometry edits, resets and friction notifications."""

    def test_curved_grasp_preserves_history_under_small_disturbances(self):
        """Bound held sphere/capsule drift despite repeated small relative rotations."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            for geometry in ("sphere", "capsule"):
                drifts = []
                for enabled in (False, True):
                    model, jaws, obj = _build_v_jaws(5.0, geometry)
                    # Four iterations leave point friction under-converged on curved contacts.
                    kwargs = dict(_SQUEEZE_SOLVER, iterations=4)
                    if not enabled:
                        kwargs["friction_anchor_beta"] = 0.0
                    solver = newton.solvers.SolverSteel(model, **kwargs)
                    pipeline = newton.CollisionPipeline(model, rigid_contact_max=256, broad_phase="nxn")
                    contacts = pipeline.contacts()
                    s0, s1 = model.state(), model.state()
                    control = model.control()
                    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
                    relative_height = []
                    retained = []
                    for step in range(600):
                        if step >= 100:
                            # External pose disturbances exercise history through
                            # normal changes, even when stiction resists the torque.
                            q = s0.joint_q.numpy()
                            angle = 2.0e-4 * (np.sin(step * 0.07) - np.sin((step - 1) * 0.07))
                            q[-4:] = np.asarray(
                                wp.quat_from_axis_angle(wp.vec3(0, 1, 0), float(angle)) * wp.quat(*q[-4:])
                            )
                            s0.joint_q.assign(q)
                            newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
                        pipeline.collide(s0, contacts)
                        s0.clear_forces()
                        force = s0.body_f.numpy()
                        force[obj, 4] = 2.0e-4 * np.sin(step * 0.07)
                        s0.body_f.assign(force)
                        solver.step(s0, s1, control, contacts, 0.005)
                        s0, s1 = s1, s0
                        pose = s0.body_q.numpy()
                        self.assertTrue(np.isfinite(pose).all())
                        relative_height.append(pose[obj, 2] - pose[jaws[0], 2])
                        if enabled and step >= 100:
                            retained.append(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0) >= 2)
                    drifts.append(float(np.ptp(relative_height[100:])))
                    if enabled:
                        with self.subTest(geometry=geometry):
                            self.assertGreater(np.mean(retained), 0.8)
                            self.assertLess(drifts[-1], 1.0e-4)
                with self.subTest(geometry=geometry):
                    # Anchoring must at least halve the anchor-free drift.
                    self.assertGreater(drifts[0], 2 * drifts[1])

    def test_default_patch_friction_and_explicit_opt_out(self):
        """Build persistent patches by default while retaining an explicit velocity-only opt-out."""
        device = _DEVICE
        for kwargs, enabled in (({}, True), ({"friction_anchor_beta": 0.0}, False)):
            with self.subTest(enabled=enabled):
                _, solver, _, step = _ground_box(device, **kwargs)
                for _ in range(3):
                    step()
                self.assertEqual(solver._friction_anchors_enabled, enabled)
                if enabled:
                    self.assertAlmostEqual(solver.friction_anchor_beta, 0.2)
                    self.assertEqual(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0), 2)
                else:
                    self.assertFalse(hasattr(solver._friction_patches, "fixed_normal"))

    def test_rocking_cube_assigns_friction_only_to_supported_edge(self):
        """Retire the lifted face anchor before building rows for a cube resting on one edge."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.rigid_gap = 1.0e-4
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_gap_gate=1.0e-4)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        self.assertEqual(np.count_nonzero(solver._friction_patches.previous.valid.numpy()), 2)
        rotation = wp.quat_from_axis_angle(wp.vec3(0, 1, 0), -np.pi / 60.0)
        translation = wp.vec3(-0.1, 0, 0) - wp.quat_rotate(rotation, wp.vec3(-0.1, 0, -0.1))
        transform = np.array([*translation, *rotation], dtype=np.float32)
        s1.joint_q.assign(transform)
        newton.eval_fk(model, s1.joint_q, s1.joint_qd, s1)
        pipeline.collide(s1, contacts)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        active = patches.view.weight.numpy() > 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_allclose(patches.current.anchor_a.numpy()[active, 0], -0.1, atol=1.0e-6)

    def test_shape_translation_retires_anchors_outside_new_geometry(self):
        """Retire the old contact footprint after changing a shape's local transform."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        contacts = pipeline.contacts()
        s0, s1 = model.state(), model.state()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        self.assertGreater(np.count_nonzero(patches.previous.valid.numpy()), 0)

        transforms = model.shape_transform.numpy()
        transforms[box, 0] = 1.0
        model.shape_transform.assign(transforms)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        pipeline.collide(s1, contacts)
        patches.build(model, s1, contacts, shape_material_mu=model.shape_material_mu)
        active = patches.current.valid.numpy() != 0
        self.assertEqual(np.count_nonzero(active), 2)
        np.testing.assert_array_equal(patches.current.source.numpy()[active], [-1, -1])
        local_x = patches.current.anchor_a.numpy()[active, 0]
        self.assertTrue(np.all(local_x >= 0.89), "friction still acts on the removed x=-0.1..0.1 footprint")

    def test_rejected_contact_history_keeps_correct_reset_world(self):
        """Keep world ownership valid when contact order changes and normal gates reject rows."""
        device = _DEVICE
        template = newton.ModelBuilder()
        template.add_ground_plane()
        body = template.add_body()
        template.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        builder = newton.ModelBuilder()
        builder.replicate(template, 2)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_gap_gate=0.001)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=2).contacts()
        shape_body = model.shape_body.numpy()
        boxes = np.flatnonzero(shape_body >= 0)
        grounds = np.flatnonzero(shape_body < 0)
        contacts.rigid_contact_count.assign([2])
        contacts.rigid_contact_shape0.assign(boxes)
        contacts.rigid_contact_shape1.assign(grounds)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 2)
        contacts.rigid_contact_point0.zero_()
        contacts.rigid_contact_point1.zero_()
        s0, s1 = model.state(), model.state()
        solver.step(s0, s1, model.control(), contacts, 0.005)
        patches = solver._friction_patches
        self.assertEqual(int(patches.previous.valid.numpy().sum()), 2)

        contacts.rigid_contact_shape0.assign(boxes[::-1].copy())
        contacts.rigid_contact_shape1.assign(grounds[::-1].copy())
        lifted = s1.joint_q.numpy().reshape(2, 7)
        lifted[:, 2] += 0.002
        s1.joint_q.assign(lifted.ravel())
        newton.eval_fk(model, s1.joint_q, s1.joint_qd, s1)
        solver.step(s1, s0, model.control(), contacts, 0.005)
        self.assertTrue((solver._contact_slot.numpy()[:2] == -1).all())
        bodies = patches.previous.body_a.numpy()[:2]
        worlds = model.body_world.numpy()[bodies]
        np.testing.assert_array_equal(np.sort(worlds), [0, 1])
        solver.reset(s0, wp.array([True, False, False], dtype=bool, device=device))
        valid = patches.previous.valid.numpy()[:2]
        np.testing.assert_array_equal(valid, (worlds != 0).astype(np.int32))

    def test_shape_updates_refresh_geometry_and_keep_history(self):
        """Refresh broadphase bounds without discarding anchors on unchanged geometry."""
        builder = newton.ModelBuilder()
        body = builder.add_body()
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=_DEVICE)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        patches = solver._friction_patches
        radius = patches.body_radius.numpy().copy()
        patches.previous.valid.fill_(1)
        model.shape_collision_radius.assign(model.shape_collision_radius.numpy() * 2)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        np.testing.assert_allclose(patches.body_radius.numpy(), 2 * radius)
        self.assertEqual(np.count_nonzero(patches.previous.valid.numpy()), patches.previous.valid.shape[0])

    def test_gap_filtered_step_keeps_anchor_history(self):
        """Carry a region's anchors through a step in which the gap filter removes every friction row."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            _model, solver, _contacts, step = _ground_box(device, contact_friction_gap_max=0.001)
            patches = solver._friction_patches
            for _ in range(40):
                step()
            self.assertGreater(int((patches.current.source.numpy() >= 0).sum()), 0)
            solver.contact_friction_gap_max = -1.0
            step()
            self.assertEqual(float(patches.view.weight.numpy().max()), 0.0)
            self.assertGreater(int(patches.previous.valid.numpy().sum()), 0)
            solver.contact_friction_gap_max = 0.001
            step()
            weights = patches.view.weight.numpy()
            sources = patches.current.source.numpy()
            self.assertGreater(int(((weights > 0) & (sources >= 0)).sum()), 0)

    def test_notified_friction_edits_reach_the_patch_builder(self):
        """Build patches from notified friction edits, in place or replaced, in eager and captured steps."""
        for replace in (False, True):
            for capture in (False, True):
                with self.subTest(replace=replace, capture=capture), wp.ScopedDevice(_DEVICE):
                    _check_notified_friction_edit(self, _DEVICE, replace, capture)


@unittest.skipUnless(wp.is_cuda_available(), "SolverSteel requires CUDA")
class TestSteelFrictionAnchorSelection(unittest.TestCase):
    """Anchor selection, friction rows and reported contact forces of patch friction."""

    def test_anchor_selection_respects_contact_gap_filters(self):
        """Keep filtered extreme points from removing friction from a loaded middle contact."""
        for gate in ("contact_friction_gap_max", "contact_gap_gate"):
            with self.subTest(gate=gate), wp.ScopedDevice(_DEVICE):
                builder = newton.ModelBuilder()
                ground = builder.add_ground_plane()
                body = builder.add_body()
                box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                model = builder.finalize()
                solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, **{gate: 0.001})
                contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
                contacts.rigid_contact_count.assign([3])
                contacts.rigid_contact_shape0.assign([box] * 3)
                contacts.rigid_contact_shape1.assign([ground] * 3)
                contacts.rigid_contact_point0.assign([[-0.08, 0, 0.002], [0, 0, 0], [0.08, 0, 0.002]])
                contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
                contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
                solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
                rows = solver._mf_row_type.numpy()[0, : solver._mf_constraint_count.numpy()[0]]
                self.assertEqual(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_FRICTION), 2)
                np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])

    def test_cuda_planar_patch_reduces_friction_rows(self):
        """Retain a box face's four normals while using only two friction anchors."""
        with wp.ScopedDevice(_DEVICE):
            builder = newton.ModelBuilder()
            builder.add_ground_plane()
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
            model = builder.finalize()
            solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, articulation_constraint_max=64)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, contact_matching="latest")
            contacts = pipeline.contacts()
            state = model.state()
            pipeline.collide(state, contacts)
            solver.step(state, model.state(), model.control(), contacts, 0.005)
            rows = np.concatenate(
                [
                    solver._row_type.numpy()[0, : solver._constraint_count.numpy()[0]],
                    solver._mf_row_type.numpy()[0, : solver._mf_constraint_count.numpy()[0]],
                ]
            )
            normals = int(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_CONTACT))
            friction = int(np.count_nonzero(rows == PGS_CONSTRAINT_TYPE_FRICTION))
            self.assertEqual(normals, 4)
            self.assertEqual(friction, 4)

    def test_contact_churn_reports_linear_force_but_not_a_wrench(self):
        """Compare the linear export with solved rows under an off-centre load after churn."""
        device = _DEVICE
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize(device=device)
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, iterations=64)
        # A pipeline publishes the contact capacity; the contacts are written by hand and never collided.
        contacts = newton.CollisionPipeline(model, rigid_contact_max=4, soft_contact_max=0).contacts()
        contacts.rigid_contact_count.assign([4])
        contacts.rigid_contact_shape0.assign([box] * 4)
        contacts.rigid_contact_shape1.assign([ground] * 4)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 4)
        points = np.array([[-0.1, -0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [0.1, 0.1, 0]], dtype=np.float32)
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        s0, s1 = model.state(), model.state()
        dt = 0.005
        solver.step(s0, s1, model.control(), contacts, dt)
        points[:, :2] *= 0.8
        contacts.rigid_contact_point0.assign(points + np.array([0, 0, -0.1], dtype=np.float32))
        contacts.rigid_contact_point1.assign(points)
        # The x force and z torque correspond to an off-centre tangential load.
        s1.body_f.assign([[1, 0, 0, 0, 0, 0.05]])
        observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
        solver.step(s1, s0, model.control(), contacts, dt, observables=observables)
        self.assertGreater(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0), 0)
        count = int(solver._mf_constraint_count.numpy()[0])
        self.assertTrue(np.all(solver._contact_path.numpy()[:4] == 1))
        solved = np.einsum("ij,i->j", solver._mf_J_a.numpy()[0, :count], solver._mf_impulses.numpy()[0, :count]) / dt
        self.assertGreater(np.linalg.norm(solved[3:]), 0.01, "fixture must exercise a nonzero contact moment")
        reported = observables.contact_f.numpy().sum(axis=0)
        np.testing.assert_allclose(reported[:3], solved[:3], atol=1.0e-4)
        # Torque is explicitly unsupported by this export, including on the base
        # branch. Preserve that limitation visibly instead of asserting a wrench.
        np.testing.assert_array_equal(reported[3:], [0, 0, 0])

    def test_contact_forces_report_per_row_normal_load(self):
        """Report each contact's own normal force so a resting box's contact forces sum to its weight."""
        device = _DEVICE
        with wp.ScopedDevice(device):
            model, solver, contacts, step = _ground_box(device)
            observables = solver.observables({newton.solvers.SolverBase.ObservableKind.CONTACT_F}, contacts=contacts)
            for _ in range(100):
                step(observables)
            count = int(contacts.rigid_contact_count.numpy()[0])
            forces = observables.contact_f.numpy()[:count, :3]
        weight = float(model.body_mass.numpy()[0]) * 9.81
        self.assertGreaterEqual(count, 3)
        self.assertAlmostEqual(float(abs(forces[:, 2].sum())), weight, delta=0.05 * weight)
        self.assertLess(float(np.abs(forces[:, 2]).max()), weight)


def test_separated_contacts_of_a_touching_pair_hold_no_anchors(test, device):
    """Place friction only on the touching contact when its neighbours are separated inside the gap limit."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_friction_gap_max=0.005)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.004], [0, 0, 0], [0.08, 0, 0.004]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])


def test_lifted_contacts_on_same_witness_plane_hold_no_anchors(test, device):
    """Keep contacts sharing a flat witness surface in one region even when separation exceeds the midpoint band."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        # Ends lifted 8 mm (> 0.04 * r) share the z=0 ground witness plane with the touching center contact.
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.008], [0, 0, 0], [0.08, 0, 0.008]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0, 1, 0])

        # Contacts on a genuinely stepped witness plane (z=0.02) remain a separate region.
        contacts.rigid_contact_point0.assign([[-0.08, 0, 0.02], [0, 0, 0], [0.08, 0, 0.02]])
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0.02], [0, 0, 0], [0.08, 0, 0.02]])
        solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
        np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], [0.5, 1.0, 0.5])


def test_band_boundary_contacts_group_alike_on_every_device(test, device):
    """Split two contacts a rounding step from the coplanarity band edge alike on every device and flood path."""
    f = np.float32
    n = np.array([0.6, 0, 0.8], dtype=f)
    m0 = np.zeros(3, dtype=f)
    m1 = np.nextafter(f(0.014), f(np.inf)) * n - f(0.05) * np.array([0.8, 0, -0.6], dtype=f)
    pa = np.stack([m0 + f(0.005) * n, m1 + f(0.015) * n])
    pb = np.stack([m0 - f(0.005) * n, m1 - f(0.015) * n])
    # Far, mutually separate fillers push the pair past the warp flood's contact threshold.
    for fillers in (0, 31):
        far = np.array([[10.0 + i, 0, 0] for i in range(fillers)], dtype=f).reshape(-1, 3)
        points0 = np.concatenate([pa, far + f(0.001) * n])
        points1 = np.concatenate([pb, far - f(0.001) * n])
        normals = np.tile(-n, (len(points1), 1))
        model, state, contacts, patches = _patch_fixture(points1, normals=normals, device=device)
        contacts.rigid_contact_point0.assign(points0)
        for device_flood in (True, False):
            with test.subTest(fillers=fillers, device_flood=device_flood):
                patches.device_flood = device_flood
                patches.build(model, state, contacts, shape_material_mu=model.shape_material_mu)
                np.testing.assert_array_equal(patches.current.owner.numpy()[:2], [0, 1])
                np.testing.assert_array_equal(patches.view.weight.numpy()[:2], [1, 1])


def test_separated_contacts_without_touch_keep_nearest_anchors(test, device):
    """Keep friction on the nearest contacts of a region that is only speculatively in contact."""
    with wp.ScopedDevice(device):
        builder = newton.ModelBuilder()
        ground = builder.add_ground_plane()
        body = builder.add_body()
        box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
        model = builder.finalize()
        solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2, contact_friction_gap_max=0.005)
        contacts = newton.CollisionPipeline(model, rigid_contact_max=3).contacts()
        contacts.rigid_contact_count.assign([3])
        contacts.rigid_contact_shape0.assign([box] * 3)
        contacts.rigid_contact_shape1.assign([ground] * 3)
        contacts.rigid_contact_point1.assign([[-0.08, 0, 0], [0, 0, 0], [0.08, 0, 0]])
        contacts.rigid_contact_normal.assign([[0, 0, -1]] * 3)
        # The touching tolerance of this box is about 1.7 mm: the nearest contacts lie beyond
        # it and keep friction, and contacts beyond it from the nearest lose it.
        for gaps, weights in (([0.0003, 0.004, 0.0003], [0.5, 0, 0.5]), ([0.0049, 0.003, 0.0049], [0, 1, 0])):
            with test.subTest(gaps=gaps):
                contacts.rigid_contact_point0.assign([[-0.08, 0, gaps[0]], [0, 0, gaps[1]], [0.08, 0, gaps[2]]])
                solver.step(model.state(), model.state(), model.control(), contacts, 0.005)
                np.testing.assert_allclose(solver._friction_patches.view.weight.numpy()[:3], weights)


def test_separated_region_leaves_touching_anchor_history(test, device):
    """Carry a touching anchor's displacement past a separated region of the same pair that is seeded first."""
    builder = newton.ModelBuilder()
    ground = builder.add_ground_plane()
    body = builder.add_body()
    box = builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    contacts = newton.CollisionPipeline(model, rigid_contact_max=2).contacts()
    contacts.rigid_contact_shape0.assign([box] * 2)
    contacts.rigid_contact_shape1.assign([ground] * 2)
    contacts.rigid_contact_normal.assign([[0, 0, -1]] * 2)
    contacts.rigid_contact_count.assign([1])
    contacts.rigid_contact_point0.zero_()
    contacts.rigid_contact_point1.zero_()
    s0, s1 = model.state(), model.state()
    solver.step(s0, s1, model.control(), contacts, 0.005)
    patches = solver._friction_patches
    anchor = int(np.flatnonzero(patches.previous.valid.numpy())[0])
    displacement = patches.previous.displacement.numpy()
    displacement[anchor] = [1.0e-3, 0.0, 0.0]
    patches.previous.displacement.assign(displacement)

    # Contact 0 is 10 mm off the ground: a region of its own, seeded before the touching contact 1,
    # with friction rows inside the friction gap limit and without them beyond it.
    contacts.rigid_contact_count.assign([2])
    contacts.rigid_contact_point0.assign([[0.05, 0, 0.01], [0, 0, 0]])
    contacts.rigid_contact_point1.assign([[0.05, 0, 0], [0, 0, 0]])
    for friction_gap_limit in (math.inf, 0.005):
        with test.subTest(friction_gap_limit=friction_gap_limit):
            patches.build(
                model,
                s1,
                contacts,
                shape_material_mu=model.shape_material_mu,
                friction_gap_limit=friction_gap_limit,
            )
            np.testing.assert_array_equal(patches.current.source.numpy()[:2], [-1, anchor])
            np.testing.assert_allclose(patches.current.displacement.numpy()[1, :2], [1.0e-3, 0.0], atol=1.0e-6)


@wp.kernel(enable_backward=False, module="unique")
def _anchor_momentum_probe(beta: wp.array[float]):
    # Orthogonal residuals of equal norm at a loaded equilibrium. The retained
    # tangential impulse contributes the same component to both directions.
    i = wp.tid()
    residual_sq = 1.0 / 1048576.0
    anchor_sq = float(i) * 15.0 * residual_sq
    beta[i] = momentum_beta(4, 0.0, residual_sq, residual_sq, 0.0, 0.0, anchor_sq)


def test_anchor_traction_regularizes_momentum(test, device):
    """Isolate the traction term from the device-dependent stability of a stack of cards."""
    beta = wp.empty(2, dtype=float, device=device)
    wp.launch(_anchor_momentum_probe, dim=2, outputs=[beta], device=device)
    # At age four the scheduled beta is 1/2. The cosine is zero without
    # traction and 15/16 with it. Both results are exact in float32.
    np.testing.assert_array_equal(beta.numpy(), [0.0, 0.5 * (15.0 / 16.0) ** 2])


class TestSteelFrictionAnchorGaps(unittest.TestCase):
    pass


for _fn in (
    test_anchor_traction_regularizes_momentum,
    test_separated_contacts_of_a_touching_pair_hold_no_anchors,
    test_lifted_contacts_on_same_witness_plane_hold_no_anchors,
    test_band_boundary_contacts_group_alike_on_every_device,
    test_separated_contacts_without_touch_keep_nearest_anchors,
    test_separated_region_leaves_touching_anchor_history,
):
    add_function_test(TestSteelFrictionAnchorGaps, _fn.__name__, _fn, devices=get_test_devices())


def _cylinder_on_ground(device, velocity=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)):
    """A cylinder standing on the ground plane: collision gives three rim contacts, an isotropic footprint."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()))
    builder.add_shape_cylinder(body, radius=0.05, half_height=0.02, cfg=cfg)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    solver._default_angular_damping.fill_(0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    for _ in range(12):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 240.0)
        states.reverse()
    states[0].joint_qd.assign(np.array(velocity, dtype=np.float32))
    states[0].body_qd.assign(np.array([velocity], dtype=np.float32))
    return model, solver, pipeline, contacts, states


def test_isotropic_footprint_anchors_straddle_the_centroid(test, device):
    """Put an odd footprint's two anchors on a line through its contacts' centroid."""
    _model, solver, pipeline, contacts, states = _cylinder_on_ground(device)
    pipeline.collide(states[0], contacts)
    solver.step(states[0], states[1], _model.control(), contacts, 1.0 / 240.0)
    count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertEqual(count, 3)
    weights = solver._friction_patches.view.weight.numpy()[:count]
    anchors = solver._friction_patches.view.point_a.numpy()[:count][weights > 0.0]
    test.assertEqual(len(anchors), 2)
    centroid = np.mean(contacts.rigid_contact_point1.numpy()[:count], axis=0)
    np.testing.assert_allclose(anchors.mean(axis=0)[:2], centroid[:2], atol=1.0e-6)


def test_cylinder_pushed_straight_slides_without_spin(test, device):
    """A cylinder sliding on its face decelerates at mu g and gains no spin about the normal."""
    model, solver, pipeline, contacts, states = _cylinder_on_ground(device, velocity=(0.5, 0, 0, 0, 0, 0))
    steps = 6
    for _ in range(steps):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 240.0)
        states.reverse()
    qd = states[0].body_qd.numpy()[0]
    deceleration = (0.5 - qd[0]) / (steps / 240.0)
    test.assertAlmostEqual(deceleration / (0.5 * 9.81), 1.0, delta=0.01)
    test.assertLess(abs(qd[1]), 1.0e-4)
    # Off-centre chord anchors spun it to -0.88 rad/s within these 25 ms and pushed it sideways.
    test.assertLess(abs(qd[5]), 1.0e-3)


def test_square_footprint_anchors_stay_at_its_corners(test, device):
    """A box face's diagonal corner pair already straddles the centroid and keeps its contact points."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    pipeline.collide(s0, contacts)
    solver.step(s0, s1, model.control(), contacts, 1.0 / 240.0)
    count = int(contacts.rigid_contact_count.numpy()[0])
    weights = solver._friction_patches.view.weight.numpy()[:count]
    anchors = solver._friction_patches.view.point_a.numpy()[:count][weights > 0.0]
    corners = contacts.rigid_contact_point1.numpy()[:count][weights > 0.0]
    np.testing.assert_array_equal(anchors[:, :2], corners[:, :2])
    np.testing.assert_allclose(anchors[0, :2], -anchors[1, :2])


class TestSteelFrictionAnchorCentering(unittest.TestCase):
    pass


for _fn in (
    test_isotropic_footprint_anchors_straddle_the_centroid,
    test_cylinder_pushed_straight_slides_without_spin,
    test_square_footprint_anchors_stay_at_its_corners,
):
    add_function_test(TestSteelFrictionAnchorCentering, _fn.__name__, _fn, devices=get_test_devices())


def _end_loaded_plate(device, gravity=(0.0, 0.0, -9.81), velocity=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)):
    """A light 1 m x 0.1 m plate with a heavy block at its +x end, flat on the ground: its center of pressure is
    0.43 m from the middle of its footprint, where equal anchor shares put the friction resultant."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=gravity)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.02), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.5, hy=0.05, hz=0.02, cfg=newton.ModelBuilder.ShapeConfig(density=100.0, mu=0.5))
    builder.add_shape_box(
        body,
        xform=wp.transform(wp.vec3(0.45, 0.0, 0.0), wp.quat_identity()),
        hx=0.05,
        hy=0.05,
        hz=0.02,
        cfg=newton.ModelBuilder.ShapeConfig(density=20000.0, mu=0.5),
    )
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    states[0].joint_qd.assign(np.array(velocity, dtype=np.float32))
    newton.eval_fk(model, model.joint_q, states[0].joint_qd, states[0])
    return model, solver, pipeline, contacts, states


def _yaw_degrees(q):
    return math.degrees(2.0 * math.atan2(float(q[5]), float(q[6])))


def test_end_loaded_body_slides_without_turning(test, device):
    """A pure slide stays a pure slide: friction acts at the center of pressure, under the center of mass."""
    model, solver, pipeline, contacts, states = _end_loaded_plate(device, velocity=(0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
    for _ in range(15):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 60.0)
        states.reverse()
    q = states[0].body_q.numpy()[0]
    # Equal shares turned it 9.8 deg in these 0.25 s.
    test.assertLess(abs(_yaw_degrees(q)), 0.05)
    test.assertLess(abs(float(q[0])), 1.0e-4)


def test_end_loaded_body_holds_on_a_slope(test, device):
    """Hold an end-loaded body on a slope at 0.8 of the friction angle, as Coulomb friction does."""
    slope = math.atan(0.8 * 0.5)
    gravity = (0.0, -9.81 * math.sin(slope), -9.81 * math.cos(slope))
    model, solver, pipeline, contacts, states = _end_loaded_plate(device, gravity=gravity)
    for _ in range(60):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 60.0)
        states.reverse()
    q = states[0].body_q.numpy()[0]
    # Equal shares cap the loaded end at mu N / 2: it slid 0.29 m in this second, from 0.54 of the friction angle.
    test.assertLess(abs(float(q[1])), 1.0e-4)
    test.assertLess(abs(_yaw_degrees(q)), 0.01)


def test_end_loaded_anchor_shares_follow_the_center_of_pressure(test, device):
    """Split the region's budget by the lever rule at the center of pressure; a symmetric box keeps equal shares."""
    model, solver, pipeline, contacts, states = _end_loaded_plate(device)
    for _ in range(3):
        pipeline.collide(states[0], contacts)
        solver.step(states[0], states[1], model.control(), contacts, 1.0 / 60.0)
        states.reverse()
    count = int(contacts.rigid_contact_count.numpy()[0])
    weights = solver._friction_patches.view.weight.numpy()[:count]
    shares = solver._friction_patches.view.share.numpy()[:count][weights > 0.0]
    anchors = solver._friction_patches.view.point_a.numpy()[:count][weights > 0.0]
    com_x = float(model.body_com.numpy()[0][0])
    test.assertAlmostEqual(float(shares.sum()), 1.0, places=6)
    # The shares' lever-rule point along the plate is the center of mass.
    np.testing.assert_allclose(float(shares @ anchors[:, 0]), com_x, atol=1.0e-3)

    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.add_ground_plane()
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, friction_anchor_beta=0.2)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    s0, s1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    for _ in range(3):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 1.0 / 60.0)
        s0, s1 = s1, s0
    count = int(contacts.rigid_contact_count.numpy()[0])
    weights = solver._friction_patches.view.weight.numpy()[:count]
    np.testing.assert_array_equal(solver._friction_patches.view.share.numpy()[:count][weights > 0.0], [0.5, 0.5])


class TestSteelFrictionAnchorLoadSplit(unittest.TestCase):
    pass


for _fn in (
    test_end_loaded_body_slides_without_turning,
    test_end_loaded_body_holds_on_a_slope,
    test_end_loaded_anchor_shares_follow_the_center_of_pressure,
):
    add_function_test(TestSteelFrictionAnchorLoadSplit, _fn.__name__, _fn, devices=get_test_devices())


def _uniform_footprint(shape, count=40):
    """Return sample points (in units of the footprint's half length L) and equal weights of a uniformly pressed face.

    ``"square"`` is 2L x 2L, ``"bar"`` 2L x 0.2L and ``"disc"`` has radius L.
    """
    grid = (np.arange(count) + 0.5) / count * 2.0 - 1.0
    x, y = np.meshgrid(grid, grid, indexing="ij")
    if shape == "bar":
        y = 0.1 * y
    points = np.stack([x.ravel(), y.ravel()], axis=1)
    if shape == "disc":
        points = points[np.linalg.norm(points, axis=1) <= 1.0]
    return points, np.full(len(points), 1.0 / len(points))


def _exact_limit_extent(points, weights, direction):
    """Largest s with s * direction = (f_x, f_y, tau) / (mu N, mu N, mu N L) inside the exact limit surface.

    The admissible friction wrenches of a face with pressure weights ``weights`` have the support function
    ``h(g, gamma) = sum_i w_i |g + gamma J r_i|`` (Coulomb's law at every point, maximum dissipation), so the extent
    along ``direction`` is the minimum of ``h(u) / (u . direction)`` over unit ``u`` (a pattern search on the sphere).
    """

    def ratio(polar, azimuth):
        u = np.array([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)])
        along = float(u @ direction)
        if along <= 1.0e-9:
            return np.inf
        slip = np.stack([u[0] - u[2] * points[:, 1], u[1] + u[2] * points[:, 0]], axis=1)
        return float(weights @ np.linalg.norm(slip, axis=1)) / along

    best, best_polar, best_azimuth = np.inf, 0.0, 0.0
    for polar in np.linspace(0.0, np.pi, 31):
        for azimuth in np.linspace(-np.pi, np.pi, 61):
            value = ratio(polar, azimuth)
            if value < best:
                best, best_polar, best_azimuth = value, polar, azimuth
    step = 0.1
    while step > 1.0e-5:
        moved = False
        for d_polar, d_azimuth in ((step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)):
            value = ratio(best_polar + d_polar, best_azimuth + d_azimuth)
            if value < best:
                best, best_polar, best_azimuth, moved = value, best_polar + d_polar, best_azimuth + d_azimuth, True
        if not moved:
            step *= 0.5
    return best


def test_exact_limit_extent_matches_closed_forms(test, device):
    """The reference helper reproduces the closed forms: pure slide mu N, pure twist of a square and a disc."""
    square = _uniform_footprint("square", 80)
    disc = _uniform_footprint("disc", 80)
    test.assertAlmostEqual(_exact_limit_extent(*square, np.array([1.0, 0.0, 0.0])), 1.0, delta=1.0e-3)
    # (sqrt(2) + ln(1 + sqrt(2))) / 3 for a square of half side L, 2 / 3 for a disc of radius L.
    test.assertAlmostEqual(
        _exact_limit_extent(*square, np.array([0.0, 0.0, 1.0])),
        (np.sqrt(2.0) + np.log(1.0 + np.sqrt(2.0))) / 3.0,
        delta=2.0e-3,
    )
    test.assertAlmostEqual(_exact_limit_extent(*disc, np.array([0.0, 0.0, 1.0])), 2.0 / 3.0, delta=3.0e-3)


def _flat_body(device, shape, limit_surface):
    """A body resting on one flat face on the ground (mu 0.5); returns its model, a stepper, its states, L and h."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    builder.add_ground_plane(cfg=cfg)
    half_length, half_height = {"square": (0.05, 0.05), "disc": (0.05, 0.02), "bar": (0.1, 0.01)}[shape]
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, half_height), wp.quat_identity()))
    if shape == "disc":
        builder.add_shape_cylinder(body, radius=half_length, half_height=half_height, cfg=cfg)
    else:
        half_width = half_length if shape == "square" else 0.1 * half_length
        builder.add_shape_box(body, hx=half_length, hy=half_width, hz=half_height, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, friction_patch_limit_surface=limit_surface)
    solver._default_angular_damping.fill_(0.0)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])

    def step(dt, wrench=None):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        if wrench is not None:
            states[0].body_f.assign(np.array([wrench], dtype=np.float32))
        solver.step(states[0], states[1], control, contacts, dt)
        states.reverse()

    return model, step, states, half_length, half_height


def _yaw(q):
    return 2.0 * math.atan2(float(q[5]), float(q[6]))


def _slip_under_wrench(device, shape, limit_surface, direction, factor):
    """Footprint slip [m] in 0.5 s under a constant wrench ``factor`` times the exact limit along ``direction``.

    The force acts in the contact plane (a moment cancels its lever about the center of mass), so the pressure stays
    uniform.
    """
    model, step, states, half_length, half_height = _flat_body(device, shape, limit_surface)
    extent = _exact_limit_extent(*_uniform_footprint(shape), direction)
    budget = 0.5 * float(model.body_mass.numpy()[0]) * 9.81
    force = factor * extent * budget * direction[:2]
    torque = factor * extent * budget * half_length * direction[2]
    for _ in range(36):
        step(1.0 / 120.0)
    start = states[0].body_q.numpy()[0].copy()
    wrench = [force[0], force[1], 0.0, half_height * force[1], -half_height * force[0], torque]
    for _ in range(60):
        step(1.0 / 120.0, wrench)
    q = states[0].body_q.numpy()[0]
    return float(np.linalg.norm(q[:2] - start[:2])) + half_length * abs(_yaw(q) - _yaw(start))


# (shape, direction (f_x, f_y, tau) normalized by (mu N, mu N, mu N L)): pure twist and slide with twist at 45 deg of
# the twist limit, along x (a bar's long axis) and along y.
_LIMIT_SURFACE_CASES = (
    ("square", (0.0, 0.0, 1.0)),
    ("square", (1.0, 0.0, 0.7652)),
    ("disc", (0.0, 0.0, 1.0)),
    ("disc", (0.0, 1.0, 0.6667)),
    ("bar", (0.0, 0.0, 1.0)),
    ("bar", (1.0, 0.0, 0.5061)),
    ("bar", (0.0, 1.0, 0.5061)),
)


def test_ellipsoid_holds_and_slips_at_the_exact_limit_surface(test, device):
    """Under ``"ellipsoid"`` a flat face holds 0.85 and slips at 1.25 of the exact uniform-pressure limit, for pure twist
    and slide with twist of a square, a disk and a bar. The two-anchor default holds a square's pure twist at 1.25."""
    for shape, ray in _LIMIT_SURFACE_CASES:
        direction = np.array(ray) / np.linalg.norm(ray)
        with test.subTest(shape=shape, direction=ray):
            test.assertLess(_slip_under_wrench(device, shape, "ellipsoid", direction, 0.85), 1.0e-3)
            test.assertGreater(_slip_under_wrench(device, shape, "ellipsoid", direction, 1.25), 1.0e-2)
    test.assertLess(_slip_under_wrench(device, "square", "anchors", np.array([0.0, 0.0, 1.0]), 1.25), 1.0e-3)


def test_ellipsoid_sliding_spinning_box_stops_both_motions_together(test, device):
    """A box launched with v = 0.5 m/s and w a = 0.5 m/s stops sliding and spinning together after turning ~40 deg.

    With independent anchor disks the twist stops first and the box turns only ~21 deg (uniform pressure: 43 deg;
    49 deg with the pressure's forward shift while it slides).
    """
    hz = 240
    _model, step, states, half_length, _ = _flat_body(device, "square", "ellipsoid")
    for _ in range(72):
        step(1.0 / hz)
    yaw0 = _yaw(states[0].body_q.numpy()[0])
    qd = np.array([[0.5, 0.0, 0.0, 0.0, 0.0, 0.5 / half_length]], dtype=np.float32)
    states[0].body_qd.assign(qd)
    states[0].joint_qd.assign(qd[0])
    stop_v = stop_w = None
    for k in range(hz):
        step(1.0 / hz)
        velocity = states[0].body_qd.numpy()[0]
        if stop_v is None and np.linalg.norm(velocity[:2]) < 2.0e-3:
            stop_v = k
        if stop_w is None and abs(velocity[5]) * half_length < 2.0e-3:
            stop_w = k
    test.assertIsNotNone(stop_v)
    test.assertIsNotNone(stop_w)
    test.assertLessEqual(abs(stop_v - stop_w), 1)
    test.assertGreater(math.degrees(abs(_yaw(states[0].body_q.numpy()[0]) - yaw0)), 33.0)


def _split_box_spin(device, limit_surface, support_between):
    """Slide and spin a 10 cm box made of two half boxes on a static box (1 m/s, 6 rad/s, mu 0.5) for 1 s at 60 Hz.

    The support is added before both halves or between them; between them, the box's two anchors list the bodies in
    opposite orders. Returns the final yaw [rad] and the peak velocity component.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.rigid_gap = 0.005
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))

    def add_half(x):
        xform = wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity())
        builder.add_shape_box(body, xform=xform, hx=0.025, hy=0.05, hz=0.05, cfg=cfg)

    def add_support():
        xform = wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity())
        builder.add_shape_box(-1, xform=xform, hx=1.0, hy=1.0, hz=0.1, cfg=cfg)

    if not support_between:
        add_support()
    add_half(-0.025)
    if support_between:
        add_support()
    add_half(0.025)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, friction_patch_limit_surface=limit_surface, iterations=12)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    qd = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 6.0]], dtype=np.float32)
    states[0].body_qd.assign(qd)
    states[0].joint_qd.assign(qd[0])
    peak = 0.0
    for _ in range(60):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        solver.step(states[0], states[1], control, contacts, 1.0 / 60.0)
        states.reverse()
        peak = max(peak, float(np.abs(states[0].body_qd.numpy()[0]).max()))
    return _yaw(states[0].body_q.numpy()[0]), peak


def test_ellipsoid_anchors_in_opposite_body_orders(test, device):
    """A box of two shapes whose support's shape index lies between them moves as with the support added first.

    Its two anchors then list the bodies in opposite orders. The coupled solve must act on each anchor's own side and
    read the partner's tangents in the patch frame; otherwise the box spun up past its initial 6 rad/s.
    """
    for limit_surface in ("anchors", "ellipsoid"):
        with test.subTest(limit_surface=limit_surface):
            yaw_first, peak_first = _split_box_spin(device, limit_surface, False)
            yaw_between, peak_between = _split_box_spin(device, limit_surface, True)
            test.assertLessEqual(peak_first, 6.0 + 1.0e-3)
            test.assertLessEqual(peak_between, 6.0 + 1.0e-3)
            test.assertAlmostEqual(yaw_between, yaw_first, delta=1.0e-2)


def _jointed_box(device, axes):
    """A 0.16 x 0.08 x 0.1 m box on a D6 joint with the linear ``axes`` free, resting on the ground (mu 0.5)."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    builder.add_ground_plane(cfg=cfg)
    xform = wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
    body = builder.add_link(xform=xform)
    builder.add_shape_box(body, hx=0.08, hy=0.04, hz=0.05, cfg=cfg)
    joint = builder.add_joint_d6(
        parent=-1,
        child=body,
        parent_xform=xform,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in axes],
    )
    builder.add_articulation([joint])
    return builder.finalize(device=device)


def _jointed_box_travel(device, limit_surface, axes, steps=90):
    """Travel [m] of :func:`_jointed_box` pushed along x at half its Coulomb limit for ``steps`` steps at 120 Hz."""
    model = _jointed_box(device, axes)
    solver = SolverSteel(model, friction_patch_limit_surface=limit_surface)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
    push = 0.25 * float(model.body_mass.numpy()[0]) * 9.81
    start = states[0].body_q.numpy()[0, :3].copy()
    for _ in range(steps):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        states[0].body_f.assign(np.array([[push, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        solver.step(states[0], states[1], control, contacts, 1.0 / 120.0)
        states.reverse()
    return float(np.linalg.norm(states[0].body_q.numpy()[0, :2] - start[:2]))


def test_ellipsoid_holds_a_box_jointed_without_a_tangent(test, device):
    """A box whose joint frees x and z but not y holds under half its Coulomb limit as with ``"anchors"``: the patch
    operator has no response along y or in twist, and the ellipsoid still bounds the friction along x."""
    X, Y, Z = newton.Axis.X, newton.Axis.Y, newton.Axis.Z
    for limit_surface in ("anchors", "ellipsoid"):
        for axes in ((X, Z), (X, Y, Z)):
            with test.subTest(limit_surface=limit_surface, axes=axes):
                test.assertLess(_jointed_box_travel(device, limit_surface, axes), 1.0e-3)


def test_ellipsoid_without_anchors_warns(test, device):
    """``"ellipsoid"`` with ``friction_anchor_beta=0`` is point friction: the solver says the option has no effect."""
    model = _jointed_box(device, (newton.Axis.X, newton.Axis.Z))
    with test.assertWarnsRegex(newton.NewtonWarning, "no effect"):
        solver = SolverSteel(model, friction_patch_limit_surface="ellipsoid", friction_anchor_beta=0.0)
    test.assertFalse(solver._friction_patch_ellipsoid)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        SolverSteel(model, friction_patch_limit_surface="ellipsoid")
        SolverSteel(model, friction_patch_limit_surface="anchors", friction_anchor_beta=0.0)


def test_patch_ellipsoid_sweep_keeps_one_world_per_warp(test, device):
    """The packed general sweep has no patch ellipsoid: "auto" keeps one world per warp where it would pack, an
    explicit ``general_sweep_worlds_per_warp`` raises and names the option, and the default limit surface packs."""
    from newton._src.solvers.steel import solver_steel  # noqa: PLC0415

    model = _jointed_box(device, (newton.Axis.X, newton.Axis.Z))
    with unittest.mock.patch.object(solver_steel, "_auto_mfgs_worlds_per_warp", return_value=2):
        test.assertEqual(SolverSteel(model)._mfgs_worlds_per_warp, 2)
        test.assertEqual(SolverSteel(model, friction_patch_limit_surface="ellipsoid")._mfgs_worlds_per_warp, 1)
    with kernel_overrides({"general_sweep_worlds_per_warp": 2}):
        test.assertEqual(SolverSteel(model)._mfgs_worlds_per_warp, 2)
        with test.assertRaisesRegex(ValueError, "ellipsoid"):
            SolverSteel(model, friction_patch_limit_surface="ellipsoid")


def test_patch_ellipsoid_solve_bounds_friction_with_a_null_direction(test, device):
    """Two anchors of a body that moves only along x (no y, no twist): the sweep holds or slides along x at the bound,
    and an impulse left along y, where the body cannot move, never grows and gives way to the friction along x."""

    @wp.kernel
    def sweep(A: wp.mat44, r0: wp.vec4, x0: wp.vec4, out: wp.array[wp.vec4]):
        x = x0
        for k in range(out.shape[0]):
            x = patch_ellipsoid_solve(A, r0 + A * (x - x0), x, 0.5, 0.5, 3.0, 1.0, 1.0)
            out[k] = x

    # Rows (t_x, t_y) of each anchor; unit mass along x, no motion along y or in twist.
    J = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    A = J @ np.diag([1.0, 0.0]) @ J.T
    for push, stale in ((0.5, 0.0), (0.5, 0.5), (2.0, 0.5)):
        with test.subTest(push=push, stale=stale):
            x0 = np.array([0.0, stale, 0.0, stale])
            r0 = J @ (np.array([-push, 0.0]) + np.diag([1.0, 0.0]) @ J.T @ x0)
            out = wp.zeros(500, dtype=wp.vec4, device=device)
            wp.launch(sweep, 1, [wp.mat44(*A.ravel()), wp.vec4(*r0), wp.vec4(*x0)], [out], device=device)
            x = out.numpy().astype(float)
            force = np.stack([x[:, 0] + x[:, 2], x[:, 1] + x[:, 3]], axis=1)
            np.testing.assert_array_less(np.linalg.norm(force, axis=1), 1.0 + 1.0e-5)
            np.testing.assert_array_less(np.abs(force[:, 1]), 2.0 * stale + 1.0e-5)
            test.assertAlmostEqual(force[-1, 0], min(push, 1.0), delta=1.0e-5)


def test_patch_ellipsoid_solve_matches_a_reference(test, device):
    """The joint anchor solve equals a float64 trust-region solve of the patch's force and twist rows."""

    @wp.kernel
    def solve(
        A: wp.array[wp.mat44], r: wp.array[wp.vec4], x: wp.array[wp.vec4], p: wp.array[wp.vec4], out: wp.array[wp.vec4]
    ):
        i = wp.tid()
        out[i] = patch_ellipsoid_solve(A[i], r[i], x[i], p[i][0], p[i][1], p[i][2], p[i][3], 1.0)

    rng = np.random.default_rng(3)
    cases = []
    for _ in range(64):
        inverse_mass = np.diag([1.0 / rng.uniform(0.1, 2.0)] * 2 + [1.0 / rng.uniform(1.0e-4, 1.0e-2)])
        half = rng.uniform(0.005, 0.1)
        angle = rng.uniform(0.0, np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        share = rng.uniform(0.0, 1.0)
        com = rng.normal(0.0, 0.02, 2)
        first = -2.0 * half * share * axis
        rows = []
        for point in (first, first + 2.0 * half * axis):
            lever = point - com
            for t in ((1.0, 0.0), (0.0, 1.0)):
                rows.append([t[0], t[1], lever[0] * t[1] - lever[1] * t[0]])
        J = np.array(rows)
        A = J @ inverse_mass @ J.T
        radius = rng.uniform(0.3, 1.0) * half
        kappa = 2.0 * half / radius
        x = rng.normal(0.0, 0.3, 4)
        r = J @ rng.normal(0.0, 1.0, 3)
        bound = rng.uniform(0.1, 2.0)
        # Reference in y = (F, tau / radius): slide rows at the center, twist row radius * omega.
        perp = np.array([-axis[1], axis[0]])
        T = np.vstack(
            [
                np.hstack([(1.0 - share) * np.eye(2), share * np.eye(2)]),
                radius / (2.0 * half) * np.hstack([-perp, perp]),
            ]
        )
        Ay, ry = T @ A @ T.T, T @ r
        couple = (1.0 - share) * x[2:] - share * x[:2]
        y_old = np.array([x[0] + x[2], x[1] + x[3], kappa * perp @ couple])
        c = Ay @ y_old - ry
        y = np.linalg.solve(Ay, c)
        if np.linalg.norm(y) > bound:
            lo, hi = 0.0, np.linalg.norm(c) / bound
            for _ in range(200):
                nu = 0.5 * (lo + hi)
                y = np.linalg.solve(Ay + nu * np.eye(3), c)
                lo, hi = (nu, hi) if np.linalg.norm(y) > bound else (lo, nu)
        g = (y[2] / kappa) * perp
        expected = np.concatenate([(1.0 - share) * y[:2] - g, share * y[:2] + g])
        cases.append((A, r, x, [1.0 - share, share, kappa, bound], expected))

    def array(values, dtype):
        return wp.array(np.array(values, dtype=np.float32), dtype=dtype, device=device)

    out = wp.zeros(len(cases), dtype=wp.vec4, device=device)
    columns = list(zip(*cases, strict=True))
    wp.launch(
        solve,
        len(cases),
        [
            array(columns[0], wp.mat44),
            array(columns[1], wp.vec4),
            array(columns[2], wp.vec4),
            array(columns[3], wp.vec4),
        ],
        [out],
        device=device,
    )
    expected = np.array(columns[4])
    bounds = np.array(columns[3])[:, 3:4]
    np.testing.assert_array_less(np.abs(out.numpy() - expected) / bounds, 1.0e-4)


def _split_box(device, limit_surface, support_between, support="static", jointed=False, spin=True, **options):
    """A 10 cm box made of two half boxes on a support box, sliding and spinning (1 m/s, 6 rad/s) or at rest.

    The support is a static box, or a free box on the ground. Its shape is added before both halves, or between them:
    then the box's contacts list the two bodies in opposite orders inside one friction region. ``jointed`` holds the
    box on a D6 joint (x, y, z, yaw), so its rows take the articulated (dense) route. mu 0.5, 12 iterations,
    ``rigid_gap`` 5 mm, 60 steps at 60 Hz. Returns the final ``body_q`` and the peak velocity component of the box.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.rigid_gap = 0.005
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    if support == "free":
        builder.add_ground_plane(cfg=cfg)
    xform = wp.transform(wp.vec3(0.0, 0.0, 0.05 if support == "static" else 0.15), wp.quat_identity())
    if jointed:
        body = builder.add_link(xform=xform)
        axes = [newton.ModelBuilder.JointDofConfig(axis=axis) for axis in (newton.Axis.X, newton.Axis.Y)]
        joint = builder.add_joint_d6(
            parent=-1,
            child=body,
            parent_xform=xform,
            linear_axes=[*axes, newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
            angular_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
        )
        builder.add_articulation([joint])
    else:
        body = builder.add_body(xform=xform)
    base = -1
    if support == "free":
        base = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))

    def add_half(x):
        builder.add_shape_box(body, xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()), **half)

    def add_support():
        if support == "static":
            xform = wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity())
            builder.add_shape_box(-1, xform=xform, hx=1.0, hy=1.0, hz=0.1, cfg=cfg)
        else:
            heavy = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=4000.0)
            builder.add_shape_box(base, hx=0.3, hy=0.3, hz=0.05, cfg=heavy)

    half = {"hx": 0.025, "hy": 0.05, "hz": 0.05, "cfg": cfg}
    if not support_between:
        add_support()
    add_half(-0.025)
    if support_between:
        add_support()
    add_half(0.025)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, friction_patch_limit_surface=limit_surface, iterations=12, **options)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    if spin:
        qd = states[0].joint_qd.numpy()
        qd[:4] = [1.0, 0.0, 0.0, 6.0] if jointed else [1.0, 0.0, 0.0, 0.0]
        if not jointed:
            qd[5] = 6.0
        states[0].joint_qd.assign(qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    peak = 0.0
    for _ in range(60):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        solver.step(states[0], states[1], control, contacts, 1.0 / 60.0)
        states.reverse()
        peak = max(peak, float(np.abs(states[0].body_qd.numpy()[body]).max()))
    return states[0].body_q.numpy(), peak, solver


def test_patch_rows_share_one_body_order(test, device):
    """Every free-body row of a friction region lists the bodies in one order, whatever the shape order.

    The support's shape index between the box's two halves makes the region's contacts list the bodies both ways; the
    rows of each region (normals, sliding pairs) still share one ``(body A, body B)``, and a coupled patch forms.
    """
    for support_between in (False, True):
        with test.subTest(support_between=support_between):
            _, _, solver = _split_box(device, "ellipsoid", support_between, spin=False)
            count = int(solver._mf_constraint_count.numpy()[0])
            body_a = solver._mf_body_a.numpy()[0, :count]
            body_b = solver._mf_body_b.numpy()[0, :count]
            row_type = solver._mf_row_type.numpy()[0, :count]
            parent = solver._mf_row_parent.numpy()[0, :count]
            mu = solver._mf_row_mu.numpy()[0, :count]
            normals = [row for row in range(count) if row_type[row] == PGS_CONSTRAINT_TYPE_CONTACT]
            test.assertGreater(len(normals), 1)
            test.assertTrue(np.any(mu[row_type == PGS_CONSTRAINT_TYPE_FRICTION] < 0.0))
            for normal in normals:
                ring = [normal]
                row = parent[normal]
                while row >= 0 and row != normal:
                    ring.append(row)
                    row = parent[row]
                rows = ring + [
                    r for r in range(count) if row_type[r] == PGS_CONSTRAINT_TYPE_FRICTION and parent[r] in ring
                ]
                test.assertEqual(len({(int(body_a[r]), int(body_b[r])) for r in rows}), 1)


def test_split_box_moves_as_with_one_shape_order(test, device):
    """A box of two half boxes slides and spins on a static or free support as when the support is added first.

    With the support's shape between the halves, one friction region lists the two bodies in both orders. Each limit
    surface, on the free-body and the articulated route, must give the motion of the single-order scene; the
    ellipsoid spun the box up past its initial 6 rad/s (free body) or depended on the order (articulated).
    """
    cases = [("static", False), ("free", False), ("static", True)]
    for (support, jointed), limit_surface in itertools.product(cases, ("anchors", "ellipsoid")):
        with test.subTest(support=support, jointed=jointed, limit_surface=limit_surface):
            first, peak_first, _ = _split_box(device, limit_surface, False, support, jointed)
            between, peak_between, _ = _split_box(device, limit_surface, True, support, jointed)
            test.assertLessEqual(peak_first, 6.0 + 1.0e-3)
            test.assertLessEqual(peak_between, 6.0 + 1.0e-3)
            test.assertAlmostEqual(_yaw(between[0]), _yaw(first[0]), delta=1.0e-2)
            np.testing.assert_allclose(between[:, :3], first[:, :3], atol=1.0e-3)


def test_colored_split_box_moves_as_with_one_shape_order(test, device):
    """The colored sweep reads each free-body contact's sides in the order of its rows, which a friction region with
    both body orders lists one way (``orient_mf_patch_rows``)."""
    for support in ("static", "free"):
        with test.subTest(support=support):
            first, _, _ = _split_box(device, "anchors", False, support, solve_mode="colored")
            between, peak, _ = _split_box(device, "anchors", True, support, solve_mode="colored")
            test.assertLessEqual(peak, 6.0 + 1.0e-3)
            test.assertAlmostEqual(_yaw(between[0]), _yaw(first[0]), delta=1.0e-2)
            np.testing.assert_allclose(between[:, :3], first[:, :3], atol=1.0e-3)


def test_split_box_rests_with_either_shape_order(test, device):
    """The two-half box rests on a static or free support with either shape order (the reviewer's scene of #207)."""
    for support, limit_surface, support_between in itertools.product(
        ("static", "free"), ("anchors", "ellipsoid"), (False, True)
    ):
        with test.subTest(support=support, limit_surface=limit_surface, support_between=support_between):
            q, peak, _ = _split_box(device, limit_surface, support_between, support, spin=False)
            start = 0.05 if support == "static" else 0.15
            test.assertLess(abs(float(q[0, 2]) - start), 5.0e-5)
            test.assertLess(peak, 1.0e-2)


def test_contact_tangent_basis_is_odd_in_the_normal(test, device):
    """``contact_tangent_basis(-n, not r) == -contact_tangent_basis(n, r)``; it is the plane basis unless reversed.

    A reversed pair shares ``t0`` with the plane basis and negates ``t1``, bitwise. The CUDA compiler may contract the
    two calls for ``n`` and ``-n`` differently, so they agree to float rounding there.
    """

    @wp.kernel
    def bases(normals: wp.array[wp.vec3], out: wp.array2d[wp.vec3]):
        i = wp.tid()
        n = normals[i]
        t0, t1 = contact_tangent_basis(n, False)
        m0, m1 = contact_tangent_basis(-n, True)
        p0, p1 = contact_plane_basis(n)
        r0, r1 = contact_tangent_basis(n, True)
        out[i, 0] = t0
        out[i, 1] = t1
        out[i, 2] = m0
        out[i, 3] = m1
        out[i, 4] = p0
        out[i, 5] = p1
        out[i, 6] = r0
        out[i, 7] = r1

    rng = np.random.default_rng(7)
    normals = rng.normal(size=(512, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1e-9], [0, 1, -1e-9]], dtype=np.float64)
    normals = np.concatenate([normals, axes, -axes]).astype(np.float32)
    out = wp.zeros((len(normals), 8), dtype=wp.vec3, device=device)
    wp.launch(bases, len(normals), [wp.array(normals, dtype=wp.vec3, device=device)], [out], device=device)
    t0, t1, m0, m1, p0, p1, r0, r1 = (out.numpy()[:, k] for k in range(8))
    atol = 0.0 if device.is_cpu else 1.0e-6
    np.testing.assert_allclose(m0, -t0, rtol=0.0, atol=atol)
    np.testing.assert_allclose(m1, -t1, rtol=0.0, atol=atol)
    n = normals
    np.testing.assert_array_equal(t0, p0)
    np.testing.assert_array_equal(t1, p1)
    np.testing.assert_array_equal(r0, p0)
    np.testing.assert_array_equal(r1, -p1)
    np.testing.assert_allclose(np.einsum("ij,ij->i", t0, t1), 0.0, atol=1.0e-6)
    np.testing.assert_allclose(np.einsum("ij,ij->i", t0, n), 0.0, atol=1.0e-6)


def test_contact_tangent_basis_is_continuous_across_the_horizontal(test, device):
    """Two nearly equal normals of one body order get nearly equal tangents, also on either side of ``z = 0``.

    The sign of ``t1`` follows the pair's body order alone; one taken from each normal's half space gave the two
    normals of a friction patch opposite ``t1``.
    """

    @wp.kernel
    def bases(normals: wp.array[wp.vec3], out: wp.array2d[wp.vec3]):
        i = wp.tid()
        t0, t1 = contact_tangent_basis(normals[i], False)
        out[i, 0] = t0
        out[i, 1] = t1

    # Horizontal normals (the capsule side of the patch below) tilted by 1e-5 across z = 0. The plane basis turns
    # around its own poles, +/-x, so the normals stay away from them.
    base = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.6, 0.8, 0.0], [-0.8, 0.6, 0.0]])
    tilt = np.array([0.0, 0.0, 1.0e-5])
    normals = np.concatenate([base + tilt, base - tilt])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    out = wp.zeros((len(normals), 2), dtype=wp.vec3, device=device)
    wp.launch(
        bases, len(normals), [wp.array(normals.astype(np.float32), dtype=wp.vec3, device=device)], [out], device=device
    )
    upper, lower = out.numpy()[: len(base)], out.numpy()[len(base) :]
    np.testing.assert_allclose(upper, lower, atol=1.0e-4)


def test_contact_pair_reversed_matches_the_patch_key(test, device):
    """``contact_pair_reversed`` is the patch frame's ``flipped``: bodies by index, then static shapes by index."""

    @wp.kernel
    def reversed_pairs(shape_body: wp.array[int], shape_a: wp.array[int], shape_b: wp.array[int], out: wp.array[int]):
        i = wp.tid()
        out[i] = int(contact_pair_reversed(shape_body, shape_a[i], shape_b[i]))

    shape_body = np.array([2, 0, -1, 1, -1], dtype=np.int32)
    pairs = [(0, 1), (1, 0), (0, 2), (2, 0), (2, 4), (4, 2), (3, 0), (0, 3), (-1, 0), (0, -1), (2, -1), (-1, 4)]
    expected = [1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    shape_a, shape_b = (wp.array([p[k] for p in pairs], dtype=int, device=device) for k in range(2))
    out = wp.zeros(len(pairs), dtype=int, device=device)
    wp.launch(
        reversed_pairs,
        len(pairs),
        [wp.array(shape_body, dtype=int, device=device), shape_a, shape_b],
        [out],
        device=device,
    )
    np.testing.assert_array_equal(out.numpy(), expected)


def _capsule_patch_deceleration(device, offsets_z, steps=1, dt=1.0 / 120.0, iterations=64, **options):
    """Axial deceleration of a body sliding at 1 m/s along a static capsule on two spheres (one friction patch).

    The capsule lies along x (radius 7 cm, half height 30 cm), gravity is -y. The body holds two 4 cm spheres at
    x = -/+4 cm with z offsets ``offsets_z``, so the two contact normals point along +y, tilted by about
    ``offset / 0.11`` in z. mu 0.5: Coulomb friction decelerates the body by ``mu g = 4.905`` m/s^2.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Y, gravity=(0.0, -9.81, 0.0))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, mu_torsional=0.0, mu_rolling=0.0, density=1000.0)
    along_x = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.5 * np.pi)
    builder.add_shape_capsule(-1, xform=wp.transform(wp.vec3(0.0), along_x), radius=0.07, half_height=0.3, cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.11, 0.0), wp.quat_identity()))
    for x, z in zip((-0.04, 0.04), offsets_z, strict=True):
        builder.add_shape_sphere(body, xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_identity()), radius=0.04, cfg=cfg)
    model = builder.finalize(device=device)
    solver = SolverSteel(model, iterations=iterations, **options)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    control = model.control()
    qd = states[0].joint_qd.numpy()
    qd[0] = 1.0
    states[0].joint_qd.assign(qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    for _ in range(steps):
        pipeline.collide(states[0], contacts)
        states[0].clear_forces()
        solver.step(states[0], states[1], control, contacts, dt)
        states.reverse()
    return (1.0 - float(states[0].body_qd.numpy()[body][0])) / (steps * dt)


def test_patch_normals_straddling_the_horizontal_keep_full_friction(test, device):
    """A two-anchor patch whose normals tilt to either side of ``z = 0`` keeps the full sliding friction ``mu g``.

    The two contacts of the body sliding along the capsule share a patch with normals tilted by +/-9e-6 in z. With the
    sign of each anchor's ``t1`` taken from its own normal, the ellipsoid saw the axial slide as a couple and halved
    the deceleration (2.51 instead of 4.90 m/s^2).
    """
    for limit_surface, offsets in itertools.product(("anchors", "ellipsoid"), ((-1.0e-6, 1.0e-6), (1.0e-6, 1.0e-6))):
        with test.subTest(limit_surface=limit_surface, offsets=offsets):
            decel = _capsule_patch_deceleration(device, offsets, friction_patch_limit_surface=limit_surface)
            test.assertAlmostEqual(decel, 0.5 * 9.81, delta=0.01)


class TestSteelFrictionPatchEllipsoid(unittest.TestCase):
    pass


for _fn in (
    test_exact_limit_extent_matches_closed_forms,
    test_ellipsoid_holds_and_slips_at_the_exact_limit_surface,
    test_ellipsoid_sliding_spinning_box_stops_both_motions_together,
    test_ellipsoid_holds_a_box_jointed_without_a_tangent,
    test_ellipsoid_anchors_in_opposite_body_orders,
    test_ellipsoid_without_anchors_warns,
    test_patch_ellipsoid_solve_bounds_friction_with_a_null_direction,
    test_patch_ellipsoid_solve_matches_a_reference,
    test_patch_rows_share_one_body_order,
    test_split_box_moves_as_with_one_shape_order,
    test_split_box_rests_with_either_shape_order,
    test_contact_tangent_basis_is_odd_in_the_normal,
    test_contact_tangent_basis_is_continuous_across_the_horizontal,
    test_contact_pair_reversed_matches_the_patch_key,
    test_patch_normals_straddling_the_horizontal_keep_full_friction,
):
    add_function_test(TestSteelFrictionPatchEllipsoid, _fn.__name__, _fn, devices=get_test_devices())


def test_native_patch_ellipsoid_solve_matches_warp(test, device):
    """The CUDA snippet of the joint anchor solve equals the Warp function on random rigid-body patches."""
    snippet = (
        "#if defined(__CUDA_ARCH__)\n"
        + PATCH_ELLIPSOID_CUDA
        + """
    const int b = i * 16;
    const float a[10] = {A.data[b + 0], A.data[b + 1], A.data[b + 2], A.data[b + 3], A.data[b + 5], A.data[b + 6],
                         A.data[b + 7], A.data[b + 10], A.data[b + 11], A.data[b + 15]};
    float r[4], x[4], o[4];
    for (int k = 0; k < 4; ++k) { r[k] = R.data[i * 4 + k]; x[k] = X.data[i * 4 + k]; }
    patch_ellipsoid_solve(a, r, x, P.data[i * 4], P.data[i * 4 + 1], P.data[i * 4 + 2], P.data[i * 4 + 3], 1.0f, o);
    for (int k = 0; k < 4; ++k) out.data[i * 4 + k] = o[k];
#endif
"""
    )

    @wp.func_native(snippet)
    def native(
        i: int, A: wp.array[float], R: wp.array[float], X: wp.array[float], P: wp.array[float], out: wp.array[float]
    ): ...

    @wp.kernel
    def run_native(
        A: wp.array[float], R: wp.array[float], X: wp.array[float], P: wp.array[float], out: wp.array[float]
    ):
        native(wp.tid(), A, R, X, P, out)

    @wp.kernel
    def run_warp(
        A: wp.array[wp.mat44], r: wp.array[wp.vec4], x: wp.array[wp.vec4], p: wp.array[wp.vec4], out: wp.array[wp.vec4]
    ):
        i = wp.tid()
        out[i] = patch_ellipsoid_solve(A[i], r[i], x[i], p[i][0], p[i][1], p[i][2], p[i][3], 1.0)

    rng = np.random.default_rng(5)
    count = 256
    A, r, x, p = [], [], [], []
    for _ in range(count):
        inverse_mass = np.diag([1.0 / rng.uniform(0.1, 2.0)] * 2 + [1.0 / rng.uniform(1.0e-4, 1.0e-2)])
        half = rng.uniform(0.005, 0.1)
        angle = rng.uniform(0.0, np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        share = rng.uniform(0.0, 1.0)
        com = rng.normal(0.0, 0.02, 2)
        first = -2.0 * half * share * axis
        rows = []
        for point in (first, first + 2.0 * half * axis):
            lever = point - com
            for t in ((1.0, 0.0), (0.0, 1.0)):
                rows.append([t[0], t[1], lever[0] * t[1] - lever[1] * t[0]])
        J = np.array(rows)
        A.append(J @ inverse_mass @ J.T)
        r.append(J @ rng.normal(0.0, 1.0, 3))
        x.append(rng.normal(0.0, 0.3, 4))
        p.append([1.0 - share, share, 2.0 / rng.uniform(0.3, 1.0), rng.uniform(0.1, 2.0)])

    def flat(values):
        return wp.array(np.array(values, dtype=np.float32).ravel(), dtype=float, device=device)

    def typed(values, dtype):
        return wp.array(np.array(values, dtype=np.float32), dtype=dtype, device=device)

    out_native = wp.zeros(4 * count, dtype=float, device=device)
    wp.launch(run_native, count, [flat(A), flat(r), flat(x), flat(p)], [out_native], device=device)
    out_warp = wp.zeros(count, dtype=wp.vec4, device=device)
    wp.launch(
        run_warp,
        count,
        [typed(A, wp.mat44), typed(r, wp.vec4), typed(x, wp.vec4), typed(p, wp.vec4)],
        [out_warp],
        device=device,
    )
    bounds = np.array(p)[:, 3:4]
    error = np.abs(out_native.numpy().reshape(count, 4) - out_warp.numpy()) / bounds
    np.testing.assert_array_less(error, 1.0e-4)


def test_patch_ellipsoid_sweep_compiles_in_every_shape(test, device):
    """The matrix-free sweep with the patch ellipsoid builds with shared or streamed row metadata, the pair cache,
    Nesterov momentum, streamed free-body impulses and the local-solve skip."""
    for shared, cache, momentum, stream in itertools.product((True, False), repeat=4):
        with test.subTest(shared=shared, cache=cache, momentum=momentum, stream=stream):
            kernel = _get_pgs_solve_mf_gs_kernel(
                96,
                128,
                12,
                device.arch,
                has_dense_velocity_limit_rows=False,
                shared_metadata=shared,
                pair_cache=cache,
                nesterov_momentum=momentum,
                stream_mf_lambda=stream,
                skip_local_internal_worlds=stream,
                patch_ellipsoid=True,
            )
            kernel.module.load(device)


for _fn in (
    test_native_patch_ellipsoid_solve_matches_warp,
    test_patch_ellipsoid_sweep_compiles_in_every_shape,
    test_patch_ellipsoid_sweep_keeps_one_world_per_warp,
    test_colored_split_box_moves_as_with_one_shape_order,
):
    add_function_test(TestSteelFrictionPatchEllipsoid, _fn.__name__, _fn, devices=get_cuda_test_devices())


def _check_notified_friction_edit(test, device, replace, capture):
    """Edit friction after the anchors formed, notify, and require the next patch build to read it."""
    # A box held on a 0.3 rad incline by static friction carries patch anchors.
    builder = newton.ModelBuilder(gravity=(9.81 * np.sin(0.3), 0.0, -9.81 * np.cos(0.3)))
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    body = builder.add_body(xform=wp.transform(wp.vec3(0, 0, 0.1), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.5))
    model = builder.finalize(device=device)
    solver = newton.solvers.SolverSteel(model, iterations=32)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    state_0, state_1, control = model.state(), model.state(), model.control()

    def advance():
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 0.005)
        state_0.assign(state_1)

    def patch_mu():
        count = int(contacts.rigid_contact_count.numpy()[0])
        test.assertGreater(count, 0)
        return solver._friction_patches.current.mu.numpy()[:count]

    for _ in range(20):
        advance()
    test.assertGreater(int(solver._friction_patches.previous.valid.numpy().sum()), 0)
    np.testing.assert_array_equal(patch_mu(), np.float32(0.5))
    if capture:
        with wp.ScopedCapture(device=device) as graph:
            advance()

    def run():
        if capture:
            wp.capture_launch(graph.graph)
        else:
            advance()

    mu = np.full(model.shape_count, 0.8, dtype=np.float32)
    if replace:
        model.shape_material_mu = wp.array(mu, dtype=wp.float32, device=device)
    else:
        model.shape_material_mu.assign(mu)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    run()
    np.testing.assert_array_equal(patch_mu(), np.float32(0.8))
    # Like the contact rows, the builder sees friction edits only through a notification.
    model.shape_material_mu.fill_(0.3)
    run()
    np.testing.assert_array_equal(patch_mu(), np.float32(0.8))


def test_disabled_material_options_keep_default_patches(test, device):
    """Keep ordinary patch defaults when the experimental material law is not enabled."""
    builder = newton.ModelBuilder()
    body = builder.add_body()
    builder.add_shape_sphere(body, radius=0.05)
    model = builder.finalize(device=device)
    solver = SolverSteel(model)
    test.assertEqual(solver.friction_anchor_beta, 0.2)
    test.assertTrue(solver._friction_anchors_enabled)
    test.assertFalse(solver._contact_torsion_enabled)


def test_torsion_opt_in_keeps_default_patches(test, device):
    """Resolve omitted patch gain to default patch friction alongside torsion, without a warning."""
    options = {"device": device, "center_only": True}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        actual, solver, *_ = fixture(0.01, friction_anchor_beta=None, **options)
    test.assertEqual([str(w.message) for w in caught if "friction" in str(w.message)], [])
    reference, explicit, *_ = fixture(0.01, friction_anchor_beta=0.2, **options)
    test.assertTrue(solver._friction_anchors_enabled)
    test.assertTrue(explicit._friction_anchors_enabled)
    test.assertAlmostEqual(solver.friction_anchor_beta, 0.2)
    test.assertGreater(solver._torsion_stats["rows"], 0)
    for name in reference:
        np.testing.assert_array_equal(actual[name], reference[name], err_msg=name)


class TestPatchMaterialCompatibility(unittest.TestCase):
    pass


for _fn in (test_disabled_material_options_keep_default_patches, test_torsion_opt_in_keeps_default_patches):
    add_function_test(TestPatchMaterialCompatibility, _fn.__name__, _fn, devices=get_cuda_test_devices())


_COUPLED_MODES = MODES[1:]
_MODE_MU = 0.5
_MODE_SLIP = math.atan(_MODE_MU)
_MODE_TOLERANCE = 1.0e-4


class _ModeScene:
    """One box on an incline or one sliding sphere per world, stepped in place so steps can be captured."""

    def __init__(
        self,
        test,
        device,
        response,
        mode,
        *,
        scene="incline",
        angle=0.0,
        articulated=False,
        worlds=1,
        variant=None,
        mu=_MODE_MU,
        **solver_kwargs,
    ):
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        cfg = newton.ModelBuilder.ShapeConfig(mu=mu, gap=0.0, restitution=0.0, density=500.0)
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), float(angle))
        world.add_shape_box(-1, hx=2.0, hy=2.0, hz=0.05, xform=wp.transform((0.0, 0.0, -0.05), tilt), cfg=cfg)
        if scene == "incline":
            pose = wp.transform(wp.quat_rotate(tilt, wp.vec3(0.0, 0.0, 0.05)), tilt)
        else:
            pose = wp.transform((0.0, 0.0, 0.05), wp.quat_identity())
        body = (world.add_link if articulated else world.add_body)(xform=pose)
        if articulated:
            joint = world.add_joint_d6(
                parent=-1,
                child=body,
                parent_xform=pose,
                linear_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
                angular_axes=[newton.ModelBuilder.JointDofConfig(axis=axis) for axis in newton.Axis],
            )
            world.add_articulation([joint])
        if scene == "incline":
            world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
        else:
            world.add_shape_sphere(body, radius=0.05, cfg=cfg)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.replicate(world, worlds)
        self.model = builder.finalize(device=device)
        args = {
            **_response_options(response),
            "friction_mode": mode,
            "friction_anchor_beta": 0.0,
            "iterations": 32,
            "free_body_constraint_max": 64,
            "articulation_constraint_max": 64,
            "row_watermark": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        }
        args.update(solver_kwargs)
        overrides = COLORED_VARIANTS[variant][0] if variant else {}
        with kernel_overrides(overrides):
            self.solver = SolverSteel(self.model, **args)
        if variant:
            select_colored_variant(test, self.solver, variant)
        self.pipeline = newton.CollisionPipeline(
            self.model, rigid_contact_max=16 * worlds, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        self.contacts = self.pipeline.contacts()
        self.state_in, self.state_out = self.model.state(), self.model.state()
        self.control = self.model.control()
        if scene == "sphere":
            # Sliding along x without spin.
            qd = self.state_in.joint_qd.numpy().reshape(worlds, 6)
            qd[:, 0] = 2.0
            self.state_in.joint_qd.assign(qd.reshape(-1))
        newton.eval_fk(self.model, self.state_in.joint_q, self.state_in.joint_qd, self.state_in)

    def step(self, steps=1):
        for _ in range(steps):
            self.state_in.clear_forces()
            self.pipeline.collide(self.state_in, self.contacts)
            self.solver.step(self.state_in, self.state_out, self.control, self.contacts, DT)
            for name in ("body_q", "body_qd", "joint_q", "joint_qd"):
                wp.copy(getattr(self.state_in, name), getattr(self.state_out, name))

    def velocity(self):
        return self.state_in.body_qd.numpy().astype(np.float64)

    def run(self, steps):
        trace = []
        for _ in range(steps):
            self.step()
            trace.append(self.velocity())
        return np.asarray(trace)


def _mode_trace(test, device, response, mode, steps, **kwargs):
    return _ModeScene(test, device, response, mode, **kwargs).run(steps)


def test_colored_incline_tracks_immediate(test, device):
    """Follow immediate's coupled update of each mode on a box near the slip angle, free and on a six-DOF joint.

    The mode's gap to fixed_normal on immediate must exceed ten times the tolerance, so colored solving the box
    with fixed_normal would miss by that much. At 4 iterations every mode is still short of the converged
    solution, where coulomb_newton and fixed_normal agree. Colored solves the articulated box with the same
    coupled update as the free one. Immediate's articulated contacts run bisection without the de Saxce bias
    and fixed_normal for coulomb_newton, so they match only in bisection. The de Saxce bias lifts the sliding
    box off the incline at step 7, which grows the joint's float32 rounding gap past the tolerance, so the
    articulated box is compared for 6 steps in that mode and 12 in the others.
    """
    for angle in (_MODE_SLIP - 0.05, _MODE_SLIP + 0.05):
        fixed = _mode_trace(
            test, device, "immediate", "fixed_normal", 20, angle=angle, iterations=4, nesterov_momentum=False
        )
        for mode in _COUPLED_MODES:
            with test.subTest(angle=angle, mode=mode):
                kwargs = {"angle": angle, "iterations": 4, "nesterov_momentum": False}
                immediate = _mode_trace(test, device, "immediate", mode, 20, **kwargs)
                scene = _ModeScene(test, device, "colored", mode, **kwargs)
                colored = scene.run(20)
                for key, value in scene.solver.constraint_row_watermarks().items():
                    if "overflow" in key or "dropped" in key:
                        test.assertEqual(value, 0, key)
                np.testing.assert_allclose(colored, immediate, atol=_MODE_TOLERANCE, rtol=0.0)
                test.assertGreater(np.abs(immediate - fixed).max(), 10.0 * _MODE_TOLERANCE)
                steps = 6 if mode == "bisection_desaxce" else 12
                articulated = _mode_trace(test, device, "colored", mode, steps, articulated=True, **kwargs)
                np.testing.assert_allclose(articulated, colored[:steps], atol=_MODE_TOLERANCE, rtol=0.0)
                if mode == "bisection":
                    dense = _mode_trace(test, device, "immediate", mode, steps, articulated=True, **kwargs)
                    np.testing.assert_allclose(articulated, dense, atol=_MODE_TOLERANCE, rtol=0.0)


def test_accelerated_incline_contact_response(test, device):
    """Compare accelerated impulses' velocity response from the same incident poses and twists.

    Let immediate drive the trajectory through sticking, slipping and recontact.
    Roundoff in independent six-DOF integrations can select different corners
    or sides of the slip transition, even when the one-step responses agree.
    """
    for angle in (_MODE_SLIP - 0.05, _MODE_SLIP + 0.05):
        for mode in _COUPLED_MODES:
            with test.subTest(angle=angle, mode=mode):
                options = {"angle": angle, "iterations": 4, "nesterov_momentum": True}
                reference = _ModeScene(test, device, "immediate", mode, **options)
                free = _ModeScene(test, device, "colored", mode, **options)
                joint = _ModeScene(test, device, "colored", mode, articulated=True, **options)
                for _ in range(20):
                    free.state_in.assign(reference.state_in)
                    state = joint.state_in
                    wp.copy(state.body_q, reference.state_in.body_q)
                    wp.copy(state.body_qd, reference.state_in.body_qd)
                    newton.eval_ik(joint.model, state, state.joint_q, state.joint_qd)
                    reference.step()
                    free.step()
                    joint.step()
                    expected = reference.velocity()
                    np.testing.assert_allclose(free.velocity(), expected, atol=_MODE_TOLERANCE, rtol=0.0)
                    # Compare the two coordinate systems in m/s. For any point
                    # on the box, |dv + dw x r| <= |dv| + radius * |dw|.
                    delta = joint.velocity() - expected
                    radius = np.linalg.norm([0.1, 0.1, 0.05])
                    point_speed_error = np.linalg.norm(delta[:, :3], axis=1) + radius * np.linalg.norm(
                        delta[:, 3:], axis=1
                    )
                    test.assertLess(point_speed_error.max(), _MODE_TOLERANCE)


def test_colored_locked_tangent_keeps_friction(test, device):
    """Retain friction along a slider whose other tangent has no mobility, on the fixed-normal pair."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            velocity, direction, overflow = _slide(
                device, 0.0, False, 0.0, True, locked_tangent=True, response="colored", mode=mode
            )
            np.testing.assert_allclose(velocity, direction * (0.2 * 0.3 * 9.81) * 0.5, atol=0.015, rtol=0.03)
            test.assertFalse(overflow.any())


def test_colored_sliding_sphere_rolls_as_on_immediate(test, device):
    """Slide a sphere launched without spin until it rolls at 5/7 of its speed, as on immediate."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            immediate = _mode_trace(test, device, "immediate", mode, 60, scene="sphere")
            colored = _mode_trace(test, device, "colored", mode, 60, scene="sphere")
            np.testing.assert_allclose(colored, immediate, atol=_MODE_TOLERANCE, rtol=0.0)
            speed, spin = colored[-1, 0, 0], colored[-1, 0, 4]
            test.assertAlmostEqual(speed, 2.0 * 5.0 / 7.0, delta=0.02)
            test.assertAlmostEqual(spin * 0.05, speed, delta=1.0e-3)


def test_coulomb_newton_keeps_frictionless_contacts_frictionless(test, device):
    """Slide a sphere on a frictionless plane without spinning it up, free and on a six-DOF joint."""
    for response in ("immediate", "colored"):
        for articulated in (False, True):
            with test.subTest(response=response, articulated=articulated):
                trace = _mode_trace(
                    test, device, response, "coulomb_newton", 60, scene="sphere", articulated=articulated, mu=0.0
                )
                np.testing.assert_allclose(trace[:, 0, :3], np.tile([2.0, 0.0, 0.0], (60, 1)), atol=1.0e-6, rtol=0.0)
                test.assertLess(np.abs(trace[:, 0, 3:]).max(), 1.0e-9)


def test_every_colored_variant_agrees(test, device):
    """Run the coupled update in every colored sweep, agreeing within float32 summation order.

    Every sweep calls the same coupled update, so bisection_desaxce covers them; coulomb_newton also builds
    the block sweeps, which the other tests never select.
    """
    for mode, variants in (
        ("bisection_desaxce", tuple(COLORED_VARIANTS)),
        ("coulomb_newton", ("packed", "block", "block global")),
    ):
        reference = None
        for variant in variants:
            with test.subTest(mode=mode, variant=variant):
                if variant == "staged" and not _colored_staging_supported(device.arch, 1, 2):
                    continue
                kwargs = {"angle": _MODE_SLIP + 0.05, "iterations": 4, "variant": variant}
                # The staged sweep packs one world per block.
                trace = _mode_trace(test, device, "colored", mode, 20, worlds=2, **kwargs)
                if reference is None:
                    reference = trace
                # A bisection or a slip flip turns float32 summation-order differences into larger steps.
                np.testing.assert_allclose(trace[0], reference[0], atol=1.0e-5, rtol=0.0)
                np.testing.assert_allclose(trace, reference, atol=_MODE_TOLERANCE, rtol=0.0)


def test_colored_modes_repeat_bitwise_and_replay(test, device):
    """Repeat three deterministic worlds bitwise in a second scene whose last 10 steps replay a captured step."""
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            kwargs = {"angle": _MODE_SLIP + 0.05, "worlds": 3}
            expected = _mode_trace(test, device, "colored", mode, 12, **kwargs)
            captured = _ModeScene(test, device, "colored", mode, **kwargs)
            trace = list(captured.run(2))
            with wp.ScopedCapture(device=device) as capture:
                captured.step()
            for _ in range(10):
                wp.capture_launch(capture.graph)
                trace.append(captured.velocity())
            np.testing.assert_array_equal(np.asarray(trace), expected)


def test_colored_modes_keep_the_coupled_restrictions(test, device):
    """Keep the coupled modes' restrictions on colored, select point friction by default, and reject plain propagation."""
    model = _ModeScene(test, device, "immediate", "fixed_normal").model
    for mode in _COUPLED_MODES:
        with test.subTest(mode=mode):
            colored = {**_response_options("colored"), "friction_mode": mode}
            with test.assertWarnsRegex(newton.NewtonWarning, "point friction"):
                solver = SolverSteel(model, **colored)
            test.assertEqual(solver.friction_anchor_beta, 0.0)
            test.assertIn(f"_{mode}", solver._pgs_solve_propagation_colored_warp_kernel.key)
            with test.assertRaisesRegex(ValueError, "friction_mode='fixed_normal'"):
                SolverSteel(model, **colored, friction_anchor_beta=0.2)
            with test.assertRaisesRegex(ValueError, "friction_mode"):
                SolverSteel(model, **colored, friction_anchor_beta=0.0, contact_compliance=True)
            for response in ("immediate", "colored"):
                with test.assertRaisesRegex(ValueError, "contact_regularization"):
                    SolverSteel(
                        model,
                        **_response_options(response),
                        friction_mode=mode,
                        friction_anchor_beta=0.0,
                        contact_regularization=1.0,
                    )
            with test.assertRaisesRegex(NotImplementedError, "friction_mode"):
                SolverSteel(
                    model, articulated_contact_response="propagation", friction_mode=mode, friction_anchor_beta=0.0
                )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = SolverSteel(model, **_response_options("colored"))
    test.assertFalse(default._pgs_solve_propagation_colored_warp_kernel.key.endswith(_COUPLED_MODES))


class TestSteelColoredFrictionMode(unittest.TestCase):
    pass


for _fn in (
    test_colored_incline_tracks_immediate,
    test_accelerated_incline_contact_response,
    test_colored_locked_tangent_keeps_friction,
    test_colored_sliding_sphere_rolls_as_on_immediate,
    test_coulomb_newton_keeps_frictionless_contacts_frictionless,
    test_every_colored_variant_agrees,
    test_colored_modes_repeat_bitwise_and_replay,
    test_colored_modes_keep_the_coupled_restrictions,
):
    add_function_test(TestSteelColoredFrictionMode, _fn.__name__, _fn, devices=get_cuda_test_devices())


def _build_loaded_mfgs_model(
    device,
    *,
    num_worlds: int = 2,
    num_arms: int = 4,
    links_per_arm: int = 2,
    num_boxes: int = 4,
) -> newton.Model:
    """Build a ground-loaded articulated (+ optional free-box) scene with active friction from step 0."""
    wb = newton.ModelBuilder()
    # Root box rests slightly penetrating z = 0 (hz = 0.06, center z = 0.059) for immediate dense contacts.
    root = wb.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.059), wp.quat_identity()))
    wb.add_shape_box(root, hx=0.16, hy=0.14, hz=0.06)
    joints = [wb.add_joint_free(root)]
    for bi in range(num_arms):
        ang = 2.0 * np.pi * bi / float(num_arms)
        dx, dy = float(np.cos(ang)), float(np.sin(ang))
        parent = root
        for li in range(links_per_arm):
            # Vertical capsules (radius=0.025, half_height=0.035 -> half-extent 0.06). Keep at most the
            # distal 2 links per arm near the ground (inner links at z=0.25 > rigid_gap + 0.06) so large
            # articulated-only scenes stay comfortably under 256 rows without overflow warnings.
            z_link = 0.059 if li >= links_per_arm - 2 else 0.25
            pos = wp.vec3(dx * (0.20 + 0.09 * li), dy * (0.20 + 0.09 * li), z_link)
            body = wb.add_link(xform=wp.transform(pos, wp.quat_identity()))
            wb.add_shape_capsule(body, radius=0.025, half_height=0.035)
            prev_z = 0.059 if (li == 0 or (li - 1) >= links_per_arm - 2) else 0.25
            p_off = wp.vec3(dx * (0.16 if li == 0 else 0.09), dy * (0.16 if li == 0 else 0.09), z_link - prev_z)
            joints.append(
                wb.add_joint_revolute(
                    parent=parent,
                    child=body,
                    parent_xform=wp.transform(p_off, wp.quat_identity()),
                    child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                    axis=wp.vec3(-dy, dx, 0.0),
                )
            )
            parent = body
    wb.add_articulation(joints)
    for bi in range(num_boxes):
        # Free boxes (hz=0.06, z=0.059) touch ground immediately so MF friction pairs carry real normal load.
        b = wb.add_body(xform=wp.transform(wp.vec3(0.45 + 0.18 * bi, 0.45, 0.059), wp.quat_identity()))
        wb.add_shape_box(b, hx=0.06, hy=0.06, hz=0.06)

    scene = newton.ModelBuilder()
    scene.add_ground_plane()
    for w in range(num_worlds):
        scene.add_world(wb, xform=wp.transform(wp.vec3(w * 3.0, 0.0, 0.0), wp.quat_identity()))
    return scene.finalize(device=device)


def _init_tangential_state(model: newton.Model, robot_dofs: int, num_boxes: int) -> newton.State:
    """Create a state with tangential velocities producing both sliding and sticking friction pairs."""
    state = model.state()
    qd = state.joint_qd.numpy().copy()
    world_dofs = robot_dofs + 6 * num_boxes
    num_worlds = qd.shape[0] // world_dofs
    for w in range(num_worlds):
        base = w * world_dofs
        qd[base] = 0.45
        qd[base + 1] = -0.20
        for bi in range(num_boxes):
            b_base = base + robot_dofs + 6 * bi
            # First half slide faster; second half start near sticking threshold.
            qd[b_base] = 0.65 if bi < num_boxes // 2 else 0.04
            qd[b_base + 1] = 0.25 if bi < num_boxes // 2 else -0.02
    state.joint_qd.assign(qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state


def _max_friction_impulse(row_types: np.ndarray, impulses: np.ndarray, counts: np.ndarray) -> float:
    """Return the maximum absolute friction impulse across all active rows."""
    max_val = 0.0
    for w, count in enumerate(counts):
        c = int(count)
        if c <= 0:
            continue
        rt = row_types[w, :c]
        imp = impulses[w, :c]
        mask = rt == PGS_CONSTRAINT_TYPE_FRICTION
        if np.any(mask):
            max_val = max(max_val, float(np.max(np.abs(imp[mask]))))
    return max_val


def test_mfgs_resident_and_streamed_metadata_agree_bitwise(test, device):
    """Resident and streamed MF-GS sweeps match bit-for-bit on loaded friction contacts and agree with CPU."""
    robot_dofs, num_boxes = 14, 4
    model = _build_loaded_mfgs_model(device, num_boxes=num_boxes)
    model_cpu = _build_loaded_mfgs_model("cpu", num_boxes=num_boxes)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    pipeline_cpu = newton.CollisionPipeline(model_cpu, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    for momentum in (False, True):
        with test.subTest(nesterov_momentum=momentum):
            # Assert pair_cache matches so resident (256) vs streamed (512) isolates metadata storage only.
            common = {
                "articulated_contact_response": "immediate",
                "iterations": 12,
                "enable_joint_velocity_limits": True,
                "nesterov_momentum": momentum,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            }
            s_res = SolverSteel(model, articulation_constraint_max=256, **common)
            s_str = SolverSteel(model, articulation_constraint_max=512, **common)
            s_cpu = SolverSteel(model_cpu, articulation_constraint_max=256, **common) if not momentum else None

            test.assertTrue(s_res._mfgs_shared_metadata)
            test.assertFalse(s_str._mfgs_shared_metadata)
            test.assertEqual(s_res._mfgs_pair_cache, s_str._mfgs_pair_cache)
            test.assertGreater(s_res._max_world_dofs, 32)

            contacts_res = pipeline.contacts()
            contacts_str = pipeline.contacts()
            contacts_cpu = pipeline_cpu.contacts() if s_cpu is not None else None
            st_a = _init_tangential_state(model, robot_dofs, num_boxes)
            st_b = _init_tangential_state(model, robot_dofs, num_boxes)
            st_c = _init_tangential_state(model_cpu, robot_dofs, num_boxes) if s_cpu is not None else None
            st_a_out, st_b_out = model.state(), model.state()
            st_c_out = model_cpu.state() if s_cpu is not None else None
            ctrl = model.control()
            ctrl_cpu = model_cpu.control() if s_cpu is not None else None

            max_dense_fric = 0.0
            max_mf_fric = 0.0
            for _ in range(16):
                pipeline.collide(st_a, contacts_res)
                s_res.step(st_a, st_a_out, ctrl, contacts_res, 1.0 / 240.0)
                pipeline.collide(st_b, contacts_str)
                s_str.step(st_b, st_b_out, ctrl, contacts_str, 1.0 / 240.0)
                if s_cpu is not None:
                    pipeline_cpu.collide(st_c, contacts_cpu)
                    s_cpu.step(st_c, st_c_out, ctrl_cpu, contacts_cpu, 1.0 / 240.0)
                    st_c, st_c_out = st_c_out, st_c
                max_dense_fric = max(
                    max_dense_fric,
                    _max_friction_impulse(
                        s_res._row_type.numpy(), s_res._impulses.numpy(), s_res._constraint_count.numpy()
                    ),
                )
                max_mf_fric = max(
                    max_mf_fric,
                    _max_friction_impulse(
                        s_res._mf_row_type.numpy(), s_res._mf_impulses.numpy(), s_res._mf_constraint_count.numpy()
                    ),
                )
                st_a, st_a_out = st_a_out, st_a
                st_b, st_b_out = st_b_out, st_b

            test.assertGreater(max_dense_fric, 1.0e-4, "Expected non-zero dense friction impulses")
            test.assertGreater(max_mf_fric, 1.0e-4, "Expected non-zero MF friction impulses")
            np.testing.assert_array_equal(st_a.joint_q.numpy(), st_b.joint_q.numpy())
            np.testing.assert_array_equal(st_a.joint_qd.numpy(), st_b.joint_qd.numpy())
            if s_cpu is not None:
                np.testing.assert_allclose(st_a.joint_q.numpy(), st_c.joint_q.numpy(), atol=5.0e-3, rtol=5.0e-3)
                np.testing.assert_allclose(st_a.joint_qd.numpy(), st_c.joint_qd.numpy(), atol=2.0e-2, rtol=2.0e-2)


def test_mfgs_phased_coupled_and_eager_rebuild_match_reference(test, device):
    """Phased, coupled friction modes, and articulated-only eager_rebuild (m_mf=0, D>32) match reference solves."""
    robot_dofs, num_boxes = 14, 4
    model = _build_loaded_mfgs_model(device, num_boxes=num_boxes)
    model_cpu = _build_loaded_mfgs_model("cpu", num_boxes=num_boxes)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    pipeline_cpu = newton.CollisionPipeline(model_cpu, deterministic=wp.DeterministicMode.RUN_TO_RUN)

    # 1. Phased fixed_normal matches independent CPU fallback and streamed metadata bit-for-bit.
    with test.subTest(row_schedule="phased", friction_mode="fixed_normal"):
        common = {
            "articulated_contact_response": "immediate",
            "iterations": 10,
            "enable_joint_velocity_limits": True,
            "nesterov_momentum": False,
            "row_schedule": "phased",
            "friction_mode": "fixed_normal",
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        }
        s_res = SolverSteel(model, articulation_constraint_max=256, **common)
        s_str = SolverSteel(model, articulation_constraint_max=512, **common)
        s_cpu = SolverSteel(model_cpu, articulation_constraint_max=256, **common)
        test.assertTrue(s_res._mfgs_shared_metadata)
        test.assertFalse(s_str._mfgs_shared_metadata)

        cr, cs, cc = pipeline.contacts(), pipeline.contacts(), pipeline_cpu.contacts()
        a0 = _init_tangential_state(model, robot_dofs, num_boxes)
        b0 = _init_tangential_state(model, robot_dofs, num_boxes)
        c0 = _init_tangential_state(model_cpu, robot_dofs, num_boxes)
        a1, b1, c1 = model.state(), model.state(), model_cpu.state()
        ctrl_gpu, ctrl_cpu = model.control(), model_cpu.control()

        max_dense_fric = 0.0
        max_mf_fric = 0.0
        for step in range(10):
            pipeline.collide(a0, cr)
            s_res.step(a0, a1, ctrl_gpu, cr, 1.0 / 240.0)
            pipeline.collide(b0, cs)
            s_str.step(b0, b1, ctrl_gpu, cs, 1.0 / 240.0)
            if step < 4:
                pipeline_cpu.collide(c0, cc)
                s_cpu.step(c0, c1, ctrl_cpu, cc, 1.0 / 240.0)
                c0, c1 = c1, c0
            max_dense_fric = max(
                max_dense_fric,
                _max_friction_impulse(
                    s_res._row_type.numpy(), s_res._impulses.numpy(), s_res._constraint_count.numpy()
                ),
            )
            max_mf_fric = max(
                max_mf_fric,
                _max_friction_impulse(
                    s_res._mf_row_type.numpy(), s_res._mf_impulses.numpy(), s_res._mf_constraint_count.numpy()
                ),
            )
            a0, a1 = a1, a0
            b0, b1 = b1, b0
            if step == 3:
                np.testing.assert_allclose(a0.joint_q.numpy(), c0.joint_q.numpy(), atol=5.0e-4, rtol=5.0e-4)
                np.testing.assert_allclose(a0.joint_qd.numpy(), c0.joint_qd.numpy(), atol=5.0e-3, rtol=5.0e-3)

        test.assertGreater(max_dense_fric, 1.0e-4)
        test.assertGreater(max_mf_fric, 1.0e-4)
        np.testing.assert_array_equal(a0.joint_q.numpy(), b0.joint_q.numpy())
        np.testing.assert_array_equal(a0.joint_qd.numpy(), b0.joint_qd.numpy())

    # 2. CUDA-only coupled friction modes (bisection, coulomb_newton) agree across resident vs streamed metadata.
    for friction_mode in ("bisection", "coulomb_newton"):
        with test.subTest(row_schedule="interleaved", friction_mode=friction_mode):
            common = {
                "articulated_contact_response": "immediate",
                "iterations": 10,
                "enable_joint_velocity_limits": True,
                "row_schedule": "interleaved",
                "friction_mode": friction_mode,
                "friction_anchor_beta": 0.0,
                "deterministic": wp.DeterministicMode.RUN_TO_RUN,
            }
            s_res = SolverSteel(model, articulation_constraint_max=256, **common)
            s_str = SolverSteel(model, articulation_constraint_max=512, **common)
            test.assertTrue(s_res._mfgs_shared_metadata)
            test.assertFalse(s_str._mfgs_shared_metadata)
            test.assertEqual(s_res._mfgs_pair_cache, s_str._mfgs_pair_cache)

            cr, cs = pipeline.contacts(), pipeline.contacts()
            a0 = _init_tangential_state(model, robot_dofs, num_boxes)
            b0 = _init_tangential_state(model, robot_dofs, num_boxes)
            a1, b1 = model.state(), model.state()
            ctrl_gpu = model.control()

            max_dense_fric = 0.0
            max_mf_fric = 0.0
            for _ in range(10):
                pipeline.collide(a0, cr)
                s_res.step(a0, a1, ctrl_gpu, cr, 1.0 / 240.0)
                pipeline.collide(b0, cs)
                s_str.step(b0, b1, ctrl_gpu, cs, 1.0 / 240.0)
                max_dense_fric = max(
                    max_dense_fric,
                    _max_friction_impulse(
                        s_res._row_type.numpy(), s_res._impulses.numpy(), s_res._constraint_count.numpy()
                    ),
                )
                max_mf_fric = max(
                    max_mf_fric,
                    _max_friction_impulse(
                        s_res._mf_row_type.numpy(), s_res._mf_impulses.numpy(), s_res._mf_constraint_count.numpy()
                    ),
                )
                a0, a1 = a1, a0
                b0, b1 = b1, b0

            test.assertGreater(max_dense_fric, 1.0e-4)
            test.assertGreater(max_mf_fric, 1.0e-4)
            # Resident and streamed metadata compile distinct kernels; the coupled root searches
            # (bisection / coulomb_newton) turn 1-ULP codegen differences into bracket-level steps,
            # so compare layouts within solver tolerance rather than bit-for-bit (cf. _MODE_TOLERANCE).
            np.testing.assert_allclose(a0.joint_q.numpy(), b0.joint_q.numpy(), atol=_MODE_TOLERANCE, rtol=0.0)
            np.testing.assert_allclose(a0.joint_qd.numpy(), b0.joint_qd.numpy(), atol=1.0e-3, rtol=0.0)

    # 3. Articulated-only D=34 (>32), M_D>32, m_mf=0, nesterov_momentum=True exercises dense_first_sweep_scan_guard.
    with test.subTest(case="articulated_only_eager_rebuild_scan_guard"):
        art_dofs = 6 + 4 * 7
        m_art = _build_loaded_mfgs_model(device, num_worlds=2, num_arms=4, links_per_arm=7, num_boxes=0)
        p_art = newton.CollisionPipeline(m_art, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        opts_art = {
            "articulated_contact_response": "immediate",
            "iterations": 12,
            "nesterov_momentum": True,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        }
        # Force dense MF-GS rather than sparse solve so _get_pgs_solve_mf_gs_kernel runs with m_mf == 0.
        with kernel_overrides({"sparse_mass_matrix": False}):
            s_res = SolverSteel(m_art, articulation_constraint_max=256, **opts_art)
            s_str = SolverSteel(m_art, articulation_constraint_max=512, **opts_art)
        test.assertGreater(s_res._max_world_dofs, 32)
        test.assertGreater(s_res._articulation_constraint_max, 32)
        test.assertTrue(s_res._mfgs_shared_metadata)
        test.assertFalse(s_str._mfgs_shared_metadata)
        test.assertEqual(s_res._mfgs_pair_cache, s_str._mfgs_pair_cache)

        cr, cs = p_art.contacts(), p_art.contacts()
        g0 = _init_tangential_state(m_art, art_dofs, 0)
        h0 = _init_tangential_state(m_art, art_dofs, 0)
        g1, h1 = m_art.state(), m_art.state()
        ctrl_g = m_art.control()
        max_rows = 0
        max_fric = 0.0
        for _ in range(10):
            p_art.collide(g0, cr)
            s_res.step(g0, g1, ctrl_g, cr, 1.0 / 240.0)
            p_art.collide(h0, cs)
            s_str.step(h0, h1, ctrl_g, cs, 1.0 / 240.0)
            max_rows = max(max_rows, int(s_res._constraint_count.numpy().max()))
            test.assertEqual(int(s_res._mf_constraint_count.numpy().max()), 0)
            max_fric = max(
                max_fric,
                _max_friction_impulse(
                    s_res._row_type.numpy(), s_res._impulses.numpy(), s_res._constraint_count.numpy()
                ),
            )
            g0, g1 = g1, g0
            h0, h1 = h1, h0
        test.assertGreater(max_rows, 32, "Expected m_dense > 32 to trigger eager_rebuild support scan")
        test.assertGreater(max_fric, 1.0e-4)
        np.testing.assert_array_equal(g0.joint_q.numpy(), h0.joint_q.numpy())
        np.testing.assert_array_equal(g0.joint_qd.numpy(), h0.joint_qd.numpy())


def _launch_mfgs_unit_block(
    device,
    *,
    num_dofs: int,
    num_rows: int,
    row_types: list[int],
    parents: list[int],
    rhs: list[float],
    initial: list[float],
    iterations: int = 1,
    friction_start_iteration: int = 0,
    nesterov_momentum: bool = False,
    pair_cache: bool = False,
    shared_metadata: bool = True,
    capacity: int = 32,
):
    """Launch _get_pgs_solve_mf_gs_kernel on a synthetic unit-Jacobian block with controllable edge cases."""
    J = np.zeros((1, capacity, num_dofs), dtype=np.float32)
    Y = np.zeros((1, capacity, num_dofs), dtype=np.float32)
    for r in range(num_rows):
        J[0, r, r] = 1.0
        Y[0, r, r] = 1.0
    rt = np.full((1, capacity), -1, dtype=np.int32)
    rt[0, :num_rows] = row_types
    par = np.full((1, capacity), -1, dtype=np.int32)
    par[0, :num_rows] = parents
    rhs_arr = np.zeros((1, capacity), dtype=np.float32)
    rhs_arr[0, :num_rows] = rhs
    diag_arr = np.zeros((1, capacity), dtype=np.float32)
    diag_arr[0, :num_rows] = 1.0
    imp_np = np.zeros((1, capacity), dtype=np.float32)
    imp_np[0, :num_rows] = initial
    v_init = np.zeros((num_dofs,), dtype=np.float32)
    v_init[:num_rows] = initial

    impulses = wp.array(imp_np, dtype=float, device=device)
    v_out = wp.array(v_init, dtype=float, device=device)
    mom_scratch = wp.zeros((1, 2 * (capacity + 1)), dtype=float, device=device) if nesterov_momentum else None
    kernel = _get_pgs_solve_mf_gs_kernel(
        capacity,
        1,
        num_dofs,
        wp.get_device(device).arch,
        has_dense_velocity_limit_rows=False,
        shared_metadata=shared_metadata,
        pair_cache=pair_cache,
        nesterov_momentum=nesterov_momentum,
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            None,
            wp.array([num_rows], dtype=int, device=device),
            wp.array([list(range(num_dofs))], dtype=int, device=device),
            wp.array(rhs_arr, dtype=float, device=device),
            wp.array(diag_arr, dtype=float, device=device),
            impulses,
            wp.array(J, dtype=float, device=device),
            wp.array(Y, dtype=float, device=device),
            wp.array(rt, dtype=int, device=device),
            wp.array(par, dtype=int, device=device),
            wp.full((1, capacity), 0.5, dtype=float, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(5)),
            wp.full((2,), -1, dtype=int, device=device),
            wp.zeros((2,), dtype=float, device=device),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1,), dtype=int, device=device),
            wp.zeros((1, 4), dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1, 6), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.ones((1, 1), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            mom_scratch,
            None,
            wp.zeros((1,), dtype=int, device=device),
            iterations,
            1.0,
            0,
            0,
            0,
            friction_start_iteration,
            0,
        ],
        outputs=[v_out],
        block_dim=32,
        device=device,
    )
    return impulses.numpy()[0, :num_rows], v_out.numpy()[:num_rows]


def test_mfgs_fastpath_edge_branches_and_d_regimes(test, device):
    """Cover warmstart radius==0 release, friction_start_iteration, trailing T1, and D<=32/33..128/>128 regimes."""
    pair_types = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    pair_parents = [-1, 0, 0]

    # 1. Warm-started radius == 0 release: separating normal zeros both tangents (with +0.0 sign bits,
    # including T2-only and -0.0 seeds) and subtracts Y @ old from v.
    for pair_cache, shared_meta in ((False, True), (True, True), (False, False)):
        for initial in ([0.0, 0.4, -0.3], [0.0, 0.0, -0.3], [0.0, -0.0, -0.0]):
            with test.subTest(
                case="warmstart_zero_radius", pair_cache=pair_cache, shared_metadata=shared_meta, initial=initial
            ):
                imp, vel = _launch_mfgs_unit_block(
                    device,
                    num_dofs=3,
                    num_rows=3,
                    row_types=pair_types,
                    parents=pair_parents,
                    rhs=[1.0, 0.0, 0.0],
                    initial=initial,
                    pair_cache=pair_cache,
                    shared_metadata=shared_meta,
                )
                np.testing.assert_array_equal(imp.view(np.uint32), np.zeros(3, dtype=np.uint32))
                np.testing.assert_allclose(vel, np.zeros(3, dtype=np.float32), atol=1.0e-6)

    # 2. friction_start_iteration > 0 zeros both T1 and T2 impulses on the first sweep.
    imp_fsi, _ = _launch_mfgs_unit_block(
        device,
        num_dofs=3,
        num_rows=3,
        row_types=pair_types,
        parents=pair_parents,
        rhs=[-2.0, 1.0, -1.0],
        initial=[1.0, 0.25, -0.25],
        iterations=1,
        friction_start_iteration=2,
    )
    np.testing.assert_array_equal(imp_fsi[1:3], np.zeros(2, dtype=np.float32))

    # 3. Trailing T1 truncated at dense_main_end (m_dense=2, no T2 row) falls back cleanly without OOB.
    imp_trunc, vel_trunc = _launch_mfgs_unit_block(
        device,
        num_dofs=3,
        num_rows=2,
        row_types=[PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION],
        parents=[-1, 0],
        rhs=[-2.0, 0.5],
        initial=[0.0, 0.0],
    )
    test.assertTrue(np.all(np.isfinite(imp_trunc)))
    test.assertTrue(np.all(np.isfinite(vel_trunc)))
    test.assertAlmostEqual(float(imp_trunc[0]), 2.0, places=5)

    # 4. Momentum unroll regimes (D=3, 40, 136) and pair_cache=True/False agree on active sliding friction.
    ref_imp, ref_vel = _launch_mfgs_unit_block(
        device,
        num_dofs=3,
        num_rows=3,
        row_types=pair_types,
        parents=pair_parents,
        rhs=[-2.0, 3.0, -4.0],
        initial=[0.0, 0.0, 0.0],
        iterations=4,
        nesterov_momentum=True,
    )
    test.assertGreater(float(np.max(np.abs(ref_imp[1:3]))), 0.1)
    imp_pc, vel_pc = _launch_mfgs_unit_block(
        device,
        num_dofs=3,
        num_rows=3,
        row_types=pair_types,
        parents=pair_parents,
        rhs=[-2.0, 3.0, -4.0],
        initial=[0.0, 0.0, 0.0],
        iterations=4,
        pair_cache=True,
        nesterov_momentum=True,
    )
    np.testing.assert_allclose(imp_pc, ref_imp, atol=1.0e-6)
    np.testing.assert_allclose(vel_pc, ref_vel, atol=1.0e-6)
    for num_dofs in (40, 136):
        with test.subTest(case="momentum_d_regime", num_dofs=num_dofs):
            imp_d, vel_d = _launch_mfgs_unit_block(
                device,
                num_dofs=num_dofs,
                num_rows=3,
                row_types=pair_types,
                parents=pair_parents,
                rhs=[-2.0, 3.0, -4.0],
                initial=[0.0, 0.0, 0.0],
                iterations=4,
                nesterov_momentum=True,
            )
            np.testing.assert_array_equal(imp_d, ref_imp)
            np.testing.assert_array_equal(vel_d, ref_vel)


def _lcg_ints(count: int, seed: int = 20261208) -> np.ndarray:
    """Deterministic integer draws in [-3, 3] independent of NumPy RNG versions and host BLAS."""
    state = seed & 0x7FFFFFFF
    out = np.empty(count, dtype=np.int64)
    for i in range(count):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = ((state >> 16) % 7) - 3
    return out


def _build_coupled_mfgs_block(
    *,
    num_dofs: int,
    capacity: int,
    num_dense_contacts: int,
    include_mf: bool,
    unit_diag_first_contact: bool = False,
) -> dict:
    """Build a deterministic coupled dense (+ optional MF) sliding friction block using exact integer math."""
    # Exact int64 draws and matrix products scaled by powers of 2 avoid host BLAS/RNG differences across CPUs.
    n_blocks = (num_dofs + 5) // 6
    draws = _lcg_ints(n_blocks * 36 + num_dense_contacts * 18 + 36 + num_dofs)
    pos = 0

    M_inv_int = np.zeros((num_dofs, num_dofs), dtype=np.int64)
    for b in range(0, num_dofs, 6):
        sz = min(6, num_dofs - b)
        A = draws[pos : pos + sz * sz].reshape(sz, sz)
        pos += sz * sz
        M_inv_int[b : b + sz, b : b + sz] = A @ A.T + np.eye(sz, dtype=np.int64) * 12

    num_rows = num_dense_contacts * 3
    J = np.zeros((1, capacity, num_dofs), dtype=np.float32)
    Y = np.zeros((1, capacity, num_dofs), dtype=np.float32)
    rt = np.full((1, capacity), -1, dtype=np.int32)
    par = np.full((1, capacity), -1, dtype=np.int32)
    rhs = np.zeros((1, capacity), dtype=np.float32)
    diag = np.zeros((1, capacity), dtype=np.float32)
    imp = np.zeros((1, capacity), dtype=np.float32)
    mu = np.full((1, capacity), 0.35, dtype=np.float32)

    for c in range(num_dense_contacts):
        r0 = 3 * c
        rt[0, r0 : r0 + 3] = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
        par[0, r0 + 1 : r0 + 3] = r0
        d0 = 6 * (c % (num_dofs // 6))
        Jc_int = draws[pos : pos + 18].reshape(3, 6).copy()
        pos += 18
        Jc_int[0, 0] += 4
        Jc_int[1, 1] += 4
        Jc_int[2, 2] += 4
        J_row_int = np.zeros((3, num_dofs), dtype=np.int64)
        J_row_int[:, d0 : d0 + 6] = Jc_int
        Y_row_int = J_row_int @ M_inv_int
        J[0, r0 : r0 + 3] = (J_row_int / np.float64(4.0)).astype(np.float32)
        Y[0, r0 : r0 + 3] = (Y_row_int / np.float64(64.0)).astype(np.float32)
        for k in range(3):
            diag_int = int(np.sum(J_row_int[k] * Y_row_int[k]))
            diag[0, r0 + k] = np.float32(diag_int / np.float64(256.0))
        rhs[0, r0] = np.float32(-2.75 - 0.125 * c)
        rhs[0, r0 + 1] = np.float32((3.25 if c % 2 == 0 else -3.25) + 0.125 * c)
        rhs[0, r0 + 2] = np.float32((-2.75 if c % 3 == 0 else 2.75) - 0.125 * c)
        imp[0, r0] = np.float32(0.75 + 0.0625 * c)
        imp[0, r0 + 1] = np.float32(0.25 if c % 2 == 0 else -0.25)
        imp[0, r0 + 2] = np.float32(-0.1875 if c % 2 == 0 else 0.1875)

    mf_cap = 8 if include_mf else 1
    mf_count = 3 if include_mf else 0
    mf_meta = np.zeros((1, mf_cap * 4), dtype=np.int32)
    mf_imp = np.zeros((1, mf_cap), dtype=np.float32)
    mf_Ja = np.zeros((1, mf_cap, 6), dtype=np.float32)
    mf_Jb = np.zeros((1, mf_cap, 6), dtype=np.float32)
    mf_Ma = np.zeros((1, mf_cap, 6), dtype=np.float32)
    mf_Mb = np.zeros((1, mf_cap, 6), dtype=np.float32)
    mf_mu = np.full((1, mf_cap), 0.35, dtype=np.float32)
    if include_mf:
        dof_a, dof_b = 0, 6
        packed_dofs = np.int32(((dof_a & 0xFFFF) << 16) | (dof_b & 0xFFFF))
        mf_Ja_int = draws[pos : pos + 18].reshape(3, 6).copy()
        pos += 18
        mf_Jb_int = draws[pos : pos + 18].reshape(3, 6).copy()
        pos += 18
        mf_Ja_int[:, :3] += np.eye(3, dtype=np.int64) * 4
        mf_Jb_int[:, :3] -= np.eye(3, dtype=np.int64) * 4
        mf_Ma_int = mf_Ja_int @ M_inv_int[0:6, 0:6]
        mf_Mb_int = mf_Jb_int @ M_inv_int[6:12, 6:12]
        mf_Ja[0, :3] = (mf_Ja_int / np.float64(4.0)).astype(np.float32)
        mf_Jb[0, :3] = (mf_Jb_int / np.float64(4.0)).astype(np.float32)
        mf_Ma[0, :3] = (mf_Ma_int / np.float64(64.0)).astype(np.float32)
        mf_Mb[0, :3] = (mf_Mb_int / np.float64(64.0)).astype(np.float32)
        mf_rhs_vals = [np.float32(-3.25), np.float32(3.75), np.float32(-2.75)]
        mf_imp[0, :3] = [np.float32(0.75), np.float32(0.1875), np.float32(-0.25)]
        mf_rts = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
        mf_pars = [-1, 0, 0]
        for k in range(3):
            if unit_diag_first_contact:
                # Exact power-of-2 diagonal so 1.0f / (1.0f / d) == d bit-for-bit between dense and MF paths.
                d_k = np.float32(2.0)
            else:
                d_int = int(np.sum(mf_Ja_int[k] * mf_Ma_int[k]) + np.sum(mf_Jb_int[k] * mf_Mb_int[k]))
                d_k = np.float32(d_int / np.float64(256.0))
            inv_d = np.float32(np.float32(1.0) / d_k)
            mf_meta[0, k * 4 + 0] = packed_dofs
            mf_meta[0, k * 4 + 1] = inv_d.view(np.int32)
            mf_meta[0, k * 4 + 2] = mf_rhs_vals[k].view(np.int32)
            mf_meta[0, k * 4 + 3] = np.int32((mf_pars[k] << MF_META_ROW_TYPE_BITS) | mf_rts[k])

    v_init = (draws[pos : pos + num_dofs] / np.float64(4.0)).astype(np.float32)
    return {
        "num_dofs": num_dofs,
        "capacity": capacity,
        "num_rows": num_rows,
        "J": J,
        "Y": Y,
        "rt": rt,
        "par": par,
        "rhs": rhs,
        "diag": diag,
        "imp": imp,
        "mu": mu,
        "mf_cap": mf_cap,
        "mf_count": mf_count,
        "mf_meta": mf_meta,
        "mf_imp": mf_imp,
        "mf_Ja": mf_Ja,
        "mf_Jb": mf_Jb,
        "mf_Ma": mf_Ma,
        "mf_Mb": mf_Mb,
        "mf_mu": mf_mu,
        "v_init": v_init,
    }


def _launch_coupled_mfgs_block(
    device,
    blk: dict,
    *,
    iterations: int,
    nesterov_momentum: bool,
    pair_cache: bool,
    shared_metadata: bool,
):
    """Run _get_pgs_solve_mf_gs_kernel on a coupled dense (+ optional MF) block and return raw float32 outputs."""
    cap = blk["capacity"]
    mf_cap = blk["mf_cap"]
    D = blk["num_dofs"]
    impulses = wp.array(blk["imp"].copy(), dtype=float, device=device)
    mf_impulses = wp.array(blk["mf_imp"].copy(), dtype=float, device=device)
    v_out = wp.array(blk["v_init"].copy(), dtype=float, device=device)
    mom_scratch = wp.zeros((1, 2 * (cap + mf_cap)), dtype=float, device=device) if nesterov_momentum else None
    kernel = _get_pgs_solve_mf_gs_kernel(
        cap,
        mf_cap,
        D,
        wp.get_device(device).arch,
        has_dense_velocity_limit_rows=False,
        shared_metadata=shared_metadata,
        pair_cache=pair_cache,
        nesterov_momentum=nesterov_momentum,
    )
    wp.launch_tiled(
        kernel,
        dim=[1],
        inputs=[
            None,
            wp.array([blk["num_rows"]], dtype=int, device=device),
            wp.array([list(range(D))], dtype=int, device=device),
            wp.array(blk["rhs"], dtype=float, device=device),
            wp.array(blk["diag"], dtype=float, device=device),
            impulses,
            wp.array(blk["J"], dtype=float, device=device),
            wp.array(blk["Y"], dtype=float, device=device),
            wp.array(blk["rt"], dtype=int, device=device),
            wp.array(blk["par"], dtype=int, device=device),
            wp.array(blk["mu"], dtype=float, device=device),
            *(wp.zeros((1, 1), dtype=float, device=device) for _ in range(5)),
            wp.full((2,), -1, dtype=int, device=device),
            wp.zeros((2,), dtype=float, device=device),
            wp.array([blk["mf_count"]], dtype=int, device=device),
            wp.array([blk["mf_count"]], dtype=int, device=device),
            wp.array(blk["mf_meta"], dtype=int, device=device),
            mf_impulses,
            wp.array(blk["mf_Ja"], dtype=float, device=device),
            wp.array(blk["mf_Jb"], dtype=float, device=device),
            wp.array(blk["mf_Ma"], dtype=float, device=device),
            wp.array(blk["mf_Mb"], dtype=float, device=device),
            wp.array(blk["mf_mu"], dtype=float, device=device),
            wp.ones((1, cap), dtype=float, device=device),
            wp.ones((1, mf_cap), dtype=float, device=device),
            wp.full((1, 1), -1, dtype=int, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            wp.zeros((1, 1), dtype=float, device=device),
            mom_scratch,
            None,
            wp.zeros((1,), dtype=int, device=device),
            iterations,
            1.0,
            0,
            0,
            0,
            0,
            0,
        ],
        outputs=[v_out],
        block_dim=32,
        device=device,
    )
    return (
        impulses.numpy()[0, : blk["num_rows"]].copy(),
        mf_impulses.numpy()[0, : blk["mf_count"]].copy(),
        v_out.numpy().copy(),
    )


def test_mfgs_fastpath_and_mf_lanes_match_non_fastpath_bitwise(test, device):
    """Pin dense fast-path, MF unified lanes, and momentum unroll bit-for-bit against non-fast-path references."""
    # 1. Dense fast-path vs legacy dense_friction_update (1-sweep and 4-sweep, across pair_cache & shared_metadata).
    # Each of the 11 coupled sliding contacts (33 rows > 32, D=36 > 32, m_mf=0) touches only 6 DOFs (<= 32), so
    # launching iterations=1 with nesterov_momentum=True stays on eager_rebuild=True during iter 0 and runs the
    # legacy dense_friction_update path without ever entering dense_friction_pair_fastpath. Repeating that 1-sweep
    # legacy launch k times carries only (imp, v_out) and gives a same-GPU, Warp-version-independent bitwise
    # reference for k-sweep dense_friction_pair_fastpath runs. Reversing self-before-sibling fails all 6 subtests.
    blk_dense = _build_coupled_mfgs_block(num_dofs=36, capacity=40, num_dense_contacts=11, include_mf=False)
    for sweeps in (1, 4):
        leg_blk = {**blk_dense, "imp": blk_dense["imp"].copy(), "v_init": blk_dense["v_init"].copy()}
        for _ in range(sweeps):
            leg_di, _, leg_v = _launch_coupled_mfgs_block(
                device, leg_blk, iterations=1, nesterov_momentum=True, pair_cache=False, shared_metadata=True
            )
            leg_blk["imp"][0, : blk_dense["num_rows"]] = leg_di
            leg_blk["v_init"] = leg_v
        for pair_cache, shared_meta in ((False, True), (True, True), (False, False)):
            with test.subTest(case="fast_vs_legacy", sweeps=sweeps, pair_cache=pair_cache, shared_metadata=shared_meta):
                fast_di, _, fast_v = _launch_coupled_mfgs_block(
                    device,
                    blk_dense,
                    iterations=sweeps,
                    nesterov_momentum=False,
                    pair_cache=pair_cache,
                    shared_metadata=shared_meta,
                )
                np.testing.assert_array_equal(fast_di.view(np.uint32), leg_di.view(np.uint32))
                np.testing.assert_array_equal(fast_v.view(np.uint32), leg_v.view(np.uint32))

    # 2. Momentum unroll (D=12 / D=36, ELEMS_PER_LANE <= 4) vs unmodified warp_momentum loop (D=136, ELEMS_PER_LANE=5)
    # on coupled sliding dense + MF contacts with identical leading 12 DOFs.
    blk_base = _build_coupled_mfgs_block(num_dofs=12, capacity=32, num_dense_contacts=2, include_mf=True)

    def _pad_block_dofs(src: dict, target_dofs: int) -> dict:
        J_pad = np.zeros((1, src["capacity"], target_dofs), dtype=np.float32)
        Y_pad = np.zeros((1, src["capacity"], target_dofs), dtype=np.float32)
        J_pad[:, :, :12] = src["J"]
        Y_pad[:, :, :12] = src["Y"]
        v_pad = np.zeros((target_dofs,), dtype=np.float32)
        v_pad[:12] = src["v_init"]
        return {**src, "num_dofs": target_dofs, "J": J_pad, "Y": Y_pad, "v_init": v_pad}

    ref_di, ref_mi, ref_v = _launch_coupled_mfgs_block(
        device,
        _pad_block_dofs(blk_base, 136),
        iterations=4,
        nesterov_momentum=True,
        pair_cache=False,
        shared_metadata=True,
    )
    for target_dofs in (12, 36):
        with test.subTest(case="momentum_unroll_vs_d136", num_dofs=target_dofs):
            di, mi, v = _launch_coupled_mfgs_block(
                device,
                _pad_block_dofs(blk_base, target_dofs),
                iterations=4,
                nesterov_momentum=True,
                pair_cache=False,
                shared_metadata=True,
            )
            np.testing.assert_array_equal(di.view(np.uint32), ref_di.view(np.uint32))
            np.testing.assert_array_equal(mi.view(np.uint32), ref_mi.view(np.uint32))
            np.testing.assert_array_equal(v[:12].view(np.uint32), ref_v[:12].view(np.uint32))

    # 3. MF unified lanes (0..5 / 6..11, sib_MiJt reuse, int4 sib_meta) vs legacy dense_friction_update on the
    # exact same 2-body coupled sliding contact (exact power-of-2 diag so 1.0f / (1.0f / d) == d bit-for-bit).
    blk_mf = _build_coupled_mfgs_block(
        num_dofs=12, capacity=32, num_dense_contacts=0, include_mf=True, unit_diag_first_contact=True
    )
    mf_only_imp = _launch_coupled_mfgs_block(
        device, blk_mf, iterations=1, nesterov_momentum=False, pair_cache=False, shared_metadata=True
    )
    # Build matching legacy dense block: contact 0 carries the exact same 12-DOF J/Y/rhs/imp/diag, padded with
    # 10 dummy zero-Jacobian contacts (33 rows > 32, D=36 > 32, m_mf=0, mom=True) to stay on the legacy path.
    blk_leg_mf = _build_coupled_mfgs_block(num_dofs=36, capacity=40, num_dense_contacts=11, include_mf=False)
    blk_leg_mf["J"].fill(0.0)
    blk_leg_mf["Y"].fill(0.0)
    blk_leg_mf["rhs"].fill(0.0)
    blk_leg_mf["diag"].fill(0.0)
    blk_leg_mf["imp"].fill(0.0)
    blk_leg_mf["rt"][0, 3:33] = PGS_CONSTRAINT_TYPE_CONTACT
    blk_leg_mf["par"][0, 3:33] = -1
    blk_leg_mf["v_init"] = np.zeros((36,), dtype=np.float32)
    blk_leg_mf["v_init"][:12] = blk_mf["v_init"]
    blk_leg_mf["J"][0, :3, 0:6] = blk_mf["mf_Ja"][0, :3]
    blk_leg_mf["J"][0, :3, 6:12] = blk_mf["mf_Jb"][0, :3]
    blk_leg_mf["Y"][0, :3, 0:6] = blk_mf["mf_Ma"][0, :3]
    blk_leg_mf["Y"][0, :3, 6:12] = blk_mf["mf_Mb"][0, :3]
    blk_leg_mf["rhs"][0, :3] = [np.float32(-3.25), np.float32(3.75), np.float32(-2.75)]
    blk_leg_mf["diag"][0, :3] = np.float32(2.0)
    blk_leg_mf["imp"][0, :3] = blk_mf["mf_imp"][0, :3]
    leg_mf_di, _, leg_mf_v = _launch_coupled_mfgs_block(
        device, blk_leg_mf, iterations=1, nesterov_momentum=True, pair_cache=False, shared_metadata=True
    )
    with test.subTest(case="mf_unified_lanes_vs_dense_legacy"):
        np.testing.assert_array_equal(mf_only_imp[1].view(np.uint32), leg_mf_di[:3].view(np.uint32))
        np.testing.assert_array_equal(mf_only_imp[2].view(np.uint32), leg_mf_v[:12].view(np.uint32))

    # 4. Separating (radius == 0) contacts seeded with -0.0 or T2-only impulses match legacy dense_friction_update
    # bit-for-bit (clearing -0.0 to +0.0, 0x00000000, on the zero-load early exit).
    blk_zero = _build_coupled_mfgs_block(num_dofs=36, capacity=40, num_dense_contacts=11, include_mf=False)
    blk_zero["v_init"] = np.zeros((36,), dtype=np.float32)
    blk_zero["imp"].fill(0.0)
    for c in range(11):
        blk_zero["rhs"][0, 3 * c] = np.float32(16.0)
        blk_zero["rhs"][0, 3 * c + 1] = np.float32(0.0)
        blk_zero["rhs"][0, 3 * c + 2] = np.float32(0.0)
    neg_zero = np.float32(-0.0)
    blk_zero["imp"][0, 1:3] = [neg_zero, neg_zero]
    blk_zero["imp"][0, 4:6] = [neg_zero, np.float32(0.0)]
    blk_zero["imp"][0, 7:9] = [np.float32(0.0), neg_zero]
    blk_zero["imp"][0, 10:12] = [np.float32(0.0), np.float32(-0.3)]
    leg_z_di, _, leg_z_v = _launch_coupled_mfgs_block(
        device, blk_zero, iterations=1, nesterov_momentum=True, pair_cache=False, shared_metadata=True
    )
    for pair_cache, shared_meta in ((False, True), (True, True), (False, False)):
        with test.subTest(
            case="zero_radius_negative_zero_vs_legacy", pair_cache=pair_cache, shared_metadata=shared_meta
        ):
            fast_z_di, _, fast_z_v = _launch_coupled_mfgs_block(
                device,
                blk_zero,
                iterations=1,
                nesterov_momentum=False,
                pair_cache=pair_cache,
                shared_metadata=shared_meta,
            )
            np.testing.assert_array_equal(fast_z_di.view(np.uint32), leg_z_di.view(np.uint32))
            np.testing.assert_array_equal(fast_z_di.view(np.uint32), np.zeros(33, dtype=np.uint32))
            np.testing.assert_array_equal(fast_z_v.view(np.uint32), leg_z_v.view(np.uint32))


class TestSteelMfgsFrictionPrefetch(unittest.TestCase):
    """Regression tests for MF-GS fused friction-pair prefetch reuse, streamed metadata, and momentum sweeps."""


for _fn in (
    test_mfgs_resident_and_streamed_metadata_agree_bitwise,
    test_mfgs_phased_coupled_and_eager_rebuild_match_reference,
    test_mfgs_fastpath_edge_branches_and_d_regimes,
    test_mfgs_fastpath_and_mf_lanes_match_non_fastpath_bitwise,
):
    add_function_test(TestSteelMfgsFrictionPrefetch, _fn.__name__, _fn, devices=get_cuda_test_devices())


if __name__ == "__main__":
    unittest.main()
