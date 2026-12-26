# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental rolling and spin friction rows on SolverSteel free-body contacts (``ShapeFrictionMode``)."""

import itertools
import math
import unittest
import warnings
from typing import NamedTuple
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton._src.sim.shape_contact_pairs import _ShapeContactPairs
from newton._src.solvers.steel import solver_steel
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.friction_patches import FrictionPatches, free_rigid_angular_friction_coefficients
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_TORSION,
    PROPAGATION_UNIT_META,
    PROPAGATION_UNIT_RING,
    accumulate_free_rigid_angular_wrenches_from_impulses,
    build_mf_contact_rows,
)
from newton._src.solvers.steel.solver_steel import (
    _PROPAGATION_WORLDS_PER_BLOCK,
    PROPAGATION_UNIT_STD_WORD,
    _colored_staging_supported,
    _get_pgs_solve_propagation_colored_block_kernel,
    _get_pgs_solve_propagation_colored_warp_kernel,
    _get_pgs_solve_propagation_contact_kernel,
)
from newton.solvers import SolverBase, SolverSteel
from newton.tests.steel._fixtures import COLORED_VARIANTS, select_colored_variant, set_torsion_radius
from newton.tests.unittest_utils import add_function_test, get_test_devices, requires

_DT = 1.0 / 480.0
_RUN_TO_RUN = wp.DeterministicMode.RUN_TO_RUN
_RADIUS = 0.03
_MASS = 0.1
_GRAVITY = 9.81
_ROLLING = {"linear": (0.0, -0.3, 0.0), "angular": (10.0, 0.0, 0.0)}
# Principal moments 0.6, 1 and 1.4 with an x-z product: a physically valid anisotropic inertia.
_ANISOTROPIC = np.array([[1.0, 0.0, 0.4], [0.0, 1.0, 0.0], [0.4, 0.0, 1.0]])
_SLIDING = newton.ShapeFrictionMode.SLIDING
_TORSIONAL = newton.ShapeFrictionMode.SLIDING_TORSIONAL
_ROLLING_ONLY = newton.ShapeFrictionMode.SLIDING_ROLLING
_ROLLING_MODE = newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING


def _rows(rolling: float = 0.0, torsional: float = 0.0) -> dict:
    """Return ``_simulate`` options that give every shape the rolling mode with these coefficients [m]."""
    return {"friction_mode": _ROLLING_MODE, "rolling_material": rolling, "torsional_material": torsional}


def _coulomb_stopping_distance(speed: float, rolling: float) -> float:
    """Return a solid sphere's rolling distance [m]: v^2 (1 + I / (m r^2)) = 2 d rolling g / r."""
    return speed**2 * 1.4 / (2.0 * rolling * _GRAVITY / _RADIUS)


def _scene(body: str, tilt_deg: float = 0.0, inertia=None, count: int = 1, anchor_deg=None):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(table, hx=2.0, hy=2.0, hz=0.05)
    rotation = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), math.radians(tilt_deg))
    bodies = []
    massless = newton.ModelBuilder.ShapeConfig(density=0.0)
    for index in range(count):
        x = 0.2 * index
        if body == "sphere":
            moments = np.eye(3) * 0.4 * _MASS * _RADIUS**2 if inertia is None else np.asarray(inertia)
            z = _RADIUS
        else:
            moments = np.eye(3) * _MASS * (2.0 * _RADIUS) ** 2 / 6.0
            tilt = math.radians(tilt_deg)
            z = _RADIUS * (math.cos(tilt) + math.sin(tilt)) + 1.0e-4
        inertia_matrix = wp.mat33(*np.asarray(moments, dtype=np.float32).ravel())
        pose = wp.transform((x, 0.0, z), rotation)
        if anchor_deg is None:
            obj = builder.add_body(xform=pose, mass=_MASS, inertia=inertia_matrix, lock_inertia=True)
        else:
            # A FREE root whose parent anchor is rotated: joint_qd is expressed in that rotated frame.
            obj = builder.add_link(xform=pose, mass=_MASS, inertia=inertia_matrix, lock_inertia=True)
            anchor = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), math.radians(anchor_deg))
            joint = builder.add_joint_free(obj, parent_xform=wp.transform((0.0, 0.0, 0.0), anchor))
            builder.add_articulation([joint])
        if body == "sphere":
            builder.add_shape_sphere(obj, radius=_RADIUS, cfg=massless)
        else:
            builder.add_shape_box(obj, hx=_RADIUS, hy=_RADIUS, hz=_RADIUS, cfg=massless)
        bodies.append(obj)
    return builder.finalize(), bodies


def _simulate(
    body,
    seconds,
    *,
    tilt_deg=0.0,
    linear=(0.0, 0.0, 0.0),
    angular=(0.0, 0.0, 0.0),
    graph=False,
    torsion_radius=0.0,
    contact_matching="disabled",
    inertia=None,
    steps=None,
    rolling_material=None,
    torsional_material=None,
    sliding_material=None,
    friction_mode=None,
    count=1,
    support_angular=None,
    observe=None,
    contact_f=False,
    parent_f=False,
    anchor_deg=None,
    on_solver=None,
    on_step=None,
    **solver_kwargs,
):
    model, bodies = _scene(body, tilt_deg, inertia, count, anchor_deg)
    if torsion_radius:
        set_torsion_radius(model, torsion_radius)
    if rolling_material is not None:
        model.shape_material_mu_rolling.fill_(rolling_material)
    if torsional_material is not None:
        model.shape_material_mu_torsional.fill_(torsional_material)
    if sliding_material is not None:
        model.shape_material_mu.fill_(sliding_material)
    if friction_mode is not None:
        # One mode for every shape, or one per shape (table first).
        modes = np.broadcast_to(np.asarray(friction_mode, dtype=np.int32), (model.shape_count,))
        model.shape_material_friction_mode.assign(np.ascontiguousarray(modes))
    options = {"iterations": 32, "deterministic": _RUN_TO_RUN, **solver_kwargs}
    solver = SolverSteel(model, **options)
    if on_solver is not None:
        on_solver(solver)
    pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN, contact_matching=contact_matching)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    qd = state_0.joint_qd.numpy()
    for obj in bodies:
        joint = int(np.flatnonzero(model.joint_child.numpy() == obj)[0])
        dof = int(model.joint_qd_start.numpy()[joint])
        qd[dof : dof + 3] = linear
        qd[dof + 3 : dof + 6] = angular
    if support_angular is not None:
        joint = int(np.flatnonzero(model.joint_child.numpy() == 0)[0])
        dof = int(model.joint_qd_start.numpy()[joint])
        qd[dof + 3 : dof + 6] = support_angular
    state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    if anchor_deg is not None:
        # Initial velocities are world-frame twists; recover the joint coordinates of the rotated anchor.
        body_qd = state_0.body_qd.numpy()
        for obj in bodies:
            body_qd[obj] = (*linear, *angular)
        state_0.body_qd.assign(body_qd)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    obj = bodies[0]
    start = state_0.body_q.numpy()[obj][:3].copy()

    kinds = {SolverBase.ObservableKind.CONTACT_F} if contact_f else set()
    if parent_f:
        kinds.add(SolverBase.ObservableKind.BODY_PARENT_F)
    observables = solver.observables(kinds, contacts=contacts) if kinds else None

    def step(state_in, state_out):
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, _DT, observables=observables)

    if steps is not None:
        for _ in range(steps):
            step(state_0, state_1)
            state_0, state_1 = state_1, state_0
            if on_step is not None:
                on_step(state_0.body_q.numpy()[obj], state_0.body_qd.numpy()[obj])
    elif graph:
        with wp.ScopedCapture(device=model.device) as capture:
            step(state_0, state_1)
            step(state_1, state_0)
        for _ in range(int(seconds / _DT) // 2):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(int(seconds / _DT) // 2):
            step(state_0, state_1)
            step(state_1, state_0)
    if observe is not None:
        observe(solver, contacts, observables)
    pose, twist = state_0.body_q.numpy()[obj], state_0.body_qd.numpy()[obj]
    return pose, twist, float(np.linalg.norm(pose[:2] - start[:2]))


def _sphere_on_plane(hinged: bool, friction_modes):
    """A sphere on a static plane, free or on a world hinge, and a free sliding sphere that collides with the plane only.

    ``friction_modes`` are (plane, sphere); the free sphere lets the plane's modes turn the free-body angular rows on.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(collision_group=-1))
    inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
    pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
    if hinged:
        sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
    else:
        sphere = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
    builder.add_shape_sphere(sphere, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    other = builder.add_body(
        xform=wp.transform((0.5, 0.0, _RADIUS), wp.quat_identity()), mass=_MASS, inertia=inertia, lock_inertia=True
    )
    builder.add_shape_sphere(other, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, collision_group=2))
    model = builder.finalize()
    model.shape_material_mu_rolling.fill_(0.004)
    sliding = int(newton.ShapeFrictionMode.SLIDING)
    model.shape_material_friction_mode.assign(np.array([*(int(m) for m in friction_modes), sliding], dtype=np.int32))
    return model


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFriction(unittest.TestCase):
    def test_rolling_sphere_stops_at_the_coulomb_distance(self):
        """Stop a rolling sphere within 5% of the analytic Coulomb distance; keep it rolling with sliding friction."""
        _, twist_free, travel_free = _simulate("sphere", 0.5, rolling_material=0.004, **_ROLLING)
        self.assertGreater(np.linalg.norm(twist_free[3:6]), 9.0)
        self.assertGreater(travel_free, 0.12)
        for rolling in (0.002, 0.004):
            with self.subTest(rolling=rolling):
                _, twist, travel = _simulate("sphere", 0.8, **_rows(rolling=rolling), **_ROLLING)
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                expected = _coulomb_stopping_distance(0.3, rolling)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_friction_mode_selects_the_rows(self):
        """Add a spin row for torsional friction and a rolling pair for rolling friction, from the default coefficients."""
        for mode, expected in ((_SLIDING, 3), (_TORSIONAL, 4), (_ROLLING_ONLY, 5), (_ROLLING_MODE, 6)):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])

            with self.subTest(mode=mode.name):
                _simulate("sphere", 0.0, steps=1, friction_mode=mode, observe=observe)
                self.assertEqual(seen["slots"], expected)

    def test_rows_exchange_equal_and_opposite_angular_impulse_between_free_bodies(self):
        """Share a spinning and rolling sphere's angular momentum with a free sphere pressed against it.

        Without gravity, sliding friction or angular damping only the angular rows couple the two equal spheres, so
        their summed angular velocity is conserved and each ends at half the initial one.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, 0.0))
        SolverSteel.register_custom_attributes(builder)
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu=0.0, mu_torsional=5.0e-4, mu_rolling=1.0e-3, friction_mode=_ROLLING_MODE
        )
        for x in (-_RADIUS, _RADIUS):
            body = builder.add_body(
                xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()), mass=_MASS, inertia=inertia, lock_inertia=True
            )
            builder.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
        model = builder.finalize()
        model.steel.rigid_body_angular_damping.fill_(0.0)
        solver = SolverSteel(model, iterations=32, deterministic=_RUN_TO_RUN)
        pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
        contacts = pipeline.contacts()
        state_0, state_1, control = model.state(), model.state(), model.control()
        omega = np.array([6.0, 4.0, 0.0], dtype=np.float32)
        body_qd = np.zeros((2, 6), dtype=np.float32)
        body_qd[0, 3:] = omega
        state_0.body_qd.assign(body_qd)
        newton.eval_ik(model, state_0, state_0.joint_q, state_0.joint_qd)
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        push = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        for _ in range(144):
            state_0.clear_forces()
            state_0.body_f.assign(push)
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, _DT)
            state_0, state_1 = state_1, state_0
        angular = state_0.body_qd.numpy()[:, 3:]
        np.testing.assert_allclose(angular.sum(axis=0), omega, atol=1.0e-3)
        np.testing.assert_allclose(angular, [0.5 * omega, 0.5 * omega], atol=0.05)

    def test_spin_row_stops_a_spinning_sphere_at_the_coulomb_rate(self):
        """Decelerate a sphere spinning on its contact point at mu_s m g / I, and stop it."""
        torsional = 5.0e-4
        _, free, _ = _simulate("sphere", 0.2, angular=(0.0, 0.0, 6.0))
        self.assertGreater(free[5], 5.9)
        rate = torsional * _MASS * _GRAVITY / (0.4 * _MASS * _RADIUS**2)
        for mode in (_TORSIONAL, _ROLLING_MODE):
            with self.subTest(mode=mode.name):
                options = {"friction_mode": mode, "torsional_material": torsional, "rolling_material": 0.0}
                _, twist, _ = _simulate("sphere", 0.2, angular=(0.0, 0.0, 6.0), **options)
                self.assertAlmostEqual(twist[5], 6.0 - rate * 0.2, delta=0.1)
                _, twist, _ = _simulate("sphere", 0.6, angular=(0.0, 0.0, 6.0), **options)
                self.assertLess(abs(twist[5]), 1.0e-3)

    def test_rolling_only_sphere_on_a_default_table_keeps_its_spin(self):
        """Give a rolling-only sphere on a default table the rolling pair and no spin row, so it keeps spinning.

        The table stays SLIDING with the builder's default mu_torsional; with torsional friction on the sphere too,
        the same spin stops.
        """
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
            seen["types"] = solver._mf_row_type.numpy()[0][slot + 3 : slot + seen["slots"]].tolist()

        spin = (0.0, 0.0, 6.0)
        _, twist, _ = _simulate("sphere", 0.3, angular=spin, friction_mode=(_SLIDING, _ROLLING_ONLY), observe=observe)
        self.assertEqual(seen["slots"], 5)
        self.assertEqual(seen["types"], [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * 2)
        self.assertGreater(twist[5], 5.8)
        _, twist, _ = _simulate("sphere", 0.3, angular=spin, friction_mode=(_SLIDING, _ROLLING_MODE))
        self.assertLess(abs(twist[5]), 1.0e-3)

    def test_patch_spin_row_takes_the_pooled_load(self):
        """Decelerate a spinning cube at mu_s m g / I with one patch spin row, as with a spin row per contact.

        Sliding friction is off so that only the spin rows resist the spin.
        """
        torsional = 5.0e-4
        rate = torsional * _MASS * _GRAVITY / (_MASS * (2.0 * _RADIUS) ** 2 / 6.0)
        options = {
            "angular": (0.0, 0.0, 6.0),
            "friction_mode": _TORSIONAL,
            "torsional_material": torsional,
            "sliding_material": 0.0,
        }
        for beta in (0.0, 0.2):
            with self.subTest(friction_anchor_beta=beta):
                _, twist, _ = _simulate("box", 0.2, friction_anchor_beta=beta, **options)
                self.assertAlmostEqual(twist[5], 6.0 - rate * 0.2, delta=0.1 * rate * 0.2)

    def test_rows_never_add_energy(self):
        """End a contact step with no more kinetic energy than it started with, for anisotropic inertias.

        The angular rows carry an impulse and leave less energy than sliding friction alone.
        """
        rng = np.random.default_rng(3)
        cases = [(_ANISOTROPIC * 4.0e-5, (1.0, 0.0, -3.0), rolling) for rolling in (1.0, 1.0e-3, 1.0e-4)]
        for _ in range(6):
            axes, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            moments = np.sort(rng.uniform(0.2, 1.0, 3))
            moments[2] = min(moments[2], moments[0] + moments[1] - 1.0e-3)
            cases.append((axes @ np.diag(moments) @ axes.T * 4.0e-5, tuple(rng.normal(size=3) * 3.0), 1.0e-3))

        for index, (inertia, omega, rolling) in enumerate(cases):

            def energy(twist, inertia=inertia):
                return 0.5 * _MASS * float(twist[:3] @ twist[:3]) + 0.5 * float(twist[3:6] @ inertia @ twist[3:6])

            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                count = int(solver._mf_constraint_count.numpy()[0])
                row_type = solver._mf_row_type.numpy()[0, :count]
                angular = (row_type == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING) | (
                    row_type == PGS_CONSTRAINT_TYPE_CONTACT_SPIN
                )
                seen["angular"] = solver._mf_impulses.numpy()[0, :count][angular]

            with self.subTest(case=index, rolling=rolling):
                kwargs = {"angular": omega, "inertia": inertia, "steps": 1}
                _, twist_free, _ = _simulate("sphere", 0.0, **kwargs)
                _, twist, _ = _simulate(
                    "sphere", 0.0, observe=observe, **_rows(rolling=rolling, torsional=rolling), **kwargs
                )
                self.assertEqual(seen["angular"].size, 3)
                self.assertTrue(np.any(seen["angular"] != 0.0))
                self.assertLess(energy(twist), energy(twist_free))
                start = 0.5 * float(np.asarray(omega) @ inertia @ np.asarray(omega))
                # Gravity does at most m g |v_z| dt of work in one step.
                self.assertLessEqual(energy(twist), start + _MASS * _GRAVITY * 1.0e-3 * _DT)
                self.assertLessEqual(energy(twist), energy(twist_free) * (1.0 + 1.0e-4))

    def test_spin_is_relative_to_a_turning_support(self):
        """Spin a resting sphere up to a kinematic turntable's rate at mu_s m g / I; leave it still when sliding."""
        torsional = 5.0e-4
        table = (0.0, 0.0, 2.0)
        _, free, _ = _simulate("sphere", 0.5, support_angular=table, torsional_material=torsional)
        self.assertLess(abs(free[5]), 1.0e-3)
        rate = torsional * _GRAVITY / (0.4 * _RADIUS**2)
        _, twist, _ = _simulate("sphere", 0.1, support_angular=table, **_rows(torsional=torsional))
        self.assertAlmostEqual(twist[5], rate * 0.1, delta=0.05)
        _, twist, _ = _simulate("sphere", 0.5, support_angular=table, **_rows(torsional=torsional))
        self.assertAlmostEqual(twist[5], 2.0, delta=1.0e-3)

    def test_rows_act_in_world_frame_under_a_rotated_free_root_anchor(self):
        """Match the identity-anchor result with a FREE root parent anchor rotated by 45 degrees about y.

        Under rolling rows a rolling sphere that also spins about the contact normal stops rolling and keeps its spin,
        a rolling sphere stops at the Coulomb distance, and the spin row slows a spin at the Coulomb rate; the spin row
        also in a captured graph.
        """
        rate = 5.0e-4 * _GRAVITY / (0.4 * _RADIUS**2)
        cases = {
            "normal spin, rolling rows": {
                "seconds": 0.25,
                "linear": (0.0, -0.3, 0.0),
                "angular": (10.0, 0.0, 6.0),
                **_rows(rolling=0.01),
            },
            "rolling stop": {"seconds": 0.8, **_rows(rolling=0.004), **_ROLLING},
            "spin row": {"seconds": 0.2, "angular": (0.0, 0.0, 6.0), **_rows(torsional=5.0e-4)},
        }
        for name, kwargs in cases.items():
            _, reference, travel = _simulate("sphere", anchor_deg=0.0, **kwargs)
            # The rows act on the identity-anchor reference before the rotated runs are compared with it.
            with self.subTest(case=name, anchor_deg=0.0):
                if name == "normal spin, rolling rows":
                    expected_spin = 6.0 * (1.0 - 0.05 * _DT) ** 120
                    np.testing.assert_allclose(reference[3:6], (0.0, 0.0, expected_spin), atol=1.0e-3)
                elif name == "rolling stop":
                    self.assertLess(np.linalg.norm(reference[3:6]), 1.0e-3)
                    expected = _coulomb_stopping_distance(0.3, 0.004)
                    self.assertAlmostEqual(travel, expected, delta=0.05 * expected)
                else:
                    self.assertAlmostEqual(reference[5], 6.0 - rate * 0.2, delta=0.1)
            for graph in (False, True) if name == "spin row" else (False,):
                with self.subTest(case=name, graph=graph):
                    _, twist, rotated_travel = _simulate("sphere", anchor_deg=45.0, graph=graph, **kwargs)
                    np.testing.assert_allclose(twist, reference, atol=2.0e-4)
                    self.assertAlmostEqual(rotated_travel, travel, delta=1.0e-4)

    def test_patch_angular_rows_do_not_depend_on_contact_order(self):
        """Keep each material's angular rows when two shapes of one body with different modes rest side by side,
        whichever shape's contacts come first."""
        results = []
        for order in ((_SLIDING, _ROLLING_MODE), (_ROLLING_MODE, _SLIDING)):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
            builder.add_shape_box(table, hx=1.0, hy=1.0, hz=0.05)
            inertia = wp.mat33(*(np.eye(3) * 1.0e-4).astype(np.float32).ravel())
            body = builder.add_body(
                xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            shapes = {}
            for mode in order:
                x = -0.02 if mode == _SLIDING else 0.02
                shapes[mode] = builder.add_shape_box(
                    body,
                    xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                    hx=0.02,
                    hy=0.02,
                    hz=0.02,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0, mu_torsional=0.01, mu_rolling=0.002, friction_mode=mode
                    ),
                )
            model = builder.finalize()
            solver = SolverSteel(model, iterations=32, friction_anchor_beta=0.2)
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            state_0, state_1, control = model.state(), model.state(), model.control()
            for _ in range(3):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, _DT)
                state_0, state_1 = state_1, state_0
            count = int(contacts.rigid_contact_count.numpy()[0])
            shape0 = contacts.rigid_contact_shape0.numpy()[:count]
            shape1 = contacts.rigid_contact_shape1.numpy()[:count]
            slots = solver._contact_slots_needed.numpy()[:count]
            angular = {}
            for mode, shape in shapes.items():
                mask = (shape0 == shape) | (shape1 == shape)
                angular[mode] = int(np.count_nonzero(slots[mask] == 6))
            results.append(angular)
        for angular in results:
            self.assertEqual(angular[_SLIDING], 0)
            self.assertEqual(angular[_ROLLING_MODE], 1)

    def test_articulated_contacts_group_patches_regardless_of_friction_mode(self):
        """Group an articulated body's patches as without angular rows: mixed modes match the sliding control."""
        seen = {}
        for mixed in (False, True):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
            builder.add_shape_box(table, hx=1.0, hy=1.0, hz=0.05)
            # A free sphere elsewhere keeps the free-body route, and with it the angular rows, in use.
            sphere_inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
            free = builder.add_body(
                xform=wp.transform((0.5, 0.5, _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=sphere_inertia,
                lock_inertia=True,
            )
            builder.add_shape_sphere(
                free,
                radius=_RADIUS,
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=_ROLLING_MODE if mixed else _SLIDING),
            )
            inertia = wp.mat33(*(np.eye(3) * 1.0e-4).astype(np.float32).ravel())
            link = builder.add_link(mass=_MASS, inertia=inertia, lock_inertia=True)
            joint = builder.add_joint_prismatic(
                -1, link, parent_xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()), axis=newton.Axis.X
            )
            builder.add_articulation([joint])
            for x, mode in ((-0.02, _SLIDING), (0.02, _ROLLING_MODE if mixed else _SLIDING)):
                builder.add_shape_box(
                    link,
                    xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()),
                    hx=0.02,
                    hy=0.02,
                    hz=0.02,
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0, mu_torsional=0.01, mu_rolling=0.002, friction_mode=mode
                    ),
                )
            model = builder.finalize()
            options = {"iterations": 32, "friction_anchor_beta": 0.2}
            if mixed:
                # The link's rolling shape has no torsion radius, which leaves its contacts with sliding friction.
                with self.assertWarnsRegex(NewtonWarning, "articulated contacts"):
                    solver = SolverSteel(model, **options)
            else:
                solver = SolverSteel(model, **options)
            self.assertEqual(solver._free_rigid_angular_rows, mixed)
            pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
            contacts = pipeline.contacts()
            state_0, state_1, control = model.state(), model.state(), model.control()
            for _ in range(3):
                state_0.clear_forces()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, control, contacts, _DT)
                state_0, state_1 = state_1, state_0
            count = int(contacts.rigid_contact_count.numpy()[0])
            dense = solver._contact_path.numpy()[:count] == 0
            seen[mixed] = (
                solver._contact_slots_needed.numpy()[:count][dense].tolist(),
                solver._friction_patches.view.weight.numpy()[:count][dense].tolist(),
                solver._constraint_count.numpy().tolist(),
            )
        self.assertTrue(len(seen[False][0]) > 0)
        self.assertEqual(seen[True], seen[False])

    def test_toppling_and_sliding_cube_are_unchanged(self):
        """Leave a toppling or sliding cube within 2 mm of the sliding-mode pose; the spinning cube slows at most.

        The cube's contacts carry the rolling pair throughout.
        """
        for kwargs in ({"tilt_deg": 40.0}, {"linear": (0.5, 0.0, 0.0)}, {"angular": (0.0, 0.0, 6.0)}):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                count = int(solver._mf_constraint_count.numpy()[0])
                seen["rolling"] = int(
                    np.count_nonzero(solver._mf_row_type.numpy()[0, :count] == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                )

            with self.subTest(**kwargs):
                pose_free, twist_free, _ = _simulate("box", 0.5, **kwargs)
                pose, twist, _ = _simulate("box", 0.5, observe=observe, **_rows(rolling=0.002), **kwargs)
                self.assertGreater(seen["rolling"], 0)
                np.testing.assert_allclose(pose[:3], pose_free[:3], atol=2.0e-3)
                self.assertGreater(abs(float(np.dot(pose[3:7], pose_free[3:7]))), 0.999)
                self.assertLessEqual(abs(twist[5]), abs(twist_free[5]) + 1.0e-4)

    def test_composes_with_sleeping_anchors_torsion_warm_start_and_velocity_iterations(self):
        """Keep the Coulomb stopping distance with each option that touches contact rows."""
        expected = _coulomb_stopping_distance(0.3, 0.004)
        for options in (
            {"enable_sleeping": True, "friction_anchor_beta": 0.2, "torsion_radius": 0.01},
            {"contact_warmstart": True, "contact_matching": "sticky"},
            {"velocity_iterations": 1},
        ):
            with self.subTest(**options):
                _, twist, travel = _simulate("sphere", 0.8, **_rows(rolling=0.004), **_ROLLING, **options)
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_patch_carries_one_set_of_angular_rows(self):
        """Give a friction patch's first anchor the angular rows with the whole coefficient; the other keeps sliding only."""
        seen = {}

        def observe(solver, contacts, observables):
            count = int(contacts.rigid_contact_count.numpy()[0])
            slots = solver._contact_slots_needed.numpy()[:count]
            slot = solver._contact_slot.numpy()[:count]
            types = solver._mf_row_type.numpy()[0]
            mu = solver._mf_row_mu.numpy()[0]
            anchors = [int(s) for s, n in zip(slot, slots, strict=True) if n >= 3]
            angular = [int(s) for s, n in zip(slot, slots, strict=True) if n == 6]
            seen["anchors"], seen["angular"] = len(anchors), len(angular)
            for s in angular:
                self.assertEqual(types[s], PGS_CONSTRAINT_TYPE_CONTACT)
                self.assertEqual(types[s + 1], PGS_CONSTRAINT_TYPE_FRICTION)
                self.assertEqual(types[s + 3], PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                self.assertEqual(types[s + 4], PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
                self.assertEqual(types[s + 5], PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
                self.assertAlmostEqual(mu[s + 3], 0.002, places=7)
                self.assertAlmostEqual(mu[s + 5], 0.001, places=7)
            # The anchors share the sliding coefficient exactly once (by the lever rule at the center of pressure).
            if anchors:
                self.assertAlmostEqual(sum(float(mu[s + 1]) for s in anchors), 1.0, places=6)

        _simulate(
            "box", 0.0, steps=3, friction_anchor_beta=0.2, **_rows(rolling=0.002, torsional=0.001), observe=observe
        )
        self.assertEqual((seen["anchors"], seen["angular"]), (2, 1))

    def test_repeated_and_captured_runs_are_bitwise_identical(self):
        """Match two eager runs and a CUDA-graph replay bit for bit, with several bodies."""
        kwargs = {
            "friction_anchor_beta": 0.2,
            "enable_sleeping": True,
            "count": 3,
            **_rows(rolling=0.001, torsional=0.001),
            **_ROLLING,
        }
        first, first_twist, _ = _simulate("sphere", 0.3, **kwargs)
        # The rolling pair slows the roll from 10 to about 7.7 rad/s in 0.3 s.
        deceleration = 0.3**2 / (2.0 * _coulomb_stopping_distance(0.3, 0.001))
        self.assertAlmostEqual(first_twist[3], (0.3 - deceleration * 0.3) / _RADIUS, delta=0.3)
        second, second_twist, _ = _simulate("sphere", 0.3, **kwargs)
        captured, captured_twist, _ = _simulate("sphere", 0.3, graph=True, **kwargs)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first_twist, second_twist)
        np.testing.assert_array_equal(first, captured)
        np.testing.assert_array_equal(first_twist, captured_twist)

    def test_rows_take_the_larger_coefficient_of_the_pair(self):
        """Average sliding friction as before while the angular rows take the larger coefficient of the two shapes."""
        mu = np.array([0.5, 0.8], dtype=np.float32)
        torsional = np.array([0.002, 0.004], dtype=np.float32)
        rolling = np.array([0.003, 0.001], dtype=np.float32)
        seen = {}

        def on_solver(solver):
            solver.model.shape_material_mu.assign(mu)
            solver.model.shape_material_mu_torsional.assign(torsional)
            solver.model.shape_material_mu_rolling.assign(rolling)
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

        def observe(solver, contacts, observables):
            count = int(contacts.rigid_contact_count.numpy()[0])
            needed = solver._contact_slots_needed.numpy()[:count]
            slots = solver._contact_slot.numpy()[:count]
            row = int(slots[int(np.flatnonzero(needed == 6)[0])])
            seen["mu"] = solver._mf_row_mu.numpy()[0][[row + 1, row + 3, row + 5]]

        _simulate("sphere", 0.0, steps=1, friction_mode=_ROLLING_MODE, on_solver=on_solver, observe=observe)
        np.testing.assert_array_equal(seen["mu"], [(mu[0] + mu[1]) / np.float32(2.0), rolling.max(), torsional.max()])

    def test_shape_notify_inside_graph_capture_refreshes_coefficients(self):
        """Capture a shape-property notify that changes mu_rolling, and replay it into the rows' bound."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        model.shape_material_mu_rolling.fill_(0.001)
        solver = SolverSteel(model)
        with wp.ScopedCapture(device=model.device) as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.fill_(0.003)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(solver._free_rigid_mu_rolling.numpy()[: model.shape_count], 0.003)

    def test_sliding_mode_and_zero_coefficients_match_the_base(self):
        """Match the default bit for bit with sliding friction, and add no rows for zero rolling-mode coefficients."""
        default, _, _ = _simulate("sphere", 0.3, **_ROLLING)
        sliding, _, _ = _simulate("sphere", 0.3, friction_mode=_SLIDING, **_ROLLING)
        zero, _, _ = _simulate("sphere", 0.3, **_rows(), **_ROLLING)
        np.testing.assert_array_equal(default, sliding)
        np.testing.assert_array_equal(default, zero)

    def test_frictionless_shapes_get_no_angular_rows(self):
        """Keep a contact of two NONE shapes frictionless under both overrides.

        A contact takes the union of its shapes' modes, so a NONE shape beside a rolling one still gets the rows.
        """
        none, mode = newton.ShapeFrictionMode.NONE, _ROLLING_MODE
        overrides = {"free_rigid_rolling_friction": 0.004, "free_rigid_torsional_friction": 0.002}
        spin = {"angular": (0.0, 0.0, 6.0), "steps": 60}
        for label, probe in (("spin", spin), ("rolling", {**_ROLLING, "steps": 80})):
            reference = _trajectory("sphere", 0.0, friction_mode=(none, none), **probe)
            with self.subTest(probe=label):
                trajectory = _trajectory("sphere", 0.0, friction_mode=(none, none), **probe, **overrides)
                np.testing.assert_array_equal(trajectory[0], reference[0])
                np.testing.assert_array_equal(trajectory[1], reference[1])
        _, twist, _ = _simulate("sphere", 0.0, friction_mode=(none, none), **spin, **overrides)
        self.assertGreater(twist[5], 5.9)
        _, twist, _ = _simulate("sphere", 0.0, friction_mode=(none, _TORSIONAL), torsional_material=0.002, **spin)
        self.assertLess(abs(twist[5]), 1.0e-3)
        for modes, options, expected in (
            ((none, none), overrides, (1, 3)),
            ((none, mode), {"rolling_material": 0.004, "torsional_material": 0.002}, (6,)),
            ((mode, none), {"rolling_material": 0.004, "torsional_material": 0.002}, (6,)),
            ((none, _SLIDING), overrides, (6,)),
        ):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])

            with self.subTest(modes=modes, options=options):
                _simulate("sphere", 0.0, steps=1, friction_mode=modes, observe=observe, **options)
                self.assertIn(seen["slots"], expected)

    def test_notified_friction_mode_edit_matches_a_fresh_solver(self):
        """Under the overrides, gain the rows when NONE shapes turn SLIDING_ROLLING and lose them on the reverse edit.

        Without an override the friction modes decide at construction whether the solver builds the rows.
        """
        none, rolling = newton.ShapeFrictionMode.NONE, newton.ShapeFrictionMode.SLIDING_ROLLING
        overrides = {"free_rigid_rolling_friction": 0.004, "free_rigid_torsional_friction": 0.002}
        for start, end in ((none, rolling), (rolling, none)):

            def edit(solver, end=end):
                modes = np.full(solver.model.shape_count, int(end), dtype=np.int32)
                solver.model.shape_material_friction_mode.assign(modes)
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

            options = {"steps": 80, **_ROLLING, **overrides}
            with self.subTest(start=start, end=end):
                edited = _trajectory("sphere", 0.0, friction_mode=start, on_solver=edit, **options)
                fresh = _trajectory("sphere", 0.0, friction_mode=end, **options)
                np.testing.assert_array_equal(edited[0], fresh[0])
                np.testing.assert_array_equal(edited[1], fresh[1])
        # A solver built without the rows keeps sliding friction after the same edit, and warns about it.
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(none))
        solver = SolverSteel(model)
        model.shape_material_friction_mode.fill_(int(rolling))
        with self.assertWarnsRegex(NewtonWarning, "construct a new solver for the edited modes"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        self.assertFalse(solver._free_rigid_angular_rows)

    def test_friction_mode_warning_counts_the_angular_rows(self):
        """Construct without a NewtonWarning when the rows supply the modes' rolling and torsional friction."""
        mode = newton.ShapeFrictionMode
        for friction_mode, options in (
            (mode.SLIDING_ROLLING, {}),
            (mode.SLIDING_TORSIONAL, {}),
            (mode.SLIDING_TORSIONAL_ROLLING, {}),
            (mode.SLIDING_ROLLING, {"free_rigid_rolling_friction": 0.004}),
            (mode.SLIDING_TORSIONAL, {"free_rigid_rolling_friction": 0.004}),
            (mode.SLIDING_ROLLING, {"articulated_contact_response": "propagation"}),
            (mode.SLIDING_ROLLING, {"solve_mode": "colored", "articulated_contact_response": "propagation"}),
        ):
            with self.subTest(friction_mode=friction_mode, options=options), warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                _, twist, _ = _simulate(
                    "sphere",
                    0.0,
                    steps=80,
                    friction_mode=friction_mode,
                    rolling_material=0.004,
                    torsional_material=0.0,
                    **_ROLLING,
                    **options,
                )
                if (friction_mode & mode.SLIDING_ROLLING) == mode.SLIDING_ROLLING:
                    self.assertLess(np.linalg.norm(twist[3:6]), 6.0)
        for friction_mode, message in (
            (mode.SLIDING_ROLLING, "does not support rolling friction"),
            (mode.SLIDING_TORSIONAL, "applies torsional friction"),
        ):
            model, _ = _scene("sphere")
            model.shape_material_friction_mode.fill_(int(friction_mode))
            # Point friction: bisection with persistent patches would warn about the patches as well.
            with self.subTest(friction_mode=friction_mode, unsupported=True):
                with self.assertWarnsRegex(newton.NewtonWarning, message):
                    SolverSteel(model, friction_mode="bisection", friction_anchor_beta=0.0)

    def test_friction_mode_warning_follows_each_contact_pair(self):
        """Construct without a warning, and with the same rows, when either shape of the pair enables rolling."""
        rolling, sliding = newton.ShapeFrictionMode.SLIDING_ROLLING, newton.ShapeFrictionMode.SLIDING
        twists = {}
        for modes in ((rolling, rolling), (sliding, rolling), (rolling, sliding)):
            with self.subTest(modes=modes), warnings.catch_warnings():
                warnings.simplefilter("error", newton.NewtonWarning)
                _, twists[modes], _ = _simulate(
                    "sphere",
                    0.0,
                    steps=80,
                    friction_mode=modes,
                    rolling_material=0.004,
                    torsional_material=0.0,
                    **_ROLLING,
                )
        reference = twists[rolling, rolling]
        self.assertLess(np.linalg.norm(reference[3:6]), 6.0)
        for modes, twist in twists.items():
            with self.subTest(modes=modes):
                np.testing.assert_array_equal(twist, reference)

    def test_friction_mode_warning_counts_articulated_contacts(self):
        """Warn for rolling on a hinged sphere's contact, which the free-body rows skip, whichever shape requests it."""
        rolling, sliding = newton.ShapeFrictionMode.SLIDING_ROLLING, newton.ShapeFrictionMode.SLIDING
        for hinged in (True, False):
            for modes in ((rolling, sliding), (sliding, rolling), (rolling, rolling)):
                model = _sphere_on_plane(hinged, modes)
                with (
                    self.subTest(hinged=hinged, modes=modes),
                    warnings.catch_warnings(record=True) as seen,
                ):
                    warnings.simplefilter("always", newton.NewtonWarning)
                    solver = SolverSteel(model, iterations=8)
                    messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
                    self.assertEqual(any("does not support rolling friction" in m for m in messages), hinged)
                    # A rolling plane turns the rows on, so the pair check decides the warning.
                    self.assertEqual(solver._free_rigid_angular_rows, modes[0] == rolling or not hinged)

    def test_torsion_warning_takes_the_radius_of_either_shape_off_the_free_body_route(self):
        """A plane's torsion radius supplies a hinged sphere's contact; a free sphere's contact takes the spin row."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        for hinged in (True, False):
            for plane_radius in (0.01, 0.0):
                model = _sphere_on_plane(hinged, (torsional, torsional))
                model.steel.min_torsional_patch_radius.assign(np.array([plane_radius, 0.0, 0.0], dtype=np.float32))
                with (
                    self.subTest(hinged=hinged, plane_radius=plane_radius),
                    warnings.catch_warnings(record=True) as seen,
                ):
                    warnings.simplefilter("always", newton.NewtonWarning)
                    solver = SolverSteel(model, iterations=8, contact_warmstart=False)
                    messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
                    self.assertTrue(solver._free_rigid_angular_rows)
                    warned = any("applies torsional friction" in m for m in messages)
                    self.assertEqual(warned, hinged and plane_radius == 0.0)

    def test_torsion_warning_follows_each_pair_without_the_free_body_rows(self):
        """Without the free-body rows a plane's radius supplies a hinged sphere, and a free sphere gets no torsion."""
        torsional = int(newton.ShapeFrictionMode.SLIDING_TORSIONAL)
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        # A hinged sphere alone leaves no free body for the rows; contact compliance does not support them.
        for hinged, radii, options, expected in (
            (True, (0.01, 0.0), {}, False),
            (True, (0.0, 0.0), {}, True),
            (False, (0.01, 0.0), {"contact_compliance": True}, True),
            (False, (0.01, 0.01), {"contact_compliance": True}, True),
        ):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            builder.add_ground_plane()
            if hinged:
                sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
                builder.add_articulation([joint])
            else:
                sphere = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
            builder.add_shape_sphere(sphere, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
            model = builder.finalize()
            model.shape_material_friction_mode.fill_(torsional)
            model.steel.min_torsional_patch_radius.assign(np.array(radii, dtype=np.float32))
            with (
                self.subTest(hinged=hinged, radii=radii, options=options),
                warnings.catch_warnings(record=True) as seen,
            ):
                warnings.simplefilter("always", newton.NewtonWarning)
                solver = SolverSteel(model, iterations=8, contact_warmstart=False, **options)
                messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
                self.assertFalse(solver._free_rigid_angular_rows)
                self.assertEqual(any("applies torsional friction" in m for m in messages), expected)

    def test_torsion_warning_finds_a_partner_without_building_pairs(self):
        """A global plane's one partner among many unrelated shapes is found without building the candidate pairs."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(friction_mode=torsional))
        sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_sphere(
            sphere,
            radius=_RADIUS,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=torsional),
            custom_attributes={"steel:min_torsional_patch_radius": 0.01},
        )
        # Two compounds in another collision group: their cross pairs grow quadratically and do not involve the plane.
        other = newton.ModelBuilder.ShapeConfig(collision_group=2)
        for x in (2.0, 4.0):
            body = builder.add_body(xform=wp.transform((x, 0.0, 1.0), wp.quat_identity()))
            for k in range(300):
                builder.add_shape_sphere(
                    body, xform=wp.transform((0.0, 0.0, 0.01 * k), wp.quat_identity()), radius=0.05, cfg=other
                )
        model = builder.finalize()
        with (
            mock.patch.object(_ShapeContactPairs, "build_pairs", side_effect=AssertionError("built the pairs")),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", newton.NewtonWarning)
            SolverSteel(model, iterations=8, contact_warmstart=False)

    def test_torsion_warning_follows_an_eager_body_variant_selection(self):
        """Selecting a triangle-mesh variant of a hinged sphere on a plane with a radius warns, as a fresh solver does."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        variants = []
        for mesh in (False, True):
            variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(variant)
            body = variant.add_body()
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=torsional)
            if mesh:
                variant.add_shape_mesh(body, mesh=newton.Mesh.create_sphere(_RADIUS), cfg=cfg)
            else:
                variant.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
            variants.append(variant)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        plane = builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(friction_mode=torsional))
        sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_body_variants(sphere, variants, initial=0)
        model = builder.finalize()
        radii = np.zeros(model.shape_count, dtype=np.float32)
        radii[plane] = 0.01
        model.steel.min_torsional_patch_radius.assign(radii)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            solver = SolverSteel(model, iterations=8, contact_warmstart=False)
        flags = model.select_body_variants(wp.array([1], dtype=wp.int32, device=model.device))
        with self.assertWarnsRegex(newton.NewtonWarning, "applies torsional friction"):
            solver.notify_model_changed(flags)
        # Switching back to the primitive restores the torsion row and stays quiet.
        flags = model.select_body_variants(wp.array([0], dtype=wp.int32, device=model.device))
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            solver.notify_model_changed(flags)

    def test_torsion_warning_skips_an_empty_variant_row(self):
        """A sphere variant leaves the mesh row of a sphere-and-mesh variant empty, which then has no contact to warn."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        variants = []
        for mesh in (False, True):
            variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(variant)
            body = variant.add_body()
            cfg = newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=torsional)
            variant.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
            if mesh:
                variant.add_shape_mesh(body, mesh=newton.Mesh.create_sphere(_RADIUS), cfg=cfg)
            variants.append(variant)
        for options in ({}, {"free_rigid_rolling_friction": 0.004}):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            SolverSteel.register_custom_attributes(builder)
            plane = builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(friction_mode=torsional))
            sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
            joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
            builder.add_articulation([joint])
            builder.add_body_variants(sphere, variants, initial=0)
            model = builder.finalize()
            radii = np.zeros(model.shape_count, dtype=np.float32)
            radii[plane] = 0.01
            model.steel.min_torsional_patch_radius.assign(radii)
            with self.subTest(options=options):
                with warnings.catch_warnings():
                    warnings.simplefilter("error", newton.NewtonWarning)
                    solver = SolverSteel(model, iterations=8, contact_warmstart=False, **options)
                flags = model.select_body_variants(wp.array([1], dtype=wp.int32, device=model.device))
                with self.assertWarnsRegex(newton.NewtonWarning, "applies torsional friction"):
                    solver.notify_model_changed(flags)
                flags = model.select_body_variants(wp.array([0], dtype=wp.int32, device=model.device))
                with warnings.catch_warnings():
                    warnings.simplefilter("error", newton.NewtonWarning)
                    solver.notify_model_changed(flags)

    def test_torsion_warning_asks_for_a_new_solver_for_radii_set_after_construction(self):
        """Radii set after constructing without torsion supply nothing and warn to rebuild; set before, they supply."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane()
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_sphere(sphere, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        model = builder.finalize()
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            solver = SolverSteel(model, iterations=8, contact_warmstart=False)
        model.shape_material_friction_mode.fill_(int(torsional))
        model.steel.min_torsional_patch_radius.fill_(0.01)
        with self.assertWarnsRegex(newton.NewtonWarning, "construct a new solver to use the radii"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        with warnings.catch_warnings():
            warnings.simplefilter("error", newton.NewtonWarning)
            SolverSteel(model, iterations=8, contact_warmstart=False)

    def test_torsion_warning_needs_supported_geometry_on_both_shapes(self):
        """A hinged sphere's radius supplies its contact with a box floor but not with a triangle-mesh floor."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        for options in ({"free_rigid_rolling_friction": 0.004}, {}):
            for mesh in (False, True):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                SolverSteel.register_custom_attributes(builder)
                cfg = newton.ModelBuilder.ShapeConfig(friction_mode=torsional)
                floor = wp.transform((0.0, 0.0, -0.5), wp.quat_identity())
                if mesh:
                    builder.add_shape_mesh(-1, xform=floor, mesh=newton.Mesh.create_box(0.5), cfg=cfg)
                else:
                    builder.add_shape_box(-1, xform=floor, hx=0.5, hy=0.5, hz=0.5, cfg=cfg)
                sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(0.0, 0.0, 1.0), parent_xform=pose)
                builder.add_articulation([joint])
                builder.add_shape_sphere(
                    sphere,
                    radius=_RADIUS,
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=torsional),
                    custom_attributes={"steel:min_torsional_patch_radius": 0.01},
                )
                model = builder.finalize()
                with self.subTest(options=options, mesh=mesh), warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always", newton.NewtonWarning)
                    SolverSteel(model, iterations=8, contact_warmstart=False, **options)
                    messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
                    self.assertEqual(any("applies torsional friction" in m for m in messages), mesh)

    def test_torsion_warning_checks_each_free_body_pair_with_other_candidates(self):
        """Without the rows, a free sphere's pair with the plane warns even when both also pair with a hinged sphere."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane()
        free = builder.add_body(
            xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()), mass=_MASS, inertia=inertia
        )
        builder.add_shape_sphere(free, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        pose = wp.transform((1.0, 0.0, _RADIUS), wp.quat_identity())
        hinged = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, hinged, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_sphere(hinged, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        # Shapes: plane, free sphere, hinged sphere; authored pairs list them explicitly.
        for pairs, expected in ((None, True), ([(0, 1), (0, 2), (1, 2)], True), ([(0, 2), (1, 2)], False)):
            model = builder.finalize()
            model.shape_material_friction_mode.fill_(int(torsional))
            model.steel.min_torsional_patch_radius.fill_(0.01)
            if pairs is not None:
                model.shape_contact_pairs = wp.array(pairs, dtype=wp.vec2i, device=model.device)
            with self.subTest(pairs=pairs), warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always", newton.NewtonWarning)
                # Contact compliance leaves the free-body rows off.
                solver = SolverSteel(model, iterations=8, contact_warmstart=False, contact_compliance=True)
                messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
                self.assertFalse(solver._free_rigid_angular_rows)
                self.assertEqual(any("applies torsional friction" in m for m in messages), expected)

    def test_torsion_warning_takes_a_world_partner_of_a_global_plane(self):
        """A global plane without a radius is supplied by a hinged sphere's radius in world 0."""
        torsional = newton.ShapeFrictionMode.SLIDING_TORSIONAL
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(friction_mode=torsional))
        builder.begin_world()
        sphere = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, sphere, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_sphere(
            sphere,
            radius=_RADIUS,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=torsional),
            custom_attributes={"steel:min_torsional_patch_radius": 0.01},
        )
        builder.end_world()
        model = builder.finalize()
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", newton.NewtonWarning)
            SolverSteel(model, iterations=8, contact_warmstart=False)
            messages = [str(w.message) for w in seen if issubclass(w.category, newton.NewtonWarning)]
            self.assertFalse(any("applies torsional friction" in m for m in messages))

    def test_inactive_friction_zeroes_both_rows_of_each_pair(self):
        """Hold both rows of a sliding and a rolling pair at zero until friction activates, then solve both."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        model.shape_material_mu_rolling.fill_(0.002)
        model.shape_material_mu_torsional.fill_(0.0)
        solver = SolverSteel(model, iterations=32, deterministic=_RUN_TO_RUN, contact_warmstart=True)
        pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN, contact_matching="sticky")
        contacts = pipeline.contacts()
        states = [model.state(), model.state()]
        qd = states[0].joint_qd.numpy()
        qd[:3] = (0.4, 0.25, 0.0)
        states[0].joint_qd.assign(qd)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()

        def pair_impulses():
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, _DT)
            states.reverse()
            count = int(solver._mf_constraint_count.numpy()[0])
            row_type = solver._mf_row_type.numpy()[0, :count]
            impulses = solver._mf_impulses.numpy()[0, :count]
            return impulses[row_type == PGS_CONSTRAINT_TYPE_FRICTION], impulses[
                row_type == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
            ]

        for _ in range(4):
            sliding, rolling = pair_impulses()
        self.assertEqual((sliding.size, rolling.size), (2, 2))
        self.assertTrue(np.all(sliding != 0.0))
        # The constructor rejects delayed friction with warm starting; set it directly so the second tangent row
        # starts the solve with a carried impulse that only the zeroing of inactive pairs clears.
        solver._contact_friction_position_iterations = 0
        sliding, rolling = pair_impulses()
        np.testing.assert_array_equal(sliding, 0.0)
        np.testing.assert_array_equal(rolling, 0.0)
        solver._contact_friction_position_iterations = 8
        sliding, rolling = pair_impulses()
        self.assertTrue(np.all(sliding != 0.0))
        self.assertTrue(np.all(rolling != 0.0))

    def test_contact_force_keeps_the_sliding_friction_of_contacts_with_angular_rows(self):
        """Report the sliding friction of a contact whose sliding pair is followed by angular rows."""
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            self.assertEqual(int(solver._contact_slots_needed.numpy()[0]), 6)
            row_type = solver._mf_row_type.numpy()[0]
            self.assertEqual(row_type[slot + 1], PGS_CONSTRAINT_TYPE_FRICTION)
            impulses = solver._mf_impulses.numpy()[0, slot : slot + 3]
            seen["sliding"] = float(np.linalg.norm(impulses[1:3])) / _DT
            seen["reported"] = observables.contact_f.numpy()[0, :3]

        _simulate(
            "sphere",
            0.0,
            steps=3,
            linear=(0.5, 0.0, 0.0),
            contact_f=True,
            observe=observe,
            **_rows(rolling=0.002, torsional=0.001),
        )
        self.assertGreater(seen["sliding"], 0.1)
        reported_tangent = float(np.linalg.norm(seen["reported"][:2]))
        self.assertAlmostEqual(reported_tangent, seen["sliding"], delta=1.0e-4 + 1.0e-4 * seen["sliding"])

    def test_contact_force_reports_the_torque_of_the_angular_rows(self):
        """Report the spin and rolling torque of a contact in the torque part of its CONTACT_F row.

        The torque is the rows' solved impulses over the step, about the contact normal for the spin row and
        about the tangents for the rolling pair; without angular rows the torque part stays zero.
        """
        cases = (
            (_rows(torsional=0.001), {"angular": (0.0, 0.0, 60.0)}, 2),
            (_rows(rolling=0.002), {"linear": (0.5, 0.0, 0.0)}, 0),
        )
        for rows, motion, zero_axis in cases:
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                slot = int(solver._contact_slot.numpy()[0])
                needed = int(solver._contact_slots_needed.numpy()[0])
                seen["angular"] = solver._mf_impulses.numpy()[0, slot + 3 : slot + needed] / _DT
                seen["reported"] = observables.contact_f.numpy()[0, 3:].copy()

            with self.subTest(rows=rows):
                _simulate("sphere", 0.0, steps=3, contact_f=True, observe=observe, **motion, **rows)
                solved = float(np.linalg.norm(seen["angular"]))
                self.assertGreater(solved, 1.0e-5)
                self.assertAlmostEqual(float(np.linalg.norm(seen["reported"])), solved, delta=1.0e-6 + 1.0e-4 * solved)
                if zero_axis == 2:  # the spin row acts about the plane's normal only
                    np.testing.assert_allclose(seen["reported"][:2], 0.0, atol=1.0e-6)
                else:  # the rolling pair acts about the tangents only
                    self.assertAlmostEqual(float(seen["reported"][2]), 0.0, delta=1.0e-6)

        seen = {}

        def observe_base(solver, contacts, observables):
            seen["reported"] = observables.contact_f.numpy()[0, 3:].copy()

        _simulate("sphere", 0.0, steps=3, angular=(0.0, 0.0, 60.0), contact_f=True, observe=observe_base)
        np.testing.assert_array_equal(seen["reported"], 0.0)

    def test_free_joint_parent_wrench_balances_the_angular_rows(self):
        """Report a zero BODY_PARENT_F on a free joint while its spin or rolling rows slow the sphere.

        Rotated FREE root anchors put the rows' Jacobians in the anchor frame; the reported wrench stays world-frame.
        """
        cases = [
            (m, a, d)
            for m, a in ((_TORSIONAL, (0.0, 0.0, 60.0)), (_ROLLING_MODE, (100.0, 0.0, 0.0)))
            for d in (None, 90.0, 30.0)
        ]
        for mode, angular, anchor_deg in cases:
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["parent_f"] = observables.body_parent_f.numpy()[1]

            with self.subTest(mode=mode.name, anchor_deg=anchor_deg):
                _, twist, _ = _simulate(
                    "sphere",
                    0.0,
                    steps=2,
                    angular=angular,
                    friction_mode=mode,
                    rolling_material=0.01,
                    torsional_material=0.01,
                    parent_f=True,
                    anchor_deg=anchor_deg,
                    observe=observe,
                )
                self.assertLess(np.linalg.norm(twist[3:6]), 0.99 * np.linalg.norm(angular))
                np.testing.assert_allclose(seen["parent_f"], 0.0, atol=1.0e-5)

    def test_pair_takes_either_shapes_components_and_the_larger_coefficient(self):
        """Enable a row when either shape's mode enables it, and bound it by the larger coefficient of both shapes.

        The sliding table's coefficients count once the sphere's mode enables a row, a rolling table gives a
        sliding sphere the rows too, and a rolling-only sphere on a torsional table gets both.
        """
        torsional = np.array([0.004, 0.002], dtype=np.float32)
        rolling = np.array([0.003, 0.001], dtype=np.float32)
        for modes, expected in (
            ((_SLIDING, _ROLLING_MODE), 6),
            ((_ROLLING_MODE, _SLIDING), 6),
            ((_SLIDING, _TORSIONAL), 4),
            ((_SLIDING, _ROLLING_ONLY), 5),
            ((_TORSIONAL, _ROLLING_ONLY), 6),
        ):
            seen = {}

            def on_solver(solver):
                solver.model.shape_material_mu_torsional.assign(torsional)
                solver.model.shape_material_mu_rolling.assign(rolling)
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

            def observe(solver, contacts, observables, seen=seen):
                slot = int(solver._contact_slot.numpy()[0])
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
                seen["mu"] = solver._mf_row_mu.numpy()[0][slot + 3 : slot + seen["slots"]]

            with self.subTest(table=modes[0].name, sphere=modes[1].name):
                _simulate("sphere", 0.0, steps=1, friction_mode=modes, on_solver=on_solver, observe=observe)
                self.assertEqual(seen["slots"], expected)
                want = {
                    6: [rolling.max(), rolling.max(), torsional.max()],
                    5: [rolling.max()] * 2,
                    4: [torsional.max()],
                }
                np.testing.assert_array_equal(seen["mu"], want[expected])

    def test_rows_need_a_free_body_route_shape_above_sliding(self):
        """Build no rows for torsional shapes only on articulated bodies, and for a model without free bodies."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane()
        link = builder.add_link(mass=_MASS, inertia=wp.mat33(*(np.eye(3) * 1.0e-4).ravel()), lock_inertia=True)
        joint = builder.add_joint_prismatic(
            -1, link, parent_xform=wp.transform((0.0, 0.0, 0.0201), wp.quat_identity()), axis=newton.Axis.X
        )
        builder.add_articulation([joint])
        builder.add_shape_box(
            link,
            hx=0.02,
            hy=0.02,
            hz=0.02,
            cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=_ROLLING_MODE),
        )
        free = builder.add_body(
            xform=wp.transform((0.5, 0.0, _RADIUS), wp.quat_identity()),
            mass=_MASS,
            inertia=wp.mat33(*(np.eye(3) * 1.0e-4).ravel()),
            lock_inertia=True,
        )
        builder.add_shape_sphere(free, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        model = builder.finalize()
        with self.assertWarns(NewtonWarning):
            solver = SolverSteel(model)
        self.assertFalse(solver._free_rigid_angular_rows)
        # A rolling ground reaches the free sphere's contacts; the link's contacts still have no torsion radius.
        modes = model.shape_material_friction_mode.numpy()
        modes[0] = int(_ROLLING_MODE)
        model.shape_material_friction_mode.assign(modes)
        with self.assertWarnsRegex(NewtonWarning, "articulated contacts"):
            solver = SolverSteel(model)
        self.assertTrue(solver._free_rigid_angular_rows)

    def test_invalid_values_raise_and_unsupported_options_warn(self):
        """Reject invalid modes and coefficients; leave the rows off, warning for rolling friction, for unsupported options."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        for options, option in (
            # Point friction: bisection with persistent patches would warn about the patches as well.
            ({"friction_mode": "bisection", "friction_anchor_beta": 0.0}, "friction_mode='bisection'"),
        ):
            with self.subTest(option=option):
                with self.assertWarnsRegex(NewtonWarning, "does not support rolling friction"):
                    solver = SolverSteel(model, **options)
                self.assertFalse(solver._free_rigid_angular_rows)
        # The CPU solve has no angular rows.
        cpu_builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        rolling_cfg = newton.ModelBuilder.ShapeConfig(friction_mode=_ROLLING_MODE)
        cpu_builder.add_shape_sphere(cpu_builder.add_body(), radius=_RADIUS, cfg=rolling_cfg)
        cpu_builder.add_ground_plane(cfg=rolling_cfg)
        with self.subTest(option="cpu"), self.assertWarnsRegex(NewtonWarning, "does not support rolling friction"):
            solver = SolverSteel(cpu_builder.finalize(device="cpu"))
        self.assertFalse(solver._free_rigid_angular_rows)
        for mode in (-1, 4):
            model.shape_material_friction_mode.fill_(mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "ShapeFrictionMode value"):
                SolverSteel(model)
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        solver = SolverSteel(model)
        model.shape_material_friction_mode.fill_(4)
        spatial_inertia = solver._body_I_m.numpy()
        model.body_mass.assign(2.0 * model.body_mass.numpy())
        flags = newton.ModelFlags.SHAPE_PROPERTIES | newton.ModelFlags.BODY_INERTIAL_PROPERTIES
        with self.assertRaisesRegex(ValueError, "ShapeFrictionMode value"):
            solver.notify_model_changed(flags)
        # The check raises after the notification's other updates are applied.
        self.assertFalse(np.array_equal(solver._body_I_m.numpy(), spatial_inertia))
        # Reject an invalid coefficient that a mode enables, at construction and at notify.
        for name, mode in (("shape_material_mu_torsional", _TORSIONAL), ("shape_material_mu_rolling", _ROLLING_MODE)):
            array = getattr(model, name)
            original = array.numpy()
            for value in (-1.0e-3, np.nan):
                model.shape_material_friction_mode.fill_(int(mode))
                array.fill_(value)
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    SolverSteel(model)
                array.assign(original)
                solver = SolverSteel(model)
                array.fill_(value)
                with self.subTest(name=name, value=value, notify=True), self.assertRaisesRegex(ValueError, name):
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                array.assign(original)
        # A coefficient that no mode enables is not read.
        model.shape_material_friction_mode.fill_(int(_TORSIONAL))
        model.shape_material_mu_rolling.fill_(-1.0)
        SolverSteel(model)
        model.shape_material_mu_rolling.fill_(0.0)
        # A solver built without the rows ignores later mode edits, and the notification warns about them.
        model.shape_material_friction_mode.fill_(int(_SLIDING))
        solver = SolverSteel(model)
        for mode in (4, int(_ROLLING_MODE)):
            model.shape_material_friction_mode.fill_(mode)
            with self.assertWarnsRegex(NewtonWarning, "construct a new solver for the edited modes"):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        self.assertFalse(solver._free_rigid_angular_rows)

    def test_contact_friction_scale_scales_both_angular_coefficients(self):
        """Scale both angular coefficients by contact_friction_scale, at construction and after a shape notify.

        The spin row slows a spinning sphere at the scaled Coulomb rate, and a zero scale leaves the spin.
        """
        torsional, rolling = 5.0e-4, 2.0e-3
        rate = torsional * _GRAVITY / (0.4 * _RADIUS**2)
        free_spin = 6.0 * (1.0 - 0.05 * _DT) ** 96
        for scale in (0.0, 0.5, 1.0, 2.0):
            for notify in (False, True):
                seen = {}

                def on_solver(solver, notify=notify):
                    if notify:
                        solver.model.shape_material_mu_torsional.fill_(torsional)
                        solver.model.shape_material_mu_rolling.fill_(rolling)
                        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

                def observe(solver, contacts, observables, seen=seen):
                    count = solver.model.shape_count
                    seen["torsional"] = solver._free_rigid_mu_torsional.numpy()[:count]
                    seen["rolling"] = solver._free_rigid_mu_rolling.numpy()[:count]

                # The notify case builds the solver with other coefficients and notifies the tested ones.
                built = 3.0 if notify else 1.0
                with self.subTest(scale=scale, notify=notify):
                    _, twist, _ = _simulate(
                        "sphere",
                        0.2,
                        angular=(0.0, 0.0, 6.0),
                        friction_mode=_ROLLING_MODE,
                        torsional_material=built * torsional,
                        rolling_material=built * rolling,
                        contact_friction_scale=scale,
                        on_solver=on_solver,
                        observe=observe,
                    )
                    np.testing.assert_array_equal(seen["torsional"], np.float32(torsional) * np.float32(scale))
                    np.testing.assert_array_equal(seen["rolling"], np.float32(rolling) * np.float32(scale))
                    self.assertAlmostEqual(twist[5], free_spin - scale * rate * 0.2, delta=0.1)

    def test_scaled_angular_coefficient_outside_float32_raises(self):
        """Reject an enabled angular coefficient whose product with contact_friction_scale overflows float32."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
        for name in ("shape_material_mu_torsional", "shape_material_mu_rolling"):
            array = getattr(model, name)
            array.fill_(1.0e30)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"{name} \\* contact_friction_scale"):
                SolverSteel(model, contact_friction_scale=1.0e10)
            array.fill_(1.0e-3)
            solver = SolverSteel(model, contact_friction_scale=1.0e10)
            array.fill_(1.0e30)
            with self.subTest(name=name, notify=True), self.assertRaisesRegex(ValueError, name):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            array.fill_(1.0e-3)
        # The unscaled coefficient is in range.
        model.shape_material_mu_rolling.fill_(1.0e30)
        SolverSteel(model)

    def test_eager_shape_notify_reads_one_status_on_the_host(self):
        """Check an eager shape notification's friction inputs on the device and read back one small status."""
        model, _ = _scene("sphere", count=64)
        numpy = wp.array.numpy
        for mode, rows in ((_ROLLING_MODE, True), (_SLIDING, False)):
            model.shape_material_friction_mode.fill_(int(mode))
            model.shape_material_mu_torsional.fill_(1.0e-3)
            model.shape_material_mu_rolling.fill_(1.0e-3)
            solver = SolverSteel(model)
            self.assertEqual(solver._free_rigid_angular_rows, rows)
            sizes = []

            def counting_numpy(array, *args, sizes=sizes, **kwargs):
                sizes.append(int(array.size))
                return numpy(array, *args, **kwargs)

            with self.subTest(mode=mode.name), mock.patch.object(wp.array, "numpy", counting_numpy):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
            # The angular rows add the mode and coefficient checks to the status; neither copies a shape array.
            self.assertEqual(sizes, [2] if rows else [1])

    def test_articulated_rolling_warns_whatever_the_free_body_shapes(self):
        """Warn about rolling friction on an articulated sphere's contact, which keeps three rows, with or without a free sphere.

        Rolling comes from the sphere or from the ground. A torsional free sphere elsewhere turns the free-body rows on;
        the articulated sphere's contact stays sliding.
        """
        rolling_cfg = {"mu_rolling": 0.002, "friction_mode": _ROLLING_ONLY}
        for rolling_shape, free_sphere in itertools.product(("sphere", "ground"), (False, True)):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            ground_cfg = newton.ModelBuilder.ShapeConfig(**rolling_cfg) if rolling_shape == "ground" else None
            builder.add_ground_plane(cfg=ground_cfg)
            inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
            root = builder.add_link(
                xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            child = builder.add_link(
                xform=wp.transform((0.0, 0.0, 2.0 * _RADIUS), wp.quat_identity()),
                mass=_MASS,
                inertia=inertia,
                lock_inertia=True,
            )
            joints = [
                builder.add_joint_free(root),
                builder.add_joint_fixed(
                    root, child, parent_xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
                ),
            ]
            builder.add_articulation(joints)
            articulated_sphere = builder.add_shape_sphere(
                root,
                radius=_RADIUS,
                cfg=newton.ModelBuilder.ShapeConfig(density=0.0, **(rolling_cfg if rolling_shape == "sphere" else {})),
            )
            if free_sphere:
                free = builder.add_body(
                    xform=wp.transform((0.5, 0.0, _RADIUS), wp.quat_identity()),
                    mass=_MASS,
                    inertia=inertia,
                    lock_inertia=True,
                )
                builder.add_shape_sphere(
                    free,
                    radius=_RADIUS,
                    cfg=newton.ModelBuilder.ShapeConfig(density=0.0, mu_torsional=5.0e-4, friction_mode=_TORSIONAL),
                )
            model = builder.finalize()
            with self.subTest(rolling_shape=rolling_shape, free_sphere=free_sphere):
                with self.assertWarnsRegex(
                    NewtonWarning,
                    "does not support rolling friction on articulated contacts",
                ):
                    solver = SolverSteel(model)
                self.assertEqual(solver._free_rigid_angular_rows, free_sphere)
                pipeline = newton.CollisionPipeline(model, deterministic=_RUN_TO_RUN)
                contacts = pipeline.contacts()
                state_0, state_1 = model.state(), model.state()
                pipeline.collide(state_0, contacts)
                solver.step(state_0, state_1, model.control(), contacts, _DT)
                count = int(contacts.rigid_contact_count.numpy()[0])
                on_sphere = (contacts.rigid_contact_shape0.numpy()[:count] == articulated_sphere) | (
                    contacts.rigid_contact_shape1.numpy()[:count] == articulated_sphere
                )
                slots = solver._contact_slots_needed.numpy()[:count]
                self.assertTrue(np.any(on_sphere))
                np.testing.assert_array_equal(slots[on_sphere], 3)


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFrictionOverrides(unittest.TestCase):
    def test_override_matches_the_mode_and_material(self):
        """Give the rolling override and a rolling mode with the same coefficient the same trajectory, at any scale."""
        for scale in (1.0, 0.5, 3.0):
            with self.subTest(scale=scale):
                override = _simulate(
                    "sphere",
                    0.5,
                    rolling_material=0.0,
                    free_rigid_rolling_friction=0.002,
                    contact_friction_scale=scale,
                    **_ROLLING,
                )
                shapes = _simulate(
                    "sphere",
                    0.5,
                    friction_mode=_ROLLING_ONLY,
                    rolling_material=0.002,
                    contact_friction_scale=scale,
                    **_ROLLING,
                )
                np.testing.assert_array_equal(override[0], shapes[0])
                np.testing.assert_array_equal(override[1], shapes[1])

    def test_override_stops_a_rolling_sphere_on_sliding_shapes(self):
        """Stop a rolling sphere at the Coulomb distance from the solver-wide rolling coefficient alone."""
        _, twist, travel = _simulate("sphere", 0.8, free_rigid_rolling_friction=0.002, **_ROLLING)
        self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
        expected = _coulomb_stopping_distance(0.3, 0.002)
        self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_one_override_keeps_the_other_component_on_the_modes(self):
        """Override only rolling: a sliding shape gets no spin row, a torsional shape keeps its material spin row."""
        for mode, slots in ((_SLIDING, 5), (_TORSIONAL, 6)):
            seen = {}

            def observe(solver, contacts, observables, seen=seen):
                seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
                seen["modes"] = solver._free_rigid_override_modes.numpy()
                seen["rolling"] = solver._free_rigid_mu_rolling.numpy()[: solver.model.shape_count]
                seen["model_modes"] = solver.model.shape_material_friction_mode.numpy()

            with self.subTest(mode=mode.name):
                _simulate(
                    "sphere",
                    0.0,
                    steps=1,
                    friction_mode=mode,
                    torsional_material=5.0e-4,
                    free_rigid_rolling_friction=0.001,
                    observe=observe,
                )
                self.assertEqual(seen["slots"], slots)
                np.testing.assert_array_equal(seen["modes"], int(mode) | int(_ROLLING_ONLY))
                np.testing.assert_array_equal(seen["model_modes"], int(mode))
                np.testing.assert_array_equal(seen["rolling"], np.float32(0.001))

    def test_overrides_leave_frictionless_pairs_frictionless(self):
        """Give a pair of NONE shapes no angular rows and no friction under both overrides."""
        seen = {}

        def observe(solver, contacts, observables):
            seen["slots"] = int(solver._contact_slots_needed.numpy()[0])
            seen["modes"] = solver._free_rigid_override_modes.numpy()

        _, twist, _ = _simulate(
            "sphere",
            0.3,
            friction_mode=newton.ShapeFrictionMode.NONE,
            angular=(0.0, 0.0, 6.0),
            free_rigid_rolling_friction=0.002,
            free_rigid_torsional_friction=0.001,
            observe=observe,
        )
        np.testing.assert_array_equal(seen["modes"], 0)
        self.assertLessEqual(seen["slots"], 3)
        self.assertGreater(twist[5], 5.8)

    def test_override_sets_the_coefficient_of_a_pair_with_one_frictionless_shape(self):
        """Stop a NONE sphere on a sliding table at the override's Coulomb distance, whatever the sphere's material."""
        _, twist, travel = _simulate(
            "sphere",
            0.8,
            friction_mode=(_SLIDING, newton.ShapeFrictionMode.NONE),
            rolling_material=0.05,
            free_rigid_rolling_friction=0.002,
            **_ROLLING,
        )
        self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
        expected = _coulomb_stopping_distance(0.3, 0.002)
        self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_invalid_overrides_raise(self):
        """Reject a negative or non-finite override, one that overflows float32 once scaled, and unsupported options."""
        model, _ = _scene("sphere")
        for name in ("free_rigid_torsional_friction", "free_rigid_rolling_friction"):
            for value in (-1.0e-3, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    SolverSteel(model, **{name: value})
            with self.subTest(name=name, scaled=True), self.assertRaisesRegex(ValueError, f"{name} \\* contact"):
                SolverSteel(model, contact_friction_scale=1.0e10, **{name: 1.0e30})
        with self.assertRaisesRegex(NotImplementedError, "require CUDA"):
            SolverSteel(model, free_rigid_rolling_friction=1.0e-3, friction_mode="bisection", friction_anchor_beta=0.0)
        solver = SolverSteel(model, free_rigid_rolling_friction=1.0e-3)
        self.assertEqual(solver.free_rigid_rolling_friction, 1.0e-3)
        self.assertIsNone(solver.free_rigid_torsional_friction)

    def test_explicit_overrides_are_checked_without_free_bodies(self):
        """Check an override's float32 range and its options on a model whose only body is a hinged link."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.add_ground_plane()
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        link = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
        joint = builder.add_joint_revolute(-1, link, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
        builder.add_articulation([joint])
        builder.add_shape_sphere(link, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
        model = builder.finalize()
        with self.assertRaisesRegex(NotImplementedError, "require CUDA"):
            SolverSteel(model, free_rigid_rolling_friction=0.01, friction_mode="bisection", friction_anchor_beta=0.0)
        with self.assertRaisesRegex(ValueError, r"free_rigid_rolling_friction \* contact"):
            SolverSteel(model, contact_friction_scale=1.0e9, free_rigid_rolling_friction=1.0e32)
        self.assertFalse(SolverSteel(model, free_rigid_rolling_friction=0.01)._free_rigid_angular_rows)

    def test_override_replaces_an_overflowing_material_coefficient(self):
        """Accept a material coefficient that overflows once scaled when an override replaces it."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_ONLY))
        model.shape_material_mu_rolling.fill_(1.0e30)
        solver = SolverSteel(model, contact_friction_scale=1.0e10, free_rigid_rolling_friction=2.0e-13)
        np.testing.assert_allclose(solver._free_rigid_mu_rolling.numpy()[: model.shape_count], 2.0e-3, rtol=1.0e-6)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        solver.check_constraint_capacity()
        with self.assertRaisesRegex(ValueError, r"shape_material_mu_rolling \* contact_friction_scale"):
            SolverSteel(model, contact_friction_scale=1.0e10)

    def test_angular_coefficients_are_validated_per_world(self):
        """Check a rolling coefficient only in worlds where a mode enables rolling, or anywhere for a global shape."""
        for global_plane in (False, True):
            builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
            inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
            if global_plane:
                builder.add_ground_plane()
            for world_mode in (_ROLLING_ONLY, newton.ShapeFrictionMode.SLIDING):
                builder.begin_world()
                if not global_plane:
                    builder.add_ground_plane()
                body = builder.add_body(
                    xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()), mass=_MASS, inertia=inertia
                )
                builder.add_shape_sphere(
                    body, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0, friction_mode=world_mode)
                )
                builder.end_world()
            model = builder.finalize()
            world = model.shape_world.numpy()
            # World 1's shapes, and a global plane, take a rolling coefficient that overflows at scale 4.
            values = np.full(model.shape_count, 4.0e-3, dtype=np.float32)
            values[(world == 1) | (world < 0)] = 1.0e38
            with self.subTest(global_plane=global_plane):
                model.shape_material_mu_rolling.assign(values)
                if global_plane:
                    with self.assertRaisesRegex(ValueError, "shape_material_mu_rolling"):
                        SolverSteel(model, contact_friction_scale=4.0)
                    continue
                SolverSteel(model, contact_friction_scale=4.0)
                model.shape_material_mu_rolling.fill_(4.0e-3)
                solver = SolverSteel(model, contact_friction_scale=4.0)
                with wp.ScopedCapture(model.device) as capture:
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                model.shape_material_mu_rolling.assign(values)
                wp.capture_launch(capture.graph)
                solver.check_constraint_capacity()
                solver.snapshot_constraint_status()
                solver.check_constraint_capacity(snapshot=True)

    def test_negative_angular_coefficient_is_rejected_at_zero_scale(self):
        """Reject a negative rolling coefficient at contact_friction_scale=0, eagerly and from a captured refresh."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_ONLY))
        model.shape_material_mu_rolling.fill_(4.0e-3)
        solver = SolverSteel(model, contact_friction_scale=0.0)
        model.shape_material_mu_rolling.fill_(-0.5)
        with self.assertRaisesRegex(ValueError, "shape_material_mu_rolling"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.fill_(4.0e-3)
        solver = SolverSteel(model, contact_friction_scale=0.0)
        with wp.ScopedCapture(model.device) as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.fill_(-0.5)
        wp.capture_launch(capture.graph)
        with self.assertRaisesRegex(RuntimeError, "enabled torsional or rolling coefficient"):
            solver.check_constraint_capacity()
        solver.snapshot_constraint_status()
        with self.assertRaisesRegex(RuntimeError, "enabled torsional or rolling coefficient"):
            solver.check_constraint_capacity(snapshot=True)

    def test_angular_validation_follows_generated_and_custom_contacts(self):
        """Reject an invalid rolling material wherever a generated or caller-supplied contact uses it."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(_ROLLING_ONLY))
        model.shape_contact_pairs = wp.empty(0, dtype=wp.vec2i, device=model.device)
        pairs = wp.array([[0, 1]], dtype=wp.vec2i, device=model.device)
        for broad_phase in ("nxn", "sap", "explicit"):
            with self.subTest(broad_phase=broad_phase):
                model.shape_collision_group.assign([1, 2] if broad_phase == "explicit" else [1, 1])
                model.shape_material_mu_rolling.fill_(0.002)
                solver = SolverSteel(model, contact_friction_scale=4.0)
                options = {"shape_pairs_filtered": pairs} if broad_phase == "explicit" else {}
                pipeline = newton.CollisionPipeline(model, broad_phase=broad_phase, **options)
                state, result, contacts = model.state(), model.state(), pipeline.contacts()
                pipeline.collide(state, contacts)
                self.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
                with wp.ScopedCapture(model.device) as capture:
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                model.shape_material_mu_rolling.fill_(1.0e38)
                wp.capture_launch(capture.graph)
                if broad_phase == "explicit":
                    # Only the caller's pair list joins these groups. The first step consumes its coefficient.
                    solver.check_constraint_capacity()
                    solver.step(state, result, model.control(), contacts, 1.0 / 120.0)
                else:
                    with self.assertRaisesRegex(ValueError, "shape_material_mu_rolling"):
                        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                with self.assertRaisesRegex(RuntimeError, "enabled torsional or rolling coefficient"):
                    solver.check_constraint_capacity()

    def test_free_body_torsion_edit_asks_for_a_new_solver(self):
        """A notified torsional mode on a free sphere built without the rows says to construct a new solver."""
        model, _ = _scene("sphere")
        model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING))
        solver = SolverSteel(model)
        self.assertFalse(solver._free_rigid_angular_rows)
        model.shape_material_friction_mode.fill_(int(_TORSIONAL))
        with self.assertWarnsRegex(NewtonWarning, "spin rows only for the friction modes it was constructed with"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        self.assertTrue(SolverSteel(model)._free_rigid_angular_rows)

    def test_captured_angular_coefficient_overflow_is_reported(self):
        """Report a captured notification's overflowing torsional or rolling coefficient, as for sliding friction."""
        pattern = "enabled torsional or rolling coefficient"
        for name in ("shape_material_mu_torsional", "shape_material_mu_rolling"):
            with self.subTest(name=name):
                model, _ = _scene("sphere")
                model.shape_material_friction_mode.fill_(int(_ROLLING_MODE))
                model.shape_material_mu_torsional.fill_(2.0e-3)
                model.shape_material_mu_rolling.fill_(4.0e-3)
                solver = SolverSteel(model, contact_friction_scale=1.0e10)
                with wp.ScopedCapture(model.device) as capture:
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                getattr(model, name).fill_(1.0e30)
                wp.capture_launch(capture.graph)
                with self.assertRaisesRegex(RuntimeError, pattern):
                    solver.check_constraint_capacity()
                solver.snapshot_constraint_status()
                with self.assertRaisesRegex(RuntimeError, pattern):
                    solver.check_constraint_capacity(snapshot=True)
                getattr(model, name).fill_(2.0e-3)
                wp.capture_launch(capture.graph)
                with self.assertRaisesRegex(RuntimeError, "scaled shape friction was not finite in worlds"):
                    solver.check_constraint_capacity()
                solver.reset(model.state())
                solver.check_constraint_capacity()

    def test_coefficients_of_shapes_off_the_free_body_route_are_not_validated(self):
        """A hinged sphere's rolling mode enables nothing and its coefficient is unchecked while another world rolls."""
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        cfg = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3, friction_mode=_ROLLING_ONLY)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        hinged = None
        for hinge in (True, False):
            builder.begin_world()
            builder.add_ground_plane()
            if hinge:
                body = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                joint = builder.add_joint_revolute(-1, body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
                builder.add_articulation([joint])
                hinged = builder.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
            else:
                body = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                builder.add_shape_sphere(body, radius=_RADIUS, cfg=cfg)
            builder.end_world()
        model = builder.finalize()
        values = model.shape_material_mu_rolling.numpy()
        values[hinged] = 1.0e38
        model.shape_material_mu_rolling.assign(values)
        with self.assertWarnsRegex(
            NewtonWarning,
            "does not support rolling friction on articulated contacts",
        ):
            solver = SolverSteel(model, contact_friction_scale=4.0)
        self.assertTrue(solver._free_rigid_angular_rows)
        model.shape_material_mu_rolling.fill_(4.0e-3)
        with self.assertWarnsRegex(
            NewtonWarning,
            "does not support rolling friction on articulated contacts",
        ):
            solver = SolverSteel(model, contact_friction_scale=4.0)
        with wp.ScopedCapture(model.device) as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.assign(values)
        wp.capture_launch(capture.graph)
        solver.check_constraint_capacity()

    def test_coefficients_of_an_empty_variant_row_are_not_validated(self):
        """An empty variant row keeps its rolling mode but no collision flags, so it enables and counts nothing."""
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        rolling = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3, friction_mode=_ROLLING_ONLY)
        sliding = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3)
        variants = []
        for long in (False, True):
            variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
            body = variant.add_body()
            variant.add_shape_sphere(body, radius=_RADIUS, cfg=sliding)
            if long:
                variant.add_shape_sphere(body, radius=0.5 * _RADIUS, cfg=rolling)
            variants.append(variant)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for world in range(2):
            builder.begin_world()
            builder.add_ground_plane()
            body = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
            if world == 0:
                builder.add_shape_sphere(body, radius=_RADIUS, cfg=rolling)
            else:
                builder.add_body_variants(body, variants, initial=1)
                variant_body = body
            builder.end_world()
        model = builder.finalize()
        solver = SolverSteel(model, contact_friction_scale=4.0)
        self.assertTrue(solver._free_rigid_angular_rows)
        flags = model.select_body_variants(
            wp.array([0], dtype=wp.int32, device=model.device),
            bodies=wp.array([variant_body], dtype=wp.int32, device=model.device),
        )
        solver.notify_model_changed(flags)
        world = model.shape_world.numpy()
        values = model.shape_material_mu_rolling.numpy()
        values[world == 1] = 1.0e38
        model.shape_material_mu_rolling.assign(values)
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        solver.check_constraint_capacity()

    def test_coefficients_of_a_static_shape_with_only_articulated_partners_are_not_validated(self):
        """A plane with only a hinged partner enables nothing; its coefficient is unchecked while a free world rolls."""
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        rolling = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3, friction_mode=_ROLLING_ONLY)
        sliding = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        plane = None
        for hinge in (True, False):
            builder.begin_world()
            if hinge:
                plane = builder.add_ground_plane(cfg=rolling)
                body = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                joint = builder.add_joint_revolute(-1, body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
                builder.add_articulation([joint])
                builder.add_shape_sphere(body, radius=_RADIUS, cfg=sliding)
            else:
                builder.add_ground_plane()
                body = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                builder.add_shape_sphere(body, radius=_RADIUS, cfg=rolling)
            builder.end_world()
        model = builder.finalize()
        values = model.shape_material_mu_rolling.numpy()
        values[plane] = 1.0e38
        model.shape_material_mu_rolling.assign(values)
        with self.assertWarnsRegex(
            NewtonWarning,
            "does not support rolling friction on articulated contacts",
        ):
            solver = SolverSteel(model, contact_friction_scale=4.0)
        self.assertTrue(solver._free_rigid_angular_rows)
        model.shape_material_mu_rolling.fill_(4.0e-3)
        with self.assertWarnsRegex(
            NewtonWarning,
            "does not support rolling friction on articulated contacts",
        ):
            solver = SolverSteel(model, contact_friction_scale=4.0)
        with wp.ScopedCapture(model.device) as capture:
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        model.shape_material_mu_rolling.assign(values)
        wp.capture_launch(capture.graph)
        solver.check_constraint_capacity()

    def test_coefficients_next_to_a_shape_without_shape_collisions_are_not_validated(self):
        """A rolling shape that collides only with particles, or not at all, enables nothing in its world.

        A variant shape that collides with shapes is the positive control: it enables rolling there.
        """
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        rolling = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3, friction_mode=_ROLLING_ONLY)
        sliding = newton.ModelBuilder.ShapeConfig(density=0.0, mu_rolling=4.0e-3)
        particle_only = newton.ModelBuilder.ShapeConfig(
            density=0.0, mu_rolling=4.0e-3, friction_mode=_ROLLING_ONLY, has_shape_collision=False
        )
        render_only = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            mu_rolling=4.0e-3,
            friction_mode=_ROLLING_ONLY,
            has_shape_collision=False,
            has_particle_collision=False,
        )
        for case, extra_cfg in (("particle_variant", particle_only), ("rigid_variant", rolling), ("render_only", None)):
            with self.subTest(case=case):
                variants = []
                for extra in (False, True):
                    variant = newton.ModelBuilder(up_axis=newton.Axis.Z)
                    body = variant.add_body()
                    variant.add_shape_sphere(body, radius=_RADIUS, cfg=sliding)
                    if extra and extra_cfg is not None:
                        variant.add_shape_sphere(body, radius=0.5 * _RADIUS, cfg=extra_cfg)
                    variants.append(variant)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                for world in range(2):
                    builder.begin_world()
                    builder.add_ground_plane()
                    body = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                    if world == 0:
                        builder.add_shape_sphere(body, radius=_RADIUS, cfg=rolling)
                    elif extra_cfg is not None:
                        builder.add_body_variants(body, variants, initial=0)
                        variant_body = body
                    else:
                        builder.add_shape_sphere(body, radius=_RADIUS, cfg=sliding)
                        builder.add_shape_sphere(body, radius=0.5 * _RADIUS, cfg=render_only)
                    builder.end_world()
                model = builder.finalize()
                world = model.shape_world.numpy()
                values = model.shape_material_mu_rolling.numpy()
                values[world == 1] = 1.0e38
                model.shape_material_mu_rolling.assign(values)
                solver = SolverSteel(model, contact_friction_scale=4.0)
                self.assertTrue(solver._free_rigid_angular_rows)
                with wp.ScopedCapture(model.device) as capture:
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                if extra_cfg is not None:
                    flags = model.select_body_variants(
                        wp.array([1], dtype=wp.int32, device=model.device),
                        bodies=wp.array([variant_body], dtype=wp.int32, device=model.device),
                    )
                    if case == "rigid_variant":
                        with self.assertRaisesRegex(ValueError, "shape_material_mu_rolling"):
                            solver.notify_model_changed(flags)
                        wp.capture_launch(capture.graph)
                        with self.assertRaisesRegex(RuntimeError, "enabled torsional or rolling coefficient"):
                            solver.check_constraint_capacity()
                        continue
                    solver.notify_model_changed(flags)
                wp.capture_launch(capture.graph)
                solver.check_constraint_capacity()

    def test_global_shape_rejection_flags_only_the_worlds_that_take_the_component(self):
        """A shared plane's overflowing coefficient flags the worlds whose contacts take that component, and itself."""
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        for name, mode in (("shape_material_mu_rolling", _ROLLING_ONLY), ("shape_material_mu_torsional", _TORSIONAL)):
            with self.subTest(name=name):
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                # Exercise both a shared floor with a local mode and a global mode limited by collision groups.
                grouped = mode == _ROLLING_ONLY
                plane = builder.add_ground_plane(
                    cfg=builder.ShapeConfig(friction_mode=mode if grouped else newton.ShapeFrictionMode.SLIDING)
                )
                for world, world_mode in enumerate((mode, newton.ShapeFrictionMode.SLIDING)):
                    builder.begin_world()
                    body = builder.add_body(
                        xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()), mass=_MASS, inertia=inertia
                    )
                    builder.add_shape_sphere(
                        body,
                        radius=_RADIUS,
                        cfg=newton.ModelBuilder.ShapeConfig(
                            density=0.0, friction_mode=world_mode, collision_group=2 if grouped and world == 1 else 1
                        ),
                    )
                    builder.end_world()
                model = builder.finalize()
                getattr(model, name).fill_(4.0e-3)
                solver = SolverSteel(model, contact_friction_scale=4.0)
                with wp.ScopedCapture(model.device) as capture:
                    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
                values = getattr(model, name).numpy()
                values[plane] = 1.0e38
                getattr(model, name).assign(values)
                wp.capture_launch(capture.graph)
                with self.assertRaisesRegex(RuntimeError, "enabled torsional or rolling coefficient"):
                    solver.check_constraint_capacity()
                np.testing.assert_array_equal(solver._shape_mu_invalid_world.numpy(), [True, False, True])
                np.testing.assert_array_equal(solver._shape_friction_rejected.numpy(), [True, False, True])

    def test_global_free_body_rejection_uses_its_solve_world(self):
        """A global rolling body has one solve world even when it can touch planes in two model worlds."""
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        body = builder.add_body(xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()))
        shape = builder.add_shape_sphere(body, radius=_RADIUS, cfg=builder.ShapeConfig(friction_mode=_ROLLING_ONLY))
        for _ in range(2):
            builder.begin_world()
            builder.add_ground_plane()
            builder.end_world()
        model = builder.finalize()
        solver = SolverSteel(model, contact_friction_scale=4.0)
        values = model.shape_material_mu_rolling.numpy()
        values[shape] = 1.0e38
        model.shape_material_mu_rolling.assign(values)
        with self.assertRaisesRegex(ValueError, "shape_material_mu_rolling"):
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        np.testing.assert_array_equal(solver._shape_friction_rejected.numpy(), [True, False, True])

    def test_mode_warning_names_each_remedy_for_free_body_and_articulated_torsion(self):
        """A torsional edit on a free sphere and on a hinged sphere without a patch radius names both remedies."""
        inertia = wp.mat33(*(np.eye(3) * 0.4 * _MASS * _RADIUS**2).astype(np.float32).ravel())
        pose = wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity())
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(builder)
        for hinge in (False, True):
            builder.begin_world()
            builder.add_ground_plane()
            if hinge:
                body = builder.add_link(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
                joint = builder.add_joint_revolute(-1, body, axis=wp.vec3(1.0, 0.0, 0.0), parent_xform=pose)
                builder.add_articulation([joint])
            else:
                body = builder.add_body(xform=pose, mass=_MASS, inertia=inertia, lock_inertia=True)
            builder.add_shape_sphere(body, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
            builder.end_world()
        model = builder.finalize()
        solver = SolverSteel(model)
        self.assertFalse(solver._free_rigid_angular_rows)
        model.shape_material_friction_mode.fill_(int(_TORSIONAL))
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        messages = [str(w.message) for w in seen if issubclass(w.category, NewtonWarning)]
        self.assertEqual(len(messages), 1, messages)
        self.assertIn("spin rows only for the friction modes it was constructed with", messages[0])
        self.assertIn("applies torsional friction to articulated contacts only", messages[0])


_PROPAGATION = {"articulated_contact_response": "propagation"}
_RESPONSES = {"immediate": {}, "propagation": _PROPAGATION}
# Matrix-free (1) on the immediate response; the propagation responses route free-free contacts to propagation (2).
_ROUTE = {"immediate": 1, "propagation": 2}
_BOTH = {"free_rigid_rolling_friction": 0.002, "free_rigid_torsional_friction": 0.001}


def _row_arrays(solver, response):
    """Return the row type, parent, coefficient and impulse arrays that carry free-body contacts on ``response``."""
    if response == "immediate":
        return solver._mf_row_type, solver._mf_row_parent, solver._mf_row_mu, solver._mf_impulses
    return (
        solver._propagation_row_type,
        solver._propagation_row_parent,
        solver._propagation_row_mu,
        solver._propagation_impulses,
    )


def _trajectory(*args, simulate=_simulate, **kwargs):
    """Return the body's poses and twists after every step."""
    poses, twists = [], []
    simulate(*args, on_step=lambda pose, twist: (poses.append(pose), twists.append(twist)), **kwargs)
    return np.array(poses), np.array(twists)


def _warm_started_impulses(test, response_options, route):
    """Return a spinning sphere's solved angular-contact impulses and the warm start gathered from them."""
    model, _ = _scene("sphere")
    solver = SolverSteel(
        model,
        iterations=32,
        contact_warmstart=True,
        deterministic=_RUN_TO_RUN,
        **_BOTH,
        **response_options,
    )
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN, contact_matching="sticky")
    contacts = pipeline.contacts()
    states = [model.state(), model.state()]
    qd = states[0].joint_qd.numpy()
    qd[3:6] = (10.0, 0.0, 6.0)
    states[0].joint_qd.assign(qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    impulses = solver._mf_impulses if route == 1 else solver._propagation_impulses
    for steps in (20, 1):
        if steps == 1:
            # A solve-free step leaves exactly the gathered warm start in the impulses.
            solver._iterations = 0
        for _ in range(steps):
            states[0].clear_forces()
            pipeline.collide(states[0], contacts)
            solver.step(states[0], states[1], control, contacts, _DT)
            states.reverse()
        slot = int(solver._contact_slot.numpy()[0])
        if steps == 20:
            test.assertEqual(int(solver._contact_path.numpy()[0]), route)
            solved = impulses.numpy()[0, slot : slot + 6].copy()
    return solved, impulses.numpy()[0, slot : slot + 6]


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFrictionPropagation(unittest.TestCase):
    """The rows on the plain propagation response, which routes free-free contacts to the propagation rows."""

    def test_rows_take_each_response_route(self):
        """Lay out normal, sliding pair, rolling pair and spin on the route each response gives the contact."""
        for response, options in _RESPONSES.items():
            for torsional, rolling, slots in ((0.001, 0.0, 4), (0.0, 0.002, 5), (0.001, 0.002, 6)):
                seen = {}

                def observe(solver, contacts, observables, seen=seen, response=response, slots=slots):
                    count = int(contacts.rigid_contact_count.numpy()[0])
                    seen["path"] = solver._contact_path.numpy()[:count].tolist()
                    seen["slots"] = solver._contact_slots_needed.numpy()[:count].tolist()
                    row_type, row_parent, row_mu, _ = _row_arrays(solver, response)
                    slot = int(solver._contact_slot.numpy()[0])
                    seen["types"] = row_type.numpy()[0, slot : slot + slots].tolist()
                    seen["parents"] = row_parent.numpy()[0, slot + 1 : slot + slots].tolist()
                    seen["mu"] = row_mu.numpy()[0, slot + 3 : slot + slots].tolist()
                    seen["slot"] = slot

                with self.subTest(response=response, torsional=torsional, rolling=rolling):
                    _simulate(
                        "sphere",
                        0.0,
                        steps=2,
                        free_rigid_torsional_friction=torsional,
                        free_rigid_rolling_friction=rolling,
                        observe=observe,
                        **options,
                    )
                    self.assertEqual(seen["path"], [_ROUTE[response]])
                    self.assertEqual(seen["slots"], [slots])
                    angular = [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * (2 if rolling else 0)
                    angular += [PGS_CONSTRAINT_TYPE_CONTACT_SPIN] if torsional else []
                    expected = [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
                    self.assertEqual(seen["types"], expected + angular)
                    self.assertEqual(seen["parents"], [seen["slot"]] * (slots - 1))
                    coefficients = [rolling] * (2 if rolling else 0) + ([torsional] if torsional else [])
                    np.testing.assert_allclose(seen["mu"], coefficients, rtol=1.0e-6)

    def test_rolling_sphere_stops_at_the_coulomb_distance(self):
        """Stop a rolling sphere within 5% of the analytic Coulomb distance on the propagation rows."""
        for rolling in (0.002, 0.004):
            with self.subTest(rolling=rolling):
                _, twist, travel = _simulate("sphere", 0.8, **_rows(rolling=rolling), **_ROLLING, **_PROPAGATION)
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                _, _, immediate = _simulate("sphere", 0.8, **_rows(rolling=rolling), **_ROLLING)
                self.assertAlmostEqual(travel, immediate, delta=0.05 * immediate)
                expected = _coulomb_stopping_distance(0.3, rolling)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_spin_row_stops_a_spinning_sphere_at_the_coulomb_rate(self):
        """Decelerate a spinning sphere at mu_s m g / I on the propagation rows, and stop it."""
        torsional = 5.0e-4
        options = {"free_rigid_torsional_friction": torsional, "free_rigid_rolling_friction": 0.0, **_PROPAGATION}
        rate = torsional * _MASS * _GRAVITY / (0.4 * _MASS * _RADIUS**2)
        _, twist, _ = _simulate("sphere", 0.2, angular=(0.0, 0.0, 6.0), **options)
        self.assertAlmostEqual(twist[5], 6.0 - rate * 0.2, delta=0.1)
        _, twist, _ = _simulate("sphere", 0.6, angular=(0.0, 0.0, 6.0), **options)
        self.assertLess(abs(twist[5]), 1.0e-3)

    def test_spin_is_relative_to_a_turning_support(self):
        """Spin a resting sphere up to a kinematic turntable's rate at mu_s m g / I on the propagation rows."""
        torsional = 5.0e-4
        options = {"free_rigid_torsional_friction": torsional, "free_rigid_rolling_friction": 0.0, **_PROPAGATION}
        rate = torsional * _GRAVITY / (0.4 * _RADIUS**2)
        _, twist, _ = _simulate("sphere", 0.1, support_angular=(0.0, 0.0, 2.0), **options)
        self.assertAlmostEqual(twist[5], rate * 0.1, delta=0.05)
        _, twist, _ = _simulate("sphere", 0.5, support_angular=(0.0, 0.0, 2.0), **options)
        self.assertAlmostEqual(twist[5], 2.0, delta=1.0e-3)

    def test_rows_stay_within_their_bounds(self):
        """Bound the rolling pair by mu_r and the spin row by mu_s times the contact's normal impulse."""
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            impulses = solver._propagation_impulses.numpy()[0]
            seen["normal"], seen["rolling"] = impulses[slot], float(np.linalg.norm(impulses[slot + 3 : slot + 5]))
            seen["spin"] = abs(float(impulses[slot + 5]))

        for steps in (1, 5, 40):
            with self.subTest(steps=steps):
                _simulate(
                    "sphere", 0.0, steps=steps, angular=(10.0, 0.0, 6.0), observe=observe, **_BOTH, **_PROPAGATION
                )
                self.assertGreater(seen["normal"], 0.0)
                self.assertLessEqual(seen["rolling"], 0.002 * seen["normal"] * (1.0 + 1.0e-5))
                self.assertLessEqual(seen["spin"], 0.001 * seen["normal"] * (1.0 + 1.0e-5))

    def test_rows_stay_within_the_pooled_load_after_every_sweep(self):
        """Hold every rolling and spin impulse at zero before friction starts and within the pooled patch load after."""
        sweeps = _sweep_box()
        self.assertTrue(any(sweep.offset < sweep.friction_start for sweep in sweeps))
        _assert_cold_before_friction_start(self, sweeps)
        _assert_within_the_pooled_load(self, sweeps)
        # A four-anchor patch saturates far above any one anchor's load, so the pooled bound is the one in force.
        self.assertGreater(_own_load_ratio(sweeps), 2.0)

    def test_sweep_checks_catch_an_unguarded_or_unpooled_kernel(self):
        """Trip the sweep checks with the rows-off kernel, which neither holds nor bounds them, and an unpooled load."""

        def unguarded(solver):
            solver._pgs_solve_propagation_kernel = _get_pgs_solve_propagation_contact_kernel(
                solver._propagation_max_constraints,
                solver.model.device.arch,
                worlds_per_block=_PROPAGATION_WORLDS_PER_BLOCK,
            )

        with self.assertRaisesRegex(AssertionError, "before friction start"):
            _assert_cold_before_friction_start(self, _sweep_box(on_solver=unguarded))

        def unpooled(solver):
            # Cut each normal row's patch ring before the sweep, after the recorder has read the true ring.
            row_type = solver._propagation_row_type.numpy()
            row_parent = solver._propagation_row_parent.numpy()
            row_parent[row_type == PGS_CONSTRAINT_TYPE_CONTACT] = -1
            solver._propagation_row_parent.assign(row_parent)

        sweeps = _sweep_box(before_sweep=unpooled)
        _assert_within_the_pooled_load(self, sweeps)
        self.assertLessEqual(_own_load_ratio(sweeps), 1.0 + 1.0e-5)

    def test_rows_never_add_energy(self):
        """End a contact step with no more kinetic energy than the rows-off step, for an anisotropic inertia."""
        inertia = _ANISOTROPIC * 4.0e-5
        omega = (1.0, 0.0, -3.0)

        def energy(twist):
            return 0.5 * _MASS * float(twist[:3] @ twist[:3]) + 0.5 * float(twist[3:6] @ inertia @ twist[3:6])

        for rolling in (1.0, 1.0e-3, 1.0e-4):
            with self.subTest(rolling=rolling):
                kwargs = {"angular": omega, "inertia": inertia, "steps": 1, **_PROPAGATION}
                _, twist_free, _ = _simulate("sphere", 0.0, **kwargs)
                _, twist, _ = _simulate(
                    "sphere", 0.0, free_rigid_rolling_friction=rolling, free_rigid_torsional_friction=rolling, **kwargs
                )
                self.assertLessEqual(energy(twist), energy(twist_free) * (1.0 + 1.0e-4))

    def test_trajectory_matches_the_immediate_response(self):
        """Track the immediate response's free-sphere trajectory at every step with rolling and spin rows on.

        The bound is empirical for this fixture: the two routes round differently, so their twists drift apart.
        """
        motion = {"steps": 60, "linear": (0.0, -0.3, 0.0), "angular": (10.0, 0.0, 6.0)}
        pose_immediate, twist_immediate = _trajectory("sphere", 0.0, **motion, **_BOTH)
        pose, twist = _trajectory("sphere", 0.0, **motion, **_BOTH, **_PROPAGATION)
        _, twist_off = _trajectory("sphere", 0.0, **motion)
        np.testing.assert_allclose(twist, twist_immediate, rtol=0.0, atol=5.0e-5)
        np.testing.assert_allclose(pose[:, :3], pose_immediate[:, :3], rtol=0.0, atol=1.0e-6)
        # The rows change the trajectory far beyond that gap, so this is no silent drop.
        self.assertGreater(float(np.max(np.abs(twist_immediate[-1] - twist_off[-1]))), 1.0)

    def test_rows_start_cold_under_warm_start(self):
        """Carry the normal and sliding impulses but start the angular rows at zero, as the immediate route does."""
        for response, options in _RESPONSES.items():
            with self.subTest(response=response):
                solved, gathered = _warm_started_impulses(self, options, _ROUTE[response])
                self.assertTrue(np.all(solved[[0, 3, 4, 5]] != 0.0))
                self.assertGreater(gathered[0], 0.0)
                np.testing.assert_array_equal(gathered[3:6], 0.0)

    def test_free_joint_parent_wrench_balances_the_rolling_torque(self):
        """Keep a rolling free sphere's parent wrench at zero on the propagation route, rows asserted first."""
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            seen["path"] = int(solver._contact_path.numpy()[0])
            seen["types"] = solver._propagation_row_type.numpy()[0, slot + 3 : slot + 5].tolist()
            seen["rolling"] = float(np.linalg.norm(solver._propagation_impulses.numpy()[0, slot + 3 : slot + 5])) / _DT
            seen["parent"] = observables.body_parent_f.numpy()[1]

        _simulate(
            "sphere",
            0.0,
            steps=4,
            anchor_deg=45.0,
            parent_f=True,
            observe=observe,
            **_rows(rolling=0.002),
            **_ROLLING,
            **_PROPAGATION,
        )
        self.assertEqual(seen["path"], 2)
        self.assertEqual(seen["types"], [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * 2)
        torque = 0.002 * _MASS * _GRAVITY
        self.assertAlmostEqual(seen["rolling"], torque, delta=0.05 * torque)
        self.assertLess(float(np.linalg.norm(seen["parent"][3:])), 0.02 * torque)

    def test_composes_with_anchors_torsion_warm_start_and_velocity_iterations(self):
        """Keep the Coulomb stopping distance with each option that touches the propagation rows."""
        expected = _coulomb_stopping_distance(0.3, 0.004)
        for options in (
            {
                "friction_anchor_beta": 0.2,
                "torsion_radius": 0.01,
                "contact_torsion_device": True,
            },
            {"contact_warmstart": True, "contact_matching": "sticky"},
            {"velocity_iterations": 1},
        ):
            with self.subTest(**options):
                _, twist, travel = _simulate(
                    "sphere", 0.8, **_rows(rolling=0.004), **_ROLLING, **options, **_PROPAGATION
                )
                self.assertLess(np.linalg.norm(twist[3:6]), 1.0e-3)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_angular_rows_and_torsion_spares_share_a_world(self):
        """Give an articulated contact its torsion spare and a free-body contact its angular rows in one world."""
        expected = _coulomb_stopping_distance(0.3, 0.004)
        travel = _mixed_rollout(self, **_PROPAGATION)
        self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_repeated_and_captured_runs_are_bitwise_identical(self):
        """Match two eager runs and a CUDA-graph replay bit for bit, with several bodies."""
        kwargs = {
            "friction_anchor_beta": 0.2,
            "count": 3,
            **_rows(rolling=0.001, torsional=0.001),
            **_ROLLING,
            **_PROPAGATION,
        }
        first, _, _ = _simulate("sphere", 0.3, **kwargs)
        second, _, _ = _simulate("sphere", 0.3, **kwargs)
        captured, _, _ = _simulate("sphere", 0.3, graph=True, **kwargs)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, captured)


def _mixed_rollout(test, seconds=0.8, **solver_kwargs):
    """Roll a free sphere beside an articulated spinning top whose contact takes a torsion row; return the travel.

    Checks every step that the top's contact carries its torsion row and the sphere's contact its angular rows.
    """
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(builder)
    table = builder.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
    builder.add_shape_box(table, hx=2.0, hy=2.0, hz=0.05)
    sphere_inertia = wp.mat33(*(np.eye(3, dtype=np.float32) * 0.4 * _MASS * _RADIUS**2).ravel())
    sphere = builder.add_body(
        xform=wp.transform((0.0, 0.0, _RADIUS), wp.quat_identity()),
        mass=_MASS,
        inertia=sphere_inertia,
        lock_inertia=True,
    )
    builder.add_shape_sphere(sphere, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    top = builder.add_link(
        xform=wp.transform((0.5, 0.0, _RADIUS + 1.0e-3), wp.quat_identity()),
        mass=_MASS,
        inertia=sphere_inertia,
        lock_inertia=True,
    )
    top_shape = builder.add_shape_sphere(top, radius=_RADIUS, cfg=newton.ModelBuilder.ShapeConfig(density=0.0))
    joint = builder.add_joint_d6(
        -1,
        top,
        linear_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
        angular_axes=[newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Z)],
        parent_xform=wp.transform((0.5, 0.0, _RADIUS + 1.0e-3)),
    )
    builder.add_articulation([joint])
    model = builder.finalize()
    set_torsion_radius(model, 0.01, shapes=[top_shape])
    options = {
        "iterations": 32,
        "deterministic": _RUN_TO_RUN,
        "contact_torsion_device": True,
        "free_rigid_rolling_friction": 0.004,
        **solver_kwargs,
    }
    solver = SolverSteel(model, **options)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    qd = state_0.joint_qd.numpy()
    sphere_dof = int(model.joint_qd_start.numpy()[int(np.flatnonzero(model.joint_child.numpy() == sphere)[0])])
    qd[sphere_dof : sphere_dof + 3] = _ROLLING["linear"]
    qd[sphere_dof + 3 : sphere_dof + 6] = _ROLLING["angular"]
    top_dof = int(model.joint_qd_start.numpy()[joint])
    qd[top_dof + 1] = 6.0
    state_0.joint_qd.assign(qd)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    start = state_0.body_q.numpy()[sphere][:2].copy()
    shape_body = model.shape_body.numpy()
    seen = set()
    torsion_impulse = 0.0
    for _ in range(int(seconds / _DT)):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, _DT)
        state_0, state_1 = state_1, state_0
        count = int(contacts.rigid_contact_count.numpy()[0])
        slots = solver._contact_slot.numpy()[:count]
        types = solver._propagation_row_type.numpy()[0]
        for c, (slot, needed) in enumerate(zip(slots, solver._contact_slots_needed.numpy()[:count], strict=True)):
            bodies = {
                int(shape_body[contacts.rigid_contact_shape0.numpy()[c]]),
                int(shape_body[contacts.rigid_contact_shape1.numpy()[c]]),
            }
            if slot < 0:
                continue
            if top in bodies and needed == 4:
                test.assertEqual(types[slot + 3], PGS_CONSTRAINT_TYPE_TORSION)
                seen.add("torsion")
                torsion_impulse = max(torsion_impulse, abs(float(solver._propagation_impulses.numpy()[0, slot + 3])))
            elif sphere in bodies:
                test.assertEqual(int(needed), 5)
                test.assertEqual(types[slot + 3 : slot + 5].tolist(), [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * 2)
                seen.add("rolling")
    test.assertEqual(seen, {"torsion", "rolling"})
    test.assertGreater(torsion_impulse, 0.0)
    test.assertLess(abs(float(state_0.joint_qd.numpy()[top_dof + 1])), 6.0)
    test.assertTrue(np.all(np.isfinite(state_0.body_qd.numpy())))
    return float(np.linalg.norm(state_0.body_q.numpy()[sphere][:2] - start))


_COLORED = {"solve_mode": "colored", "articulated_contact_response": "propagation"}


def _simulate_colored(test, variant, *args, on_solver=None, **kwargs):
    """Run :func:`_simulate` on the colored response with ``variant``'s sweep, skipping an unsupported staging."""
    if variant == "staged" and not _colored_staging_supported(wp.get_device().arch, 1, 4):
        test.skipTest("shared-memory staging needs cp.async")

    def hook(solver):
        select_colored_variant(test, solver, variant)
        if on_solver is not None:
            on_solver(solver)

    with kernel_overrides(COLORED_VARIANTS[variant][0]):
        return _simulate(*args, on_solver=hook, **_COLORED, **kwargs)


def _pile(spins):
    """Return one world per entry of ``spins`` of three touching boxes, spinning at those rates, on a kinematic table."""
    scene = newton.ModelBuilder(up_axis=newton.Axis.Z)
    SolverSteel.register_custom_attributes(scene)
    for _ in spins:
        world = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverSteel.register_custom_attributes(world)
        table = world.add_body(xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), is_kinematic=True)
        world.add_shape_box(table, hx=0.5, hy=0.5, hz=0.05)
        for index in range(3):
            pose = wp.transform((0.0601 * index, 0.0, _RADIUS + 1.0e-4), wp.quat_identity())
            box = world.add_body(xform=pose, mass=_MASS)
            world.add_shape_box(box, hx=_RADIUS, hy=_RADIUS, hz=_RADIUS)
        scene.add_world(world)
    model = scene.finalize()
    qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    starts = model.joint_qd_start.numpy()
    joints_per_world = model.joint_count // len(spins)
    for joint in range(model.joint_count):
        world, index = divmod(joint, joints_per_world)
        if index > 0:
            qd[starts[joint] : starts[joint] + 6] = (0.0, 0.1 * index, 0.0, 0.0, 0.0, spins[world] * index)
    return model, qd


def _pile_rollout(spins, steps, graph_at=None, overrides=None, **solver_kwargs):
    """Step a pile from :func:`_pile` with every angular row on, optionally replaying a captured step from ``graph_at``."""
    model, qd = _pile(spins)
    options = {
        "iterations": 16,
        "deterministic": _RUN_TO_RUN,
        "friction_anchor_beta": 0.2,
        **_BOTH,
        **_COLORED,
        **solver_kwargs,
    }
    with kernel_overrides(overrides or {}):
        solver = SolverSteel(model, **options)
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(), model.state()
    state_in.joint_qd.assign(qd)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    control = model.control()

    def step():
        state_in.clear_forces()
        pipeline.collide(state_in, contacts)
        solver.step(state_in, state_out, control, contacts, _DT)
        wp.copy(state_in.body_q, state_out.body_q)
        wp.copy(state_in.body_qd, state_out.body_qd)
        wp.copy(state_in.joint_q, state_out.joint_q)
        wp.copy(state_in.joint_qd, state_out.joint_qd)

    history, graph = [], None
    for k in range(steps):
        if k == graph_at:
            with wp.ScopedCapture(device=model.device) as capture:
                step()
            graph = capture.graph
        if graph is not None:
            wp.capture_launch(graph)
        else:
            step()
        history.append(state_in.body_qd.numpy().copy())
    return np.array(history), solver


def _rows_off_colored_kernel(solver):
    """Rebuild ``solver``'s colored sweep without the angular rows, which end each unit at its sliding pair."""
    # The fused latency loop keeps the sweep it was built with.
    solver._latency_fused = False
    arch = solver.model.device.arch
    entries = solver._color_world_offsets.shape[0] // solver._world_count
    warp_kernel = solver._pgs_solve_propagation_colored_warp_kernel
    if warp_kernel is None:
        block_kernel = solver._pgs_solve_propagation_colored_block_kernel
        bodies = 385 if "_gb" in block_kernel.key else solver._max_propagation_bodies
        solver._pgs_solve_propagation_colored_block_kernel = _get_pgs_solve_propagation_colored_block_kernel(
            solver._propagation_max_constraints, entries, 64, bodies, arch
        )
        return
    solver._pgs_solve_propagation_colored_warp_kernel = _get_pgs_solve_propagation_colored_warp_kernel(
        solver._propagation_max_constraints,
        entries,
        solver._max_propagation_bodies,
        solver._colored_worlds_per_block,
        arch,
        prefetch=solver._colored_prefetch,
        packed="_pk1" in warp_kernel.key,
        straight_line=solver._colored_straight_line,
    )


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFrictionColored(unittest.TestCase):
    """The rows on the colored propagation response, solved inside their contact's colored unit."""

    def test_units_carry_the_angular_rows(self):
        """Lay out four-, five- and six-row units and send them past the straight-line kinds to the row loops."""
        for torsional, rolling, slots in ((0.001, 0.0, 4), (0.0, 0.002, 5), (0.001, 0.002, 6)):
            seen = {}

            def observe(solver, contacts, observables, seen=seen, slots=slots):
                count = int(contacts.rigid_contact_count.numpy()[0])
                seen["path"] = solver._contact_path.numpy()[:count].tolist()
                slot = int(solver._contact_slot.numpy()[0])
                seen["types"] = solver._propagation_row_type.numpy()[0, slot : slot + slots].tolist()
                units = int(solver._color_world_unit_cursor.numpy()[0])
                meta = solver._color_unit_meta.numpy().reshape(-1, PROPAGATION_UNIT_META)[:units]
                seen["rows"] = meta[:, 5 + PROPAGATION_UNIT_RING].tolist()
                seen["kinds"] = meta[:, PROPAGATION_UNIT_STD_WORD].tolist()

            with self.subTest(torsional=torsional, rolling=rolling):
                _simulate_colored(
                    self,
                    "packed",
                    "sphere",
                    0.0,
                    steps=2,
                    free_rigid_torsional_friction=torsional,
                    free_rigid_rolling_friction=rolling,
                    observe=observe,
                )
                self.assertEqual(seen["path"], [2])
                angular = [PGS_CONSTRAINT_TYPE_CONTACT_ROLLING] * (2 if rolling else 0)
                angular += [PGS_CONSTRAINT_TYPE_CONTACT_SPIN] if torsional else []
                self.assertEqual(seen["types"][3:], angular)
                self.assertEqual(seen["rows"], [slots])
                self.assertEqual(seen["kinds"], [0])

    def test_every_variant_tracks_plain_and_immediate(self):
        """Track the plain and immediate twists of a rolling, spinning sphere at every step on each colored sweep.

        Four-, five- and six-row units; the bounds are plain's empirical gap to immediate on this fixture.
        """
        rows = {"spin": (0.001, 0.0), "rolling": (0.0, 0.002), "both": (0.001, 0.002)}
        motion = {"steps": 60, "linear": (0.0, -0.3, 0.0), "angular": (10.0, 0.0, 6.0)}
        _, twist_off = _trajectory("sphere", 0.0, **motion)
        for label, (torsional, rolling) in rows.items():
            kwargs = {**motion, "free_rigid_torsional_friction": torsional, "free_rigid_rolling_friction": rolling}
            references = {
                "immediate": _trajectory("sphere", 0.0, **kwargs),
                "plain": _trajectory("sphere", 0.0, **kwargs, **_PROPAGATION),
            }
            effect = float(np.abs(references["immediate"][1][-1] - twist_off[-1]).max())
            for variant in COLORED_VARIANTS:
                with self.subTest(rows=label, variant=variant):
                    pose, twist = _trajectory(
                        "sphere",
                        0.0,
                        simulate=lambda *a, v=variant, **k: _simulate_colored(self, v, *a, **k),
                        **kwargs,
                    )
                    for name, (pose_ref, twist_ref) in references.items():
                        np.testing.assert_allclose(twist, twist_ref, rtol=0.0, atol=5.0e-5, err_msg=name)
                        np.testing.assert_allclose(pose[:, :3], pose_ref[:, :3], rtol=0.0, atol=1.0e-6, err_msg=name)
                    self.assertGreaterEqual(float(np.abs(twist[-1] - twist_off[-1]).max()), 0.5 * effect)

    def test_spin_is_relative_to_a_turning_support(self):
        """Spin a resting sphere up to a kinematic turntable's rate, as plain does."""
        kwargs = {
            "steps": 120,
            "support_angular": (0.0, 0.0, 2.0),
            "free_rigid_torsional_friction": 5.0e-4,
            "free_rigid_rolling_friction": 0.0,
        }
        _, plain = _trajectory("sphere", 0.0, **kwargs, **_PROPAGATION)
        self.assertGreater(float(plain[-1][5]), 1.0)
        for variant in ("packed", "reference", "block", "block global"):
            with self.subTest(variant=variant):
                _, twist = _trajectory(
                    "sphere", 0.0, simulate=lambda *a, v=variant, **k: _simulate_colored(self, v, *a, **k), **kwargs
                )
                np.testing.assert_allclose(twist, plain, rtol=0.0, atol=5.0e-5)

    def test_rows_stay_within_the_pooled_load_after_every_sweep(self):
        """Hold the rows at zero before friction starts and within the pooled patch load after, on each colored sweep."""
        for variant in COLORED_VARIANTS:
            with self.subTest(variant=variant):
                if variant == "staged" and not _colored_staging_supported(wp.get_device().arch, 1, 4):
                    continue
                with kernel_overrides(COLORED_VARIANTS[variant][0]):
                    sweeps = _sweep_box(
                        on_solver=lambda solver, v=variant: select_colored_variant(self, solver, v), response=_COLORED
                    )
                self.assertTrue(any(sweep.offset < sweep.friction_start for sweep in sweeps))
                _assert_cold_before_friction_start(self, sweeps)
                _assert_within_the_pooled_load(self, sweeps)
                self.assertGreater(_own_load_ratio(sweeps), 2.0)

    def test_sweeps_built_without_the_rows_leave_them_unsolved(self):
        """Leave every angular impulse at zero with colored sweeps built without the rows, which end units early."""
        for variant in ("packed", "reference", "row loop", "block", "block global"):
            with self.subTest(variant=variant):
                moved = {}
                for name, rows_off in (("rows", False), ("rows off", True)):

                    def hook(solver, v=variant, rows_off=rows_off):
                        select_colored_variant(self, solver, v)
                        if rows_off:
                            _rows_off_colored_kernel(solver)

                    with kernel_overrides(COLORED_VARIANTS[variant][0]):
                        sweeps = _sweep_box(on_solver=hook, response=_COLORED)
                    blocks = [
                        sweep.after[row : row + width] for sweep in sweeps for row, width in _angular_blocks(sweep)
                    ]
                    self.assertTrue(blocks)
                    moved[name] = any(np.any(block != 0.0) for block in blocks)
                self.assertEqual(moved, {"rows": True, "rows off": False})

    def test_rows_start_cold_under_warm_start(self):
        """Carry the normal and sliding impulses but start the angular rows at zero, as the other responses do."""
        solved, gathered = _warm_started_impulses(self, _COLORED, 2)
        self.assertTrue(np.all(solved[[0, 3, 4, 5]] != 0.0))
        self.assertGreater(gathered[0], 0.0)
        np.testing.assert_array_equal(gathered[3:6], 0.0)

    def test_angular_rows_and_torsion_spares_share_a_sleeping_world(self):
        """Give an articulated contact its torsion row and a free-body contact its angular rows, with sleeping on."""
        expected = _coulomb_stopping_distance(0.3, 0.004)
        for options in ({}, {"enable_sleeping": True, "friction_anchor_beta": 0.2}):
            with self.subTest(**options):
                travel = _mixed_rollout(self, **_COLORED, **options)
                self.assertAlmostEqual(travel, expected, delta=0.05 * expected)

    def test_free_joint_parent_wrench_balances_the_rolling_torque(self):
        """Keep a rolling free sphere's parent wrench at zero on the colored route."""
        seen = {}

        def observe(solver, contacts, observables):
            slot = int(solver._contact_slot.numpy()[0])
            seen["rolling"] = float(np.linalg.norm(solver._propagation_impulses.numpy()[0, slot + 3 : slot + 5])) / _DT
            seen["parent"] = observables.body_parent_f.numpy()[1]

        _simulate(
            "sphere",
            0.0,
            steps=4,
            anchor_deg=45.0,
            parent_f=True,
            observe=observe,
            **_rows(rolling=0.002),
            **_ROLLING,
            **_COLORED,
        )
        torque = 0.002 * _MASS * _GRAVITY
        self.assertAlmostEqual(seen["rolling"], torque, delta=0.05 * torque)
        self.assertLess(float(np.linalg.norm(seen["parent"][3:])), 0.02 * torque)

    def test_deterministic_runs_repeat_bitwise_and_ignore_world_order(self):
        """Repeat a three-world pile bitwise, and give each world the same twists when the worlds are permuted."""
        spins = (4.0, 1.0, 7.0)
        first, solver = _pile_rollout(spins, 40)
        # Box-box contacts give each world more units than bodies touching the table.
        self.assertGreater(int(solver._color_world_unit_cursor.numpy()[0]), 12)
        second, _ = _pile_rollout(spins, 40)
        np.testing.assert_array_equal(first, second)
        order = (2, 0, 1)
        permuted, _ = _pile_rollout(tuple(spins[w] for w in order), 40)
        bodies = first.shape[1] // len(spins)
        for slot, world in enumerate(order):
            np.testing.assert_array_equal(
                permuted[:, slot * bodies : (slot + 1) * bodies], first[:, world * bodies : (world + 1) * bodies]
            )
        # The rows act on this pile: switching them off changes the twists.
        off, _ = _pile_rollout(spins, 40, free_rigid_rolling_friction=0.0, free_rigid_torsional_friction=0.0)
        self.assertGreater(float(np.abs(off - first).max()), 1.0e-2)

    def test_serial_tail_solves_the_rows(self):
        """Solve the rows of units that overflow a two-color cap in the serial tail, as with the full cap.

        The row-loop sweeps visit the tail in the same order and arithmetic, so they match bitwise. The straight-line
        sweeps sum in a different order in the tail; they are compared over one step, since a pile amplifies that
        rounding over later steps.
        """
        for variant, steps in (("row loop", 20), ("packed", 1), ("reference", 1)):
            with self.subTest(variant=variant):
                overrides = COLORED_VARIANTS[variant][0]
                uncapped, _ = _pile_rollout((4.0, 1.0), steps, overrides=overrides)
                with mock.patch.object(solver_steel, "PROPAGATION_COLOR_TAIL", 2):
                    capped, solver = _pile_rollout((4.0, 1.0), steps, overrides=overrides)
                    entries = solver._color_world_offsets.shape[0] // solver._world_count
                    offsets = solver._color_world_offsets.numpy().reshape(solver._world_count, entries)
                self.assertTrue(np.all(offsets[:, -1] - offsets[:, -2] > 0), "no unit reached the serial tail")
                if steps > 1:
                    np.testing.assert_array_equal(capped, uncapped)
                else:
                    np.testing.assert_allclose(capped, uncapped, rtol=1e-4, atol=1e-6)

    def test_captured_steps_match_eager_steps(self):
        """Replay captured colored steps bit for bit against eager steps, on each warp sweep."""
        for variant in ("packed", "staged", "reference", "row loop"):
            with self.subTest(variant=variant):
                if variant == "staged" and not _colored_staging_supported(wp.get_device().arch, 2, 12):
                    continue
                overrides = COLORED_VARIANTS[variant][0]
                eager, _ = _pile_rollout((4.0, 1.0), 30, overrides=overrides)
                captured, _ = _pile_rollout((4.0, 1.0), 30, graph_at=3, overrides=overrides)
                np.testing.assert_array_equal(captured, eager)


class _Sweep(NamedTuple):
    offset: int
    friction_start: int
    before: np.ndarray
    after: np.ndarray
    row_type: np.ndarray
    row_parent: np.ndarray
    row_mu: np.ndarray


def _sweep_box(on_solver=None, before_sweep=None, response=None):
    """Record world 0's propagation rows around every sweep of a spinning box on a persistent patch.

    ``response`` holds the solver's response options, plain propagation by default.
    """
    sweeps = []

    def record(solver):
        if on_solver is not None:
            on_solver(solver)
        # Observe the per-pass launches; latency mode runs the loop as one kernel (TestSteelLatencyFused).
        solver._latency_fused = False
        solve, snapshot, propagate = (
            solver._launch_propagation_solve,
            solver._snapshot_propagation_cache_twists,
            solver._propagation_propagate_impulses,
        )
        sweep = {}

        # Each propagation iteration snapshots the cache twists right before its sweep and propagates right after.
        def launch(*args, friction_start_iteration=0, iteration_offset=0, **kwargs):
            sweep.update(offset=iteration_offset, friction_start=friction_start_iteration, active=True)
            try:
                solve(
                    *args,
                    friction_start_iteration=friction_start_iteration,
                    iteration_offset=iteration_offset,
                    **kwargs,
                )
            finally:
                sweep["active"] = False

        def before(*args, **kwargs):
            snapshot(*args, **kwargs)
            if sweep.get("active"):
                count = int(solver._propagation_constraint_count.numpy()[0])
                sweep["rows"] = [array.numpy()[0, :count].copy() for array in _row_arrays(solver, "propagation")]
                if before_sweep is not None:
                    before_sweep(solver)

        def after(*args, **kwargs):
            if sweep.get("active") and "rows" in sweep:
                rows = sweep.pop("rows")
                impulses = solver._propagation_impulses.numpy()[0, : rows[0].shape[0]].copy()
                sweeps.append(_Sweep(sweep["offset"], sweep["friction_start"], rows[3], impulses, *rows[:3]))
                sweep["offset"] += 1
            propagate(*args, **kwargs)

        solver._launch_propagation_solve = launch
        solver._snapshot_propagation_cache_twists = before
        solver._propagation_propagate_impulses = after

    _simulate(
        "box",
        0.0,
        steps=3,
        angular=(0.0, 0.0, 6.0),
        friction_anchor_beta=0.2,
        contact_friction_position_iterations=8,
        on_solver=record,
        **_BOTH,
        **(_PROPAGATION if response is None else response),
    )
    return sweeps


def _angular_blocks(sweep):
    """Yield each rolling pair's and spin row's first row and width."""
    for row in np.flatnonzero(sweep.row_type == PGS_CONSTRAINT_TYPE_CONTACT_SPIN):
        yield int(row), 1
    rolling = sweep.row_type == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
    for row in np.flatnonzero(rolling & ~np.roll(rolling, 1)):
        yield int(row), 2


def _projection_load(sweep, row):
    """Return the pooled patch normal load the sweep projects ``row`` with.

    Patch normals before ``row`` hold this sweep's values and those after it the previous sweep's.
    """
    normal = int(sweep.row_parent[row])
    load, patch_row = 0.0, normal
    while True:
        load += float(sweep.after[patch_row] if patch_row < row else sweep.before[patch_row])
        patch_row = int(sweep.row_parent[patch_row])
        if patch_row < 0 or patch_row == normal:
            return load


def _assert_cold_before_friction_start(test, sweeps):
    for sweep in sweeps:
        if sweep.offset < sweep.friction_start:
            for row, width in _angular_blocks(sweep):
                test.assertTrue(np.all(sweep.after[row : row + width] == 0.0), f"row {row} moved before friction start")


def _assert_within_the_pooled_load(test, sweeps):
    for sweep in sweeps:
        for row, width in _angular_blocks(sweep):
            impulse = float(np.linalg.norm(sweep.after[row : row + width]))
            bound = float(sweep.row_mu[row]) * _projection_load(sweep, row)
            test.assertLessEqual(impulse, bound * (1.0 + 1.0e-5) + 1.0e-12, f"row {row} exceeds the pooled load")


def _own_load_ratio(sweeps):
    """Return the largest angular impulse over its own anchor's normal-load bound."""
    ratio = 0.0
    for sweep in sweeps:
        for row, width in _angular_blocks(sweep):
            normal = int(sweep.row_parent[row])
            load = float(sweep.after[normal] if normal < row else sweep.before[normal])
            impulse = float(np.linalg.norm(sweep.after[row : row + width]))
            if load > 0.0:
                ratio = max(ratio, impulse / (float(sweep.row_mu[row]) * load))
    return ratio


def test_linear_row_builder_leaves_the_angular_rows(test, device):
    """Write only the normal and sliding rows of a six-row free-body contact; rows 3-5 belong to the angular builder."""
    sentinel = 123.0
    patches = FrictionPatches()
    patches.enabled = 0
    patches.weight = wp.zeros(0, dtype=float, device=device)
    patches.next_contact = wp.zeros(0, dtype=int, device=device)
    patches.point_a = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.point_b = wp.zeros(0, dtype=wp.vec3, device=device)
    patches.phi = wp.array([wp.vec2(0.2, 0.3)], dtype=wp.vec2, device=device)

    def ints(value, shape=(1,)):
        return wp.full(shape, value, dtype=int, device=device)

    def floats(value, shape=(1,), dtype=float):
        return wp.full(shape, value, dtype=dtype, device=device)

    outputs = [
        ints(int(sentinel), (1, 6)),
        ints(int(sentinel), (1, 6)),
        floats(sentinel, (1, 6, 6)),
        floats(sentinel, (1, 6, 6)),
        ints(int(sentinel), (1, 6)),
        ints(int(sentinel), (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
        floats(sentinel, (1, 6)),
    ]
    wp.launch(
        build_mf_contact_rows,
        dim=1,
        inputs=[
            ints(1),
            1,
            floats(0.0, dtype=wp.vec3),
            floats(0.0, dtype=wp.vec3),
            wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device),
            ints(-1),
            ints(-1),
            floats(0.0),
            floats(0.0),
            ints(0),
            ints(0),
            ints(1),
            ints(-1),
            ints(-1),
            ints(0),
            floats(0.0, dtype=wp.vec3),
            ints(-1),
            floats(0.0, dtype=wp.transform),
            floats(0.0, dtype=wp.spatial_vector),
            None,
            False,  # contact_surface_normal_velocity
            ints(0),
            0,
            floats(0.5),
            wp.full((1,), int(_SLIDING), dtype=wp.int32, device=device),
            ints(6),
            floats(0.0),
            patches,
            1.0,
            0,
            0,
            0.0,
            0,  # friction_combine
            0,  # restitution_combine
            None,  # recovery_phi
            floats(float("inf")),  # rigid_body_max_depenetration_velocity
        ],
        outputs=outputs,
        device=device,
    )
    row_type, row_phi = outputs[4].numpy()[0], outputs[7].numpy()[0]
    np.testing.assert_array_equal(
        row_type[:3], [PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]
    )
    np.testing.assert_allclose(row_phi[1:3], (0.2, 0.3), rtol=1.0e-6)
    for output in outputs:
        np.testing.assert_array_equal(output.numpy()[0, 3:], sentinel)


@wp.kernel(enable_backward=False)
def _pair_coefficients_kernel(
    modes: wp.array[wp.int32],
    mu_torsional: wp.array[float],
    mu_rolling: wp.array[float],
    shape_b: wp.array[int],
    out: wp.array[wp.vec2],
):
    i = wp.tid()
    torsional, rolling = free_rigid_angular_friction_coefficients(0, shape_b[i], modes, mu_torsional, mu_rolling)
    out[i] = wp.vec2(torsional, rolling)


def test_rolling_only_shape_takes_no_torsion_from_a_default_ground(test, device):
    """Give a rolling-only peg on a default ground rolling friction and no torsion, whatever the ground stores.

    Shape 0 is a default ground (SLIDING, the builder's default mu_torsional). Torsion needs one of the two shapes to
    enable it; the coefficient is then the larger of the two.
    """
    defaults = newton.ModelBuilder.ShapeConfig()
    ground = (int(_SLIDING), defaults.mu_torsional, defaults.mu_rolling)
    pegs = ((int(_ROLLING_ONLY), 0.0, 1.0e-3), (int(_ROLLING_MODE), 0.0, 1.0e-3), (int(_TORSIONAL), 2.0e-3, 1.0e-3))
    shapes = (ground, *pegs)
    out = wp.zeros(len(pegs), dtype=wp.vec2, device=device)
    wp.launch(
        _pair_coefficients_kernel,
        dim=len(pegs),
        inputs=[
            wp.array([s[0] for s in shapes], dtype=wp.int32, device=device),
            wp.array([s[1] for s in shapes], dtype=float, device=device),
            wp.array([s[2] for s in shapes], dtype=float, device=device),
            wp.array(np.arange(1, len(shapes)), dtype=int, device=device),
        ],
        outputs=[out],
        device=device,
    )
    expected = [
        (0.0, max(1.0e-3, defaults.mu_rolling)),
        (max(0.0, defaults.mu_torsional), max(1.0e-3, defaults.mu_rolling)),
        (max(2.0e-3, defaults.mu_torsional), 0.0),
    ]
    np.testing.assert_allclose(out.numpy(), expected, rtol=1.0e-6)


def test_parent_wrench_reads_only_the_contact_row_family(test, device):
    """Report each contact's angular torque from its own row family (dense, free-body or propagation), never from
    another family's rows."""
    spin = int(PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
    for path in (0, 1, 2):
        # The other families hold spin rows with a far larger impulse, which would dominate the wrench if read.
        families = [
            (
                wp.full((1, 4), spin, dtype=int, device=device),
                wp.full((1, 4), 0.5 if family == path else 100.0, dtype=wp.float32, device=device),
            )
            for family in range(3)
        ]
        dense, mf, propagation = families
        counts = wp.array([4], dtype=wp.int32, device=device)
        wrench = wp.zeros(1, dtype=wp.spatial_vector, device=device)
        wp.launch(
            accumulate_free_rigid_angular_wrenches_from_impulses,
            dim=1,
            inputs=[
                wp.array([1], dtype=wp.int32, device=device),
                1,
                wp.array([0], dtype=wp.int32, device=device),
                wp.array([0], dtype=wp.int32, device=device),
                wp.array([path], dtype=wp.int32, device=device),
                wp.array([4], dtype=wp.int32, device=device),
                wp.array([wp.vec3(0.0, 0.0, 1.0)], dtype=wp.vec3, device=device),
                wp.array([0], dtype=int, device=device),
                wp.array([-1], dtype=int, device=device),
                wp.array([0], dtype=int, device=device),
                counts,
                *mf,
                counts,
                *propagation,
                counts,
                *dense,
                2.0,
            ],
            outputs=[wrench, None],
            device=device,
        )
        np.testing.assert_allclose(
            wrench.numpy()[0], [0.0, 0.0, 0.0, 0.0, 0.0, -1.0], atol=1e-6, err_msg=f"path {path}"
        )


class TestFreeRigidAngularRowBuilder(unittest.TestCase):
    pass


add_function_test(
    TestFreeRigidAngularRowBuilder,
    "test_parent_wrench_reads_only_the_contact_row_family",
    test_parent_wrench_reads_only_the_contact_row_family,
    devices=get_test_devices(),
)


add_function_test(
    TestFreeRigidAngularRowBuilder,
    "test_linear_row_builder_leaves_the_angular_rows",
    test_linear_row_builder_leaves_the_angular_rows,
    devices=get_test_devices(),
)
add_function_test(
    TestFreeRigidAngularRowBuilder,
    "test_rolling_only_shape_takes_no_torsion_from_a_default_ground",
    test_rolling_only_shape_takes_no_torsion_from_a_default_ground,
    devices=get_test_devices(),
)


# Slots per contact of a free sphere on a sliding ground, by the sphere's MuJoCo condim.
_CONDIM_SLOTS = {1: 3, 3: 3, 4: 4, 6: 6}


def _first_contact_slots(builder: newton.ModelBuilder) -> tuple[int, bool]:
    """Step an imported scene once; return the first contact's row slots and whether the rows are on."""
    model = builder.finalize()
    solver = SolverSteel(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    state_0, state_1 = model.state(), model.state()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, model.control(), contacts, _DT)
    return int(solver._contact_slots_needed.numpy()[0]), solver._free_rigid_angular_rows


def _usd_sphere_on_ground():
    """A USD stage with a ground box and a free 3 cm sphere resting on it; returns the stage and the sphere prim."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.Scene.Define(stage, "/physicsScene")
    ground = UsdGeom.Cube.Define(stage, "/World/Ground")
    ground.AddTranslateOp().Set((0.0, 0.0, -1.0))
    UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
    body = UsdGeom.Xform.Define(stage, "/World/Ball")
    body.AddTranslateOp().Set((0.0, 0.0, 0.0299))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    sphere = UsdGeom.Sphere.Define(stage, "/World/Ball/Collider")
    sphere.GetRadiusAttr().Set(0.03)
    UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
    return stage, sphere.GetPrim()


@unittest.skipUnless(wp.is_cuda_available(), "Steel matrix-free requires CUDA")
class TestFreeRigidAngularFrictionImport(unittest.TestCase):
    def test_mjcf_condim_selects_the_rows(self):
        """Give an MJCF sphere the rows its condim selects, direct or inherited from a default."""
        cases = [(condim, False) for condim in _CONDIM_SLOTS] + [(6, True)]
        for condim, inherited in cases:
            with self.subTest(condim=condim, inherited=inherited):
                default = f'<default><geom condim="{condim}"/></default>' if inherited else ""
                geom = "" if inherited else f' condim="{condim}"'
                mjcf = (
                    f"<mujoco>{default}<worldbody>"
                    '<geom type="plane" size="1 1 0.1" condim="3"/>'
                    f'<body pos="0 0 0.0299"><freejoint/><geom type="sphere" size="0.03"{geom}/></body>'
                    "</worldbody></mujoco>"
                )
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_mjcf(mjcf)
                slots, rows = _first_contact_slots(builder)
                self.assertEqual(slots, _CONDIM_SLOTS[condim])
                self.assertEqual(rows, condim > 3)

    @requires("pxr.Usd")
    def test_usd_mjc_condim_selects_the_rows(self):
        """Give a USD sphere the rows its ``mjc:condim`` selects."""
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        for condim, expected in _CONDIM_SLOTS.items():
            with self.subTest(condim=condim):
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdPhysics.Scene.Define(stage, "/physicsScene")
                ground = UsdGeom.Cube.Define(stage, "/World/Ground")
                ground.AddTranslateOp().Set((0.0, 0.0, -1.0))
                UsdPhysics.CollisionAPI.Apply(ground.GetPrim())
                body = UsdGeom.Xform.Define(stage, "/World/Ball")
                body.AddTranslateOp().Set((0.0, 0.0, 0.0299))
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
                sphere = UsdGeom.Sphere.Define(stage, "/World/Ball/Collider")
                sphere.GetRadiusAttr().Set(0.03)
                UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
                sphere.GetPrim().CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(condim)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                builder.add_usd(stage, schema_resolvers=[SchemaResolverNewton(), SchemaResolverMjc()])
                slots, rows = _first_contact_slots(builder)
                self.assertEqual(slots, expected)
                self.assertEqual(rows, condim > 3)

    @requires("pxr.Usd")
    def test_usd_condim_keys_on_the_default_steel_import(self):
        """With Steel's attributes registered, read mjc:condim, else the deprecated newton:steel:condim, as the mode."""
        from pxr import Sdf

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        for keys, resolvers, expected, deprecated in (
            ({"newton:steel:condim": 6}, None, 6, True),
            ({"mjc:condim": 6}, None, 6, False),
            ({"newton:steel:condim": 6, "mjc:condim": 3}, None, 3, False),
            ({"mjc:condim": 6}, [SchemaResolverNewton(), SchemaResolverMjc()], 6, False),
        ):
            for condim in _CONDIM_SLOTS if len(keys) == 1 and "newton:steel:condim" in keys else (None,):
                authored = {name: condim or value for name, value in keys.items()}
                with self.subTest(keys=authored, resolvers=resolvers is not None):
                    stage, sphere = _usd_sphere_on_ground()
                    for name, value in authored.items():
                        sphere.CreateAttribute(name, Sdf.ValueTypeNames.Int).Set(value)
                    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                    SolverSteel.register_custom_attributes(builder)
                    options = {} if resolvers is None else {"schema_resolvers": resolvers}
                    with warnings.catch_warnings(record=True) as seen:
                        warnings.simplefilter("always")
                        builder.add_usd(stage, **options)
                    legacy = [w for w in seen if "newton:steel:condim" in str(w.message)]
                    self.assertEqual(bool(legacy), deprecated)
                    if legacy:
                        self.assertTrue(issubclass(legacy[0].category, newton.NewtonDeprecationWarning))
                    slots, rows = _first_contact_slots(builder)
                    want = condim or expected
                    self.assertEqual(slots, _CONDIM_SLOTS[want])
                    self.assertEqual(rows, want > 3)

    @requires("pxr.Usd")
    def test_usd_condim_without_a_default_value_reads_as_absent(self):
        """A time-sampled mjc:condim without a default value is absent; a static legacy key then selects the mode."""
        from pxr import Sdf, Usd

        from newton._src.usd.schemas import SchemaResolverMjc, SchemaResolverNewton  # noqa: PLC0415

        for legacy, resolvers in itertools.product((None, 6), (None, [SchemaResolverNewton(), SchemaResolverMjc()])):
            with self.subTest(legacy=legacy, resolvers=resolvers is not None):
                stage, sphere = _usd_sphere_on_ground()
                sphere.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(6, Usd.TimeCode(1))
                if legacy is not None:
                    sphere.CreateAttribute("newton:steel:condim", Sdf.ValueTypeNames.Int).Set(legacy)
                builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
                SolverSteel.register_custom_attributes(builder)
                options = {} if resolvers is None else {"schema_resolvers": resolvers}
                with warnings.catch_warnings(record=True) as seen:
                    warnings.simplefilter("always")
                    builder.add_usd(stage, **options)
                self.assertEqual(any("newton:steel:condim" in str(w.message) for w in seen), legacy is not None)
                modes = builder.finalize().shape_material_friction_mode.numpy()
                want = _SLIDING if legacy is None else _ROLLING_MODE
                self.assertEqual(int(modes.max()), int(want))

    @requires("pxr.Usd")
    def test_usd_legacy_steel_condim_needs_steel_registration(self):
        """Leave a MuJoCo-only import of a legacy newton:steel:condim asset at the default sliding mode."""
        from pxr import Sdf

        stage, sphere = _usd_sphere_on_ground()
        sphere.CreateAttribute("newton:steel:condim", Sdf.ValueTypeNames.Int).Set(6)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.add_usd(stage)
        model = builder.finalize()
        np.testing.assert_array_equal(model.shape_material_friction_mode.numpy(), int(newton.ShapeFrictionMode.SLIDING))


if __name__ == "__main__":
    unittest.main()
