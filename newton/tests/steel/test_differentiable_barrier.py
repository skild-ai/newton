# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.differentiable_barrier import BARRIER_DAMPED, VECTOR_ROWS, pgs_barrier_adjoint
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_TORSION,
)
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable import _CONTACT_OPTIONS, _build_box_chain_on_plane
from newton.tests.unittest_utils import add_function_test, get_test_devices

_FRICTION_OPTIONS = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}
_ROWS = 12
# These tests read state and control gradients only. The barrier adjoint gives no friction-coefficient gradient, so they
# say so (friction_gradients=False) instead of triggering the warning for models whose shape_material_mu requires grad,
# and check no model-array gradients (checked_parameters=()).
_STATE_GRADIENTS_ONLY = {
    "implicit": {"checked_parameters": ()},
    "barrier": {"checked_parameters": (), "friction_gradients": False},
}


class _Problem:
    """Dense rows of one or more worlds, solved and pulled back by the barrier kernel alone."""

    def __init__(self, device, worlds):
        self.device = device
        self.worlds = worlds
        self.count = np.array([len(w["type"]) for w in worlds], np.int32)
        shape = (len(worlds), _ROWS)
        self.type = np.zeros(shape, np.int32)
        self.parent = np.full(shape, -1, np.int32)
        self.mu = np.zeros(shape, np.float32)
        self.C = np.zeros((*shape, _ROWS), np.float32)
        self.rhs = np.zeros(shape, np.float32)
        self.phi = np.zeros(shape, np.float32)
        self.lam = np.zeros(shape, np.float32)
        self.pair = np.full(shape, -1, np.int32)
        for i, w in enumerate(worlds):
            m = len(w["type"])
            self.type[i, :m] = w["type"]
            self.parent[i, :m] = w["parent"]
            self.mu[i, :m] = w["mu"]
            self.C[i, :m, :m] = w["C"]
            self.rhs[i, :m] = w["rhs"]
            self.phi[i, :m] = w["phi"]
            self.lam[i, :m] = w["lam"]
            self.pair[i, :m] = w["pair"]
        self.ring = None

    def solve(
        self,
        rhs,
        C,
        phi,
        lam_bar,
        *,
        energy,
        smooth_gap=1,
        dt=0.01,
        iterations=40,
        lanes=32,
        diag=None,
        row_w=None,
        torsion_group=None,
        torsion_radius=None,
        lam=None,
    ):
        """Barrier impulses and the VJP (rhs_bar, C_bar, phi_bar, diag_bar) for cotangent ``lam_bar``."""
        device = self.device
        n = len(self.worlds)
        shape = self.rhs.shape
        regularize = int(row_w is not None)
        torsion = int(torsion_group is not None)
        diag = np.zeros(shape) if diag is None else diag
        row_w = np.ones(shape) if row_w is None else row_w
        torsion_group = np.full(shape, -1) if torsion_group is None else torsion_group
        torsion_radius = np.zeros(shape) if torsion_radius is None else torsion_radius
        lam = self.lam if lam is None else lam

        def array(x, dtype=wp.float32):
            return wp.array(np.ascontiguousarray(x), dtype=dtype, device=device)

        outputs = {
            "C_bar": wp.zeros((n, _ROWS, _ROWS), dtype=wp.float32, device=device),
            "rhs_bar": wp.zeros((n, _ROWS), dtype=wp.float32, device=device),
            "phi_bar": wp.zeros((n, _ROWS), dtype=wp.float32, device=device),
            "diag_bar": wp.zeros((n, _ROWS), dtype=wp.float32, device=device),
            "impulse": wp.zeros((n, _ROWS), dtype=wp.float32, device=device),
            "handled": wp.zeros(n, dtype=wp.int32, device=device),
            "residual": wp.zeros(n, dtype=wp.float32, device=device),
            "flags": wp.zeros(n, dtype=wp.int32, device=device),
            "status": wp.zeros(3, dtype=wp.int32, device=device),
        }
        lanes = lanes if wp.get_device(device).is_cuda else 1
        wp.launch(
            pgs_barrier_adjoint,
            dim=(n, lanes),
            block_dim=lanes,
            inputs=[
                array(self.count, wp.int32),
                array(self.type, wp.int32),
                array(self.parent, wp.int32),
                array(self.mu),
                array(C),
                array(rhs),
                array(rhs),
                array(phi),
                array(lam),
                array(lam_bar),
                array(self.pair, wp.int32),
                array(np.zeros_like(self.pair), wp.int32),
                array(diag),
                array(row_w),
                regularize,
                torsion,
                array(torsion_group, wp.int32),
                array(torsion_radius),
                1.0e-3,
                int(self.ring is not None),
                array(np.zeros_like(self.pair) if self.ring is None else self.ring, wp.int32),
                energy,
                0.2,
                1.0,
                dt,
                smooth_gap,
                iterations,
                1.0e-12,
                1.0e-4,
                lanes,
                -1,
                _ROWS,
                1,
                wp.zeros((n, _ROWS, _ROWS), dtype=wp.float64, device=device),
                wp.zeros((n, _ROWS, _ROWS), dtype=wp.float64, device=device),
                wp.zeros((n, VECTOR_ROWS, _ROWS), dtype=wp.float64, device=device),
                wp.zeros((n, _ROWS), dtype=wp.int32, device=device),
                wp.zeros((n, _ROWS), dtype=wp.int32, device=device),
                wp.zeros((n, _ROWS), dtype=wp.int32, device=device),
                # No sweep-conserved split (redundant_split="min_norm").
                *([None] * 7),
            ],
            outputs=list(outputs.values()),
            device=device,
        )
        return {key: value.numpy() for key, value in outputs.items()}


def _delassus(rng, rows, dofs):
    J = rng.normal(size=(rows, dofs))
    M = rng.normal(size=(dofs, dofs))
    M = M @ M.T + dofs * np.eye(dofs)
    return J @ np.linalg.solve(M, J.T)


def _worlds(rng):
    """Contact worlds in distinct regimes: sticking, sliding, a near miss, a shared pair with a limit row."""
    contact, friction, limit = (
        PGS_CONSTRAINT_TYPE_CONTACT,
        PGS_CONSTRAINT_TYPE_FRICTION,
        PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    )
    cone = [contact, friction, friction]
    worlds = []
    for regime in ("stick", "slide", "near_miss", "shared"):
        types = cone * 2 + ([limit] if regime == "shared" else [])
        m = len(types)
        C = _delassus(rng, m, m + 3)
        rhs = np.zeros(m)
        rhs[[0, 3]] = -0.5 if regime != "near_miss" else (0.3, -0.4)
        tangential = {"stick": 0.02, "slide": 2.0, "near_miss": 0.3, "shared": 0.5}[regime]
        rhs[[1, 2, 4, 5]] = tangential * rng.normal(size=4)
        lam = np.zeros(m)
        if regime == "shared":
            rhs[6] = -0.2
            lam[6] = 0.1
        worlds.append(
            {
                "type": types,
                "parent": [-1, 0, 0, -1, 3, 3] + ([-1] if m > 6 else []),
                "mu": [0.0, 0.6, 0.6, 0.0, 0.8, 0.8] + ([0.0] if m > 6 else []),
                "C": C,
                "rhs": rhs,
                "phi": np.where(np.array(types) == contact, 0.003 if regime == "near_miss" else -0.001, 0.0),
                "lam": lam,
                "pair": [0, 0, 0, 0 if regime == "shared" else 1, 1, 1] + ([-1] if m > 6 else []),
            }
        )
    return worlds


def test_barrier_vjp_matches_finite_differences(test, device):
    """The VJP of the barrier solution against central differences of the barrier problem itself."""
    _check_vjp_matches_finite_differences(test, device, pooled=False)


def test_barrier_patch_ring_vjp_matches_finite_differences(test, device):
    """Friction patches: both cones' radius is mu times the pooled load of the two normal rows."""
    _check_vjp_matches_finite_differences(test, device, pooled=True)


def _check_vjp_matches_finite_differences(test, device, pooled):
    rng = np.random.default_rng(11)
    problem = _Problem(device, _worlds(rng))
    if pooled:
        # Each normal row is labelled with the lowest normal row of its region; here one region per world.
        problem.ring = np.zeros_like(problem.pair)
    lam_bar = rng.normal(size=problem.rhs.shape).astype(np.float32)
    energy = 1.0e-3
    base = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy)
    np.testing.assert_array_equal(base["handled"], 1)
    test.assertTrue(np.all(base["residual"] < 1.0e-6), base["residual"])
    test.assertEqual(int(base["status"][1]), 0)
    # Four warps per world solve the same system.
    wide = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=energy, lanes=128)
    for key in ("impulse", "rhs_bar", "C_bar", "phi_bar"):
        np.testing.assert_allclose(wide[key], base[key], rtol=1.0e-5, atol=1.0e-7)
    # The limit row is held at zero velocity: its barrier impulse solves the equality, the contacts stay interior.
    for world in range(len(problem.worlds)):
        for a in (0, 3):
            test.assertGreater(base["impulse"][world, a], 0.0)
    hard_slope = np.where(problem.phi <= 0.0, 0.2, 1.0) / 0.01
    hard_slope = np.where(problem.type == PGS_CONSTRAINT_TYPE_CONTACT, hard_slope, 0.0)
    for trial in range(3):
        # The pooled cones couple the shared world's limit row strongly; smaller steps keep it in the linear range.
        step = 1.0e-4 if pooled else 1.0e-3
        drhs = rng.normal(size=problem.rhs.shape) * step
        dC = rng.normal(size=problem.C.shape) * step
        contact = problem.type == PGS_CONSTRAINT_TYPE_CONTACT
        dphi = rng.normal(size=problem.phi.shape) * 1.0e-5 * contact
        zero_rhs, zero_C = np.zeros_like(drhs), np.zeros_like(dC)
        for name, (delta_rhs, delta_C, delta_phi), predicted in (
            ("rhs", (drhs, zero_C, 0.0 * dphi), (base["rhs_bar"] * drhs).sum(1)),
            ("C", (zero_rhs, dC, 0.0 * dphi), (base["C_bar"] * dC).sum((1, 2))),
            (
                "phi",
                (hard_slope * dphi, zero_C, dphi),
                ((base["rhs_bar"] * hard_slope + base["phi_bar"]) * dphi).sum(1),
            ),
        ):
            plus, minus = (
                problem.solve(
                    problem.rhs + sign * delta_rhs,
                    problem.C + sign * delta_C,
                    problem.phi + sign * delta_phi,
                    lam_bar,
                    energy=energy,
                )["impulse"]
                for sign in (1.0, -1.0)
            )
            fd = ((plus - minus) * lam_bar).sum(1) / 2.0
            with test.subTest(trial=trial, input=name):
                np.testing.assert_allclose(predicted, fd, rtol=5.0e-3, atol=1.0e-3 * np.abs(fd).max())


def test_barrier_scalar_root_and_slope(test, device):
    """A frictionless witness solves n (b + w n) = e and dn/db = -n / (b + 2 w n), at either sign of b."""
    for bn in (-0.3, 0.05, 2.0):
        world = {
            "type": [PGS_CONSTRAINT_TYPE_CONTACT],
            "parent": [-1],
            "mu": [0.0],
            "C": np.array([[0.7]]),
            "rhs": np.array([bn]),
            "phi": np.array([0.0]),
            "lam": np.array([0.0]),
            "pair": [0],
        }
        problem = _Problem(device, [world])
        lam_bar = np.zeros(problem.rhs.shape, np.float32)
        lam_bar[0, 0] = 1.0
        result = problem.solve(problem.rhs, problem.C, problem.phi, lam_bar, energy=1.0e-4, smooth_gap=0)
        n = result["impulse"][0, 0]
        root = (-bn + np.sqrt(bn * bn + 4.0 * 0.7 * 1.0e-4)) / (2.0 * 0.7)
        with test.subTest(b=bn):
            np.testing.assert_allclose(n, root, rtol=1.0e-5)
            np.testing.assert_allclose(result["rhs_bar"][0, 0], -root / (bn + 2.0 * 0.7 * root), rtol=1.0e-4)


def _slider(device, *, gap, mu=0.5, z=0.098):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, restitution=0.0, gap=gap, density=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link_x = builder.add_link(mass=1.0, inertia=inertia)
    link_y = builder.add_link(mass=0.5, inertia=inertia)
    link_z = builder.add_link(mass=0.3, inertia=inertia, xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity()))
    builder.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
    joints = [
        builder.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_prismatic(
            link_y, link_z, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, z), wp.quat_identity())
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


def _one_step_jacobian(model, adjoint, *, joint_q, joint_qd, joint_f, seed_qd, dt=0.01, energy=1.0e-5, **options):
    """Gradients of ``seed_qd . qd_1`` with respect to the initial state and joint force of one step."""
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    solver = SolverSteel(
        model,
        differentiable=True,
        iterations=64,
        differentiable_options=steel.DifferentiableOptions(
            forward="mirrored",
            pgs_adjoint=adjoint,
            barrier_energy=energy,
            world_diagnostics=True,
            **_STATE_GRADIENTS_ONLY[adjoint],
        ),
        **{**_FRICTION_OPTIONS, **options},
    )
    states = [model.state(requires_grad=True) for _ in range(2)]
    states[0].joint_q.assign(np.asarray(joint_q, np.float32))
    states[0].joint_qd.assign(np.asarray(joint_qd, np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.asarray(joint_f, np.float32))
    contacts = pipeline.contacts()
    pipeline.collide(states[0], contacts)
    tape = wp.Tape()
    with tape:
        solver.step(states[0], states[1], control, contacts, dt)
    seed = wp.array(np.asarray(seed_qd, np.float32), device=model.device)
    tape.backward(grads={states[1].joint_qd: seed})
    return {
        "qd": states[1].joint_qd.numpy().copy(),
        "joint_q": states[0].joint_q.grad.numpy().copy(),
        "joint_qd": states[0].joint_qd.grad.numpy().copy(),
        "joint_f": control.joint_f.grad.numpy().copy(),
        "solver": solver,
        "state": states[1],
    }


def test_barrier_near_miss_gradient(test, device):
    """A sphere 2 cm above the plane inside the contact gap: no hard impulse, but a barrier slope in the height."""
    model = _slider(device, gap=0.05)
    kwargs = {"joint_q": [0.0, 0.0, 0.02], "joint_qd": [0.0, 0.0, -0.5], "joint_f": [0.0, 0.0, 0.0]}
    seed = [0.0, 0.0, 1.0]
    hard = _one_step_jacobian(model, "implicit", seed_qd=seed, **kwargs)
    barrier = _one_step_jacobian(model, "barrier", seed_qd=seed, energy=1.0e-3, **kwargs)
    np.testing.assert_array_equal(hard["qd"], barrier["qd"])
    test.assertEqual(hard["joint_q"][2], 0.0)
    # Closer means a larger barrier impulse: raising the sphere lowers its upward velocity change.
    test.assertLess(barrier["joint_q"][2], 0.0)
    # Scalar check of the normal row: v_z = v_free + w n with n (b + w n) = e and the softplus gap slope.
    contacts = barrier["solver"]._differentiable_step.buffers(barrier["state"]).contacts
    w = float(contacts.C.numpy()[0, 0, 0])
    rhs = float(contacts.rhs.numpy()[0, 0])
    phi = float(contacts.phi.numpy()[0, 0])
    dt, e = 0.01, 1.0e-3
    width = dt * np.sqrt(w * e)
    t = phi / width
    soft = max(phi, 0.0) + width * (np.log1p(np.exp(-abs(t))) - np.log(2.0))
    b = rhs - phi / dt + (0.2 * phi + 0.8 * soft) / dt
    n = (-b + np.sqrt(b * b + 4.0 * w * e)) / (2.0 * w)
    slope = (0.2 + 0.8 / (1.0 + np.exp(-t))) / dt
    expected = w * (-n / (b + 2.0 * w * n)) * slope
    np.testing.assert_allclose(barrier["joint_q"][2], expected, rtol=1.0e-3)


def test_barrier_stick_slip_is_smooth(test, device):
    """d qd_x / d f_x of a pushed sphere across the stick/slip threshold: a step for hard rows, a ramp for the barrier."""
    model = _slider(device, gap=0.01)
    dt = 0.01
    total_mass = 1.8
    threshold = 0.5 * 0.3 * 9.81
    pushes = np.linspace(0.2, 1.8, 33) * threshold
    curves = {"implicit": [], "barrier": []}
    for adjoint, curve in curves.items():
        for push in pushes:
            result = _one_step_jacobian(
                model,
                adjoint,
                joint_q=[0.0, 0.0, 0.002],
                joint_qd=[0.0, 0.0, 0.0],
                joint_f=[push, 0.0, 0.0],
                seed_qd=[1.0, 0.0, 0.0],
                dt=dt,
                energy=1.0e-6,
            )
            curve.append(result["joint_f"][0] * total_mass / dt)
    hard, barrier = np.array(curves["implicit"]), np.array(curves["barrier"])
    test.assertTrue(np.all(np.isfinite(barrier)))
    # Hard rows: zero while sticking, the free slope 1 after slip, a jump in between.
    test.assertGreater(np.abs(np.diff(hard)).max(), 0.8)
    test.assertAlmostEqual(barrier[0], hard[0], delta=0.05)
    test.assertAlmostEqual(barrier[-1], hard[-1], delta=0.05)
    test.assertTrue(np.all(np.diff(barrier) > 0.0))
    test.assertLess(np.abs(np.diff(barrier)).max(), 0.2)


def test_barrier_redundant_supports_stay_finite(test, device):
    """Two hinged boxes on eight corners: rank-deficient rows stay finite for both barrier and QR-implicit adjoints."""
    model = _build_box_chain_on_plane(device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    rng = np.random.default_rng(5)
    q0 = model.joint_q.numpy().copy()
    results = {}
    for adjoint, regularization in (("implicit", 0.0), ("barrier", 0.0)):
        solver = SolverSteel(
            model,
            differentiable=True,
            iterations=24,
            differentiable_options=steel.DifferentiableOptions(
                forward="mirrored",
                pgs_adjoint=adjoint,
                implicit_regularization=regularization,
                world_diagnostics=True,
                **_STATE_GRADIENTS_ONLY[adjoint],
            ),
            **_FRICTION_OPTIONS,
        )
        states = [model.state(requires_grad=True) for _ in range(9)]
        states[0].joint_q.assign(q0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        contacts = pipeline.contacts()
        tape = wp.Tape()
        for k in range(8):
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, 1.0 / 120.0)
        seed = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
        tape.backward(grads={states[-1].joint_qd: seed})
        results[adjoint] = (states[0].joint_qd.grad.numpy().copy(), solver)
    hard_grad, hard_solver = results["implicit"]
    barrier_grad, barrier_solver = results["barrier"]
    test.assertTrue(np.all(np.isfinite(hard_grad)))
    test.assertEqual(int(hard_solver._differentiable_step.implicit_status.numpy()[1]), 0)
    test.assertTrue(np.all(np.isfinite(barrier_grad)))
    test.assertLess(np.abs(barrier_grad).max(), 1.0e3)
    test.assertEqual(int(barrier_solver._differentiable_step.barrier_status.numpy()[2]), 0)


def test_barrier_symmetric_torsion_grasp_matches_finite_differences(test, device):
    """Two sticking spin rows of a symmetric grasp act on one body with opposite Jacobians: the solve converges
    undamped and its VJP matches differences of the barrier problem; inconsistent rows stay flagged."""
    contact, friction, torsion = PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_TORSION
    rng = np.random.default_rng(3)
    dofs = 9
    J = rng.normal(size=(8, dofs))
    J[7] = -J[6]
    M = rng.normal(size=(dofs, dofs))
    M = M @ M.T + dofs * np.eye(dofs)
    M_inv = np.linalg.inv(M)
    C = J @ M_inv @ J.T
    bias = np.array([-0.5, 0.0, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0])
    velocity = 0.02 * rng.normal(size=dofs)
    world = {
        "type": [contact, friction, friction, contact, friction, friction, torsion, torsion],
        "parent": [-1, 0, 0, -1, 3, 3, 0, 3],
        "mu": [0.0, 0.8, 0.8, 0.0, 0.8, 0.8, 0.8, 0.8],
        "C": C,
        "rhs": J @ velocity + bias,
        "phi": [-0.001, 0.0, 0.0, -0.001, 0.0, 0.0, 0.0, 0.0],
        "lam": [0.3, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0],
        "pair": [0, 0, 0, 1, 1, 1, -1, -1],
    }
    problem = _Problem(device, [world])
    groups = np.full(problem.rhs.shape, -1)
    groups[0, [0, 3]] = (6, 7)
    radius = np.zeros(problem.rhs.shape)
    radius[0, 6:8] = 0.01
    # Cotangents and velocity changes through the rows' Jacobian keep both in the consistent subspace.
    lam_bar = np.zeros(problem.rhs.shape, np.float32)
    lam_bar[0, :8] = J @ rng.normal(size=dofs)
    energy = 1.0e-3

    def solve(rhs):
        return problem.solve(
            rhs, problem.C, problem.phi, lam_bar, energy=energy, torsion_group=groups, torsion_radius=radius
        )

    base = solve(problem.rhs)
    np.testing.assert_array_equal(base["handled"], 1)
    np.testing.assert_array_equal(base["flags"], 0)
    test.assertEqual(int(base["status"][1]), 0)
    test.assertLess(float(base["residual"][0]), 1.0e-6)
    for trial in range(3):
        drhs = np.zeros(problem.rhs.shape)
        drhs[0, :8] = J @ (1.0e-3 * rng.normal(size=dofs))
        plus, minus = (solve(problem.rhs + sign * drhs)["impulse"] for sign in (1.0, -1.0))
        fd = float(((plus - minus) * lam_bar).sum()) / 2.0
        predicted = float((base["rhs_bar"] * drhs).sum())
        with test.subTest(trial=trial):
            np.testing.assert_allclose(predicted, fd, rtol=5.0e-3, atol=1.0e-6)
    # Varying J and M together keeps the rows opposed: C_bar and rhs_bar predict the change of the solve.
    for trial in range(2):
        dJ = rng.normal(size=J.shape)
        dJ[7] = -dJ[6]
        dM = rng.normal(size=M.shape)
        dM = dM + dM.T
        h = 5.0e-4
        sides = []
        for sign in (1.0, -1.0):
            Jh = J + sign * h * dJ
            Ch = np.zeros(problem.C.shape, np.float32)
            Ch[0, :8, :8] = Jh @ np.linalg.inv(M + sign * h * dM) @ Jh.T
            rhs_h = np.zeros(problem.rhs.shape, np.float32)
            rhs_h[0, :8] = Jh @ velocity + bias
            sides.append(
                problem.solve(
                    rhs_h, Ch, problem.phi, lam_bar, energy=energy, torsion_group=groups, torsion_radius=radius
                )
            )
        for side in sides:
            np.testing.assert_array_equal(side["flags"], 0)
        fd = float(((sides[0]["impulse"] - sides[1]["impulse"]) * lam_bar).sum()) / (2.0 * h)
        dC = J @ M_inv @ dJ.T + dJ @ M_inv @ J.T - J @ M_inv @ dM @ M_inv @ J.T
        predicted = float((base["C_bar"][0, :8, :8] * dC).sum() + (base["rhs_bar"][0, :8] * (dJ @ velocity)).sum())
        with test.subTest(variation=trial):
            np.testing.assert_allclose(predicted, fd, rtol=1.0e-2, atol=1.0e-3)
    inconsistent = problem.rhs.copy()
    inconsistent[0, 7] += 1.0e-3
    np.testing.assert_array_equal(solve(inconsistent)["flags"] & BARRIER_DAMPED, BARRIER_DAMPED)


def test_barrier_redundant_held_rows_pin_deterministically(test, device):
    """Repeated, opposed and distinct sticking spin rows across worlds: the later copies carry no impulse, the solve
    converges undamped, and repeated launches agree bitwise."""
    contact, friction, torsion = PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_TORSION
    rng = np.random.default_rng(5)
    dofs = 12
    # Spin rows 9, 10, 11 per world: opposed then distinct, an opposed and repeated chain, and a repeat then distinct.
    layouts = (((10, 9, -1.0),), ((10, 9, -1.0), (11, 9, 1.0)), ((10, 9, 1.0),))
    worlds, pinned = [], []
    for layout in layouts * 3:
        J = rng.normal(size=(12, dofs))
        for row, source, sign in layout:
            J[row] = sign * J[source]
        M = rng.normal(size=(dofs, dofs))
        M = M @ M.T + dofs * np.eye(dofs)
        worlds.append(
            {
                "type": [contact, friction, friction] * 3 + [torsion] * 3,
                "parent": [-1, 0, 0, -1, 3, 3, -1, 6, 6, 0, 3, 6],
                "mu": [0.0, 0.8, 0.8] * 3 + [0.8] * 3,
                "C": J @ np.linalg.inv(M) @ J.T,
                "rhs": J @ (0.02 * rng.normal(size=dofs)) + np.array([-0.5, 0.0, 0.0] * 3 + [0.0] * 3),
                "phi": [-0.001, 0.0, 0.0] * 3 + [0.0] * 3,
                "lam": [0.3, 0.0, 0.0] * 3 + [0.0] * 3,
                "pair": [0, 0, 0, 1, 1, 1, 2, 2, 2, -1, -1, -1],
            }
        )
        pinned.append([row for row, _, _ in layout])
    problem = _Problem(device, worlds)
    groups = np.full(problem.rhs.shape, -1)
    groups[:, [0, 3, 6]] = (9, 10, 11)
    radius = np.zeros(problem.rhs.shape)
    radius[:, 9:12] = 0.01
    lam_bar = rng.normal(size=problem.rhs.shape).astype(np.float32)
    for lanes in (32, 128):
        runs = [
            problem.solve(
                problem.rhs,
                problem.C,
                problem.phi,
                lam_bar,
                energy=1.0e-3,
                lanes=lanes,
                torsion_group=groups,
                torsion_radius=radius,
            )
            for _ in range(5)
        ]
        with test.subTest(lanes=lanes):
            np.testing.assert_array_equal(runs[0]["handled"], 1)
            np.testing.assert_array_equal(runs[0]["flags"], 0)
            for w, rows in enumerate(pinned):
                np.testing.assert_array_equal(runs[0]["impulse"][w, rows], 0.0)
                test.assertNotEqual(float(runs[0]["impulse"][w, 9]), 0.0)
            for run in runs[1:]:
                for key in ("impulse", "rhs_bar", "C_bar", "phi_bar"):
                    np.testing.assert_array_equal(run[key], runs[0][key])


def test_barrier_forward_is_bitwise_hard(test, device):
    """The barrier backward leaves the forward untouched: taped and untaped, every step equals the implicit mode."""
    model = _build_box_chain_on_plane(device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=32)
    rng = np.random.default_rng(2)
    qd0 = (rng.normal(size=model.joint_dof_count) * 0.3).astype(np.float32)
    trajectories = {}
    for adjoint, taped in (("implicit", True), ("barrier", True), ("barrier", False)):
        solver = SolverSteel(
            model,
            differentiable=True,
            iterations=12,
            differentiable_options=steel.DifferentiableOptions(
                forward="mirrored", pgs_adjoint=adjoint, **_STATE_GRADIENTS_ONLY[adjoint]
            ),
            **_FRICTION_OPTIONS,
        )
        states = [model.state(requires_grad=True) for _ in range(13)]
        states[0].joint_qd.assign(qd0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        contacts = pipeline.contacts()
        tape = wp.Tape()
        for k in range(12):
            pipeline.collide(states[k], contacts)
            if taped:
                with tape:
                    solver.step(states[k], states[k + 1], control, contacts, 1.0 / 120.0)
            else:
                solver.step(states[k], states[k + 1], control, contacts, 1.0 / 120.0)
        if taped:
            tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
        trajectories[(adjoint, taped)] = [np.concatenate((s.joint_q.numpy(), s.joint_qd.numpy())) for s in states]
    reference = trajectories[("implicit", True)]
    for key, trajectory in trajectories.items():
        for k, (a, b) in enumerate(zip(reference, trajectory, strict=True)):
            with test.subTest(run=key, step=k):
                np.testing.assert_array_equal(a, b)


def test_barrier_smooth_gap_width_gradient(test, device):
    """The softplus width dt sqrt(C_ii e) is differentiated in the normal row's mobility."""
    world = {
        "type": [PGS_CONSTRAINT_TYPE_CONTACT],
        "parent": [-1],
        "mu": [0.0],
        "C": np.array([[0.7]]),
        "rhs": np.array([0.05]),
        "phi": np.array([5.0e-4]),
        "lam": np.array([0.0]),
        "pair": [0],
    }
    problem = _Problem(device, [world])
    seed = np.ones_like(problem.rhs)
    for smooth_gap in (0, 1):
        adjoint = problem.solve(problem.rhs, problem.C, problem.phi, seed, energy=1.0e-3, smooth_gap=smooth_gap)
        eps = 1.0e-4
        plus, minus = (problem.C.copy() for _ in range(2))
        plus[0, 0, 0] += eps
        minus[0, 0, 0] -= eps
        impulses = [
            problem.solve(problem.rhs, C, problem.phi, seed, energy=1.0e-3, smooth_gap=smooth_gap)["impulse"][0, 0]
            for C in (plus, minus)
        ]
        fd = (impulses[0] - impulses[1]) / (2.0 * eps)
        with test.subTest(smooth_gap=smooth_gap):
            test.assertAlmostEqual(float(adjoint["C_bar"][0, 0, 0]), float(fd), delta=1.0e-2 * abs(fd))


def test_barrier_options(test, device):
    with test.assertRaisesRegex(ValueError, "barrier_energy"):
        steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="barrier", barrier_energy=0.0)
    with test.assertRaisesRegex(ValueError, "barrier_max_rows"):
        steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="barrier", barrier_max_rows=-1)
    for residual in (float("nan"), float("inf"), -1.0):
        with test.subTest(barrier_damped_residual=residual), test.assertRaisesRegex(ValueError, "barrier_damped"):
            steel.DifferentiableOptions(forward="mirrored", pgs_adjoint="barrier", barrier_damped_residual=residual)
    # Worlds with drive rows take the implicit adjoint (test_differentiable_drive_rows checks the gradients).
    model = _build_box_chain_on_plane(device)
    SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(
            forward="mirrored", pgs_adjoint="barrier", **_STATE_GRADIENTS_ONLY["barrier"]
        ),
        drive_mode="rows",
    )


class TestDifferentiableBarrier(unittest.TestCase):
    pass


devices = get_test_devices()
for _test in (
    test_barrier_vjp_matches_finite_differences,
    test_barrier_patch_ring_vjp_matches_finite_differences,
    test_barrier_scalar_root_and_slope,
    test_barrier_smooth_gap_width_gradient,
    test_barrier_near_miss_gradient,
    test_barrier_stick_slip_is_smooth,
    test_barrier_redundant_supports_stay_finite,
    test_barrier_symmetric_torsion_grasp_matches_finite_differences,
    test_barrier_redundant_held_rows_pin_deterministically,
    test_barrier_forward_is_bitwise_hard,
    test_barrier_options,
):
    add_function_test(TestDifferentiableBarrier, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
