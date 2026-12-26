# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Synthetic response providers for generalized velocities."""

import inspect
import unittest
from types import SimpleNamespace

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.provider_response import ProviderPropagation
from newton.solvers import SolverSteel
from newton.tests.steel.test_articulation import _build_planar_linkage, _closure_frames, _closure_metrics


class _Impulse:
    def __init__(self, model):
        impulse = np.zeros(model.joint_dof_count, dtype=np.float32)
        impulse[0] = 0.25
        self.velocity = wp.array(impulse, device=model.device)
        self.result = wp.empty_like(self.velocity)
        self.calls = []

    def prepare(self, solver, state, augmented, control, contacts, dt):
        self.calls.append("prepare")
        wp.copy(solver._v_hat, self.velocity)

    def finish(self, solver, state, augmented, control, contacts, dt):
        self.calls.append("finish")
        wp.copy(self.result, solver._v_out)


class _AddedInertia:
    """Add a diagonal inertia to the tree DOFs, as the same joint armature would."""

    def __init__(self, armature):
        self.armature = np.diag(armature)

    def prepare(self, solver, state, *args):
        ((n, factor),) = solver._L_by_size.items()
        L = np.tril(factor.numpy()[0].astype(np.float64))
        H = L @ L.T
        # The loop joint's DOFs trail the tree's and have no rows in the factor.
        velocity = solver._v_hat.numpy()
        start = state.joint_qd.numpy()[:n]
        velocity[:n] = start + np.linalg.solve(H + self.armature, H @ (velocity[:n] - start))
        solver._v_hat.assign(velocity)
        factor.assign(np.linalg.cholesky(H + self.armature)[None].astype(np.float32))

    def finish(self, *args):
        pass


class TestResponseProvider(unittest.TestCase):
    def test_free_and_slider(self):
        self.assertNotIn("_response_provider", inspect.signature(SolverSteel.__init__).parameters)
        self.assertNotIn("response_provider", inspect.signature(SolverSteel.__init__).parameters)
        for slider in (False, True):
            with self.subTest(slider=slider):
                builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                if slider:
                    body = builder.add_link()
                    joint = builder.add_joint_prismatic(parent=-1, child=body, axis=newton.Axis.X)
                    builder.add_articulation([joint])
                else:
                    body = builder.add_body()
                builder.add_shape_sphere(body, radius=0.1)
                model = builder.finalize(device=wp.get_device())
                provider = _Impulse(model)
                with kernel_overrides({"response_provider": provider}):
                    solver = SolverSteel(model)
                state, out = model.state(), model.state()
                solver.step(state, out, None, None, 0.01)
                self.assertEqual(provider.calls, ["prepare", "finish"])
                np.testing.assert_allclose(provider.result.numpy(), provider.velocity.numpy(), atol=1e-6)
                np.testing.assert_allclose(out.joint_qd.numpy(), provider.result.numpy(), atol=1e-6)
                self.assertAlmostEqual(float(out.joint_q.numpy()[0]), 0.0025, places=6)
                with self.assertRaises(AttributeError):
                    solver._response_provider = None
                solver = SolverSteel(model)
                solver.step(state, out, None, None, 0.01)
                self.assertEqual(len(provider.calls), 2)
                np.testing.assert_allclose(out.joint_qd.numpy(), 0.0, atol=1e-6)

    def test_coupled_velocity_limit(self):
        # Uncoupled sibling sliders ordinarily qualify for diagonal response.
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        joints = []
        for axis, limit in [(newton.Axis.X, 0.1), (newton.Axis.Y, 1.0)]:
            body = b.add_link()
            b.add_shape_sphere(body, radius=0.1)
            joints.append(b.add_joint_prismatic(-1, body, axis=axis, velocity_limit=limit))
        b.add_articulation(joints)
        model = b.finalize(device=wp.get_device())

        class Coupled(_Impulse):
            def prepare(self, solver, *args):
                super().prepare(solver, *args)
                wp.copy(solver._L_by_size[2], self.factor)

        provider = Coupled(model)
        L = np.array([[2, 0], [1, 1]], dtype=np.float32)
        provider.factor = wp.array(L[None], device=model.device)
        with kernel_overrides({"response_provider": provider}):
            solver = SolverSteel(model, enable_joint_velocity_limits=True)
        state, out = model.state(), model.state()
        solver.step(state, out, None, None, 0.01)
        # H^-1 e_x = (0.5, -0.5). Limiting x transfers velocity to y.
        dv = provider.result.numpy() - provider.velocity.numpy()
        np.testing.assert_allclose(L @ L.T @ dv, [-0.30, 0.0], atol=2e-5)
        np.testing.assert_allclose(out.joint_qd.numpy(), [0.10, 0.15], atol=2e-5)
        self.assertEqual(provider.calls, ["prepare", "finish"])

    def test_empty_propagation_workspace(self):
        model = newton.ModelBuilder().finalize(device=wp.get_device())
        workspace = ProviderPropagation(SimpleNamespace(model=model, _size_groups={}))
        self.assertEqual(workspace.W.shape, (0, 6, 1))
        self.assertEqual(workspace.Y.shape, workspace.W.shape)

    def test_kinematic_root_with_dynamic_neighbor(self):
        builder = newton.ModelBuilder()
        for prescribed in (True, False):
            builder.add_shape_sphere(builder.add_body(is_kinematic=prescribed), radius=0.1)
        model = builder.finalize(device=wp.get_device())
        SolverSteel(model)
        with (
            self.assertRaisesRegex(ValueError, "kinematic DOFs"),
            kernel_overrides({"response_provider": _Impulse(model)}),
        ):
            SolverSteel(model)

    def test_incompatible_passes(self):
        b = newton.ModelBuilder()
        b.add_shape_sphere(b.add_body(), radius=0.1)
        model = b.finalize(device=wp.get_device())
        for settings in (
            {"velocity_terms_theta": 0.25},
            {"velocity_iterations": 1},
            {"update_mass_matrix_interval": 2},
            {"enable_bilateral_preelimination": True},
            {"enable_sleeping": True},
        ):
            with (
                self.subTest(settings=settings),
                self.assertRaises(ValueError),
                kernel_overrides({"response_provider": _Impulse(model)}),
            ):
                SolverSteel(model, **settings)

    def test_loop_closures_use_provider_factor(self):
        """Solve closures and a contact with a provider's added inertia like the same joint armature."""

        def run(closure, settings, armature, provided):
            builder, loop = _build_planar_linkage(closure, wp.quat_identity())
            # The rocker lands on the ground, so the contact reaches the crank through the closure too.
            builder.add_shape_sphere(
                builder.joint_child[loop],
                xform=wp.transform(wp.vec3(0.0, -0.2, 0.0), wp.quat_identity()),
                radius=0.02,
                cfg=builder.ShapeConfig(density=0.0),
            )
            builder.add_ground_plane(height=-0.03)
            tree_dofs = builder.joint_qd_start[loop]
            builder.joint_qd[2] = -0.5
            builder.joint_qd[6] = 2.0
            if not provided:
                for i in range(tree_dofs):
                    builder.joint_armature[i] += armature
            model = builder.finalize(device=wp.get_device())
            provider = _AddedInertia(np.full(tree_dofs, armature)) if provided else None
            with kernel_overrides({"response_provider": provider} if provided else {}):
                solver = SolverSteel(model, iterations=32, nesterov_momentum=False, **settings)
            states = [model.state(), model.state()]
            newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
            pipeline = newton.CollisionPipeline(model)
            contacts = pipeline.contacts()
            touched, gap = 0, 0.0
            for _ in range(60):
                states[0].clear_forces()
                pipeline.collide(states[0], contacts)
                touched += int(contacts.rigid_contact_count.numpy()[0] > 0)
                solver.step(states[0], states[1], None, contacts, 1.0 / 480.0)
                states.reverse()
                gap = max(gap, _closure_metrics(_closure_frames(model, loop), states[0].body_q.numpy())[0])
            self.assertGreater(touched, 0)
            self.assertLess(gap, 1.0e-3)
            return states[0].joint_q.numpy()[: builder.joint_q_start[loop]]

        configs = [{"articulated_contact_response": response} for response in ("immediate", "propagation")]
        if wp.is_cuda_available():
            configs.append({"articulated_contact_response": "propagation", "solve_mode": "colored"})
        for settings in configs:
            for closure in ("ball", "revolute", "fixed"):
                with self.subTest(settings=settings, closure=closure):
                    reference = run(closure, settings, 0.2, False)
                    np.testing.assert_allclose(run(closure, settings, 0.2, True), reference, atol=2.0e-4)
                    # The added inertia must matter, or a solve that ignored the factor would pass too.
                    plain = run(closure, settings, 0.0, False)
                    self.assertGreater(np.abs(plain - reference).max(), 5.0e-3)

    def test_rejects_closures_without_provider_factor(self):
        """Reject the closure solves that never read the provider's factor."""
        model = _build_planar_linkage("ball", wp.quat_identity())[0].finalize(device=wp.get_device())
        with (
            self.assertRaisesRegex(ValueError, "sparse direct loop-closure"),
            kernel_overrides({"response_provider": _Impulse(model), "closure_direct_factor": "sparse"}),
        ):
            SolverSteel(model)

    def test_provider_mark_awake(self):
        class SleepProvider:
            def __init__(self, veto):
                self.veto = veto
                self.calls = 0
                self.saw_dirty = False

            def prepare(self, *args):
                pass

            def finish(self, *args):
                pass

            def mark_awake(self, solver, mask):
                self.calls += 1
                if np.any(mask.numpy()):
                    self.saw_dirty = True
                if self.veto:
                    mask.fill_(1)

        configs = [{}]
        if wp.is_cuda_available():
            configs.append({"articulated_contact_response": "propagation", "solve_mode": "colored"})
        for cfg in configs:
            for veto in (False, True):
                with self.subTest(cfg=cfg, veto=veto):
                    builder = newton.ModelBuilder()
                    builder.add_ground_plane()
                    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
                    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
                    device = "cuda:0" if cfg else wp.get_device()
                    model = builder.finalize(device=device)
                    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
                    provider = SleepProvider(veto)
                    with kernel_overrides({"response_provider": provider}):
                        solver = SolverSteel(
                            model,
                            enable_sleeping=True,
                            sleep_quiet_time=0.05,
                            iterations=16,
                            friction_anchor_beta=0.0,
                            **cfg,
                        )
                    observables = solver.observables({SolverSteel.ObservableKind.BODY_AWAKE})
                    states = [model.state(), model.state()]
                    control = model.control()
                    contacts = pipeline.contacts()
                    for _ in range(120):
                        states[0].clear_forces()
                        pipeline.collide(states[0], contacts)
                        solver.step(states[0], states[1], control, contacts, 0.005, observables=observables)
                        states.reverse()
                    self.assertEqual(provider.calls, 120)
                    self.assertFalse(provider.saw_dirty)
                    np.testing.assert_array_equal(observables.body_awake.numpy(), [veto])

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA propagation")
    def test_provider_impulse_across_branches(self):
        # The first slider has no contacts and no common moving ancestor
        # with the second. Only the published factor couples the two.
        b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        joints = []
        for axis in (newton.Axis.X, newton.Axis.Z):
            body = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
            joints.append(b.add_joint_prismatic(-1, body, axis=axis))
        b.add_articulation(joints)
        b.add_shape_sphere(body, radius=0.1, cfg=b.ShapeConfig(mu=0.0))
        b.add_ground_plane(height=-0.1)
        model = b.finalize(device="cuda:0")

        class Coupled(_Impulse):
            def prepare(self, solver, *args):
                super().prepare(solver, *args)
                wp.copy(solver._L_by_size[2], self.factor)

        for mode in ("serial", "colored"):
            with self.subTest(mode=mode):
                p = Coupled(model)
                p.velocity.assign(np.array([0, -0.25], dtype=np.float32))
                p.factor = wp.array(np.array([[[2, 0], [1, 1]]], dtype=np.float32), device=model.device)
                with kernel_overrides({"response_provider": p}):
                    solver = SolverSteel(
                        model,
                        articulated_contact_response="propagation",
                        solve_mode=mode,
                        iterations=12,
                        nesterov_momentum=False,
                    )
                a, out = model.state(), model.state()
                newton.eval_fk(model, a.joint_q, a.joint_qd, a)
                pipe = newton.CollisionPipeline(model)
                contacts = pipe.contacts()
                pipe.collide(a, contacts)
                solver.step(a, out, None, contacts, 0.01)
                self.assertGreater(solver._propagation_constraint_count.numpy()[0], 0)
                # H^-1 e_z = (-0.5, 1). Stopping z must change x too.
                np.testing.assert_allclose(p.result.numpy(), [-0.125, 0.0], atol=2e-4)

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA propagation")
    def test_provider_pinch_block(self):
        from newton.tests.steel.test_pinch_blocks import _blocks, _build, _settle  # noqa: PLC0415

        class Identity:
            def prepare(self, *args):
                pass

            def finish(self, *args):
                pass

        model, expected = _build("cuda:0", "free_box")
        with kernel_overrides({"response_provider": Identity()}):
            solver, state = _settle(
                model,
                30,
                24,
                propagation_same_articulation_rows=False,
                nesterov_momentum=False,
            )
        self.assertEqual(_blocks(solver, "propagation"), expected)
        self.assertTrue(np.isfinite(state.body_q.numpy()).all())
