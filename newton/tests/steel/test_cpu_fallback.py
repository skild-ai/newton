# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The matrix-free solve on CPU (portable row kernels) tracks the CUDA solve."""

import functools
import math
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton import NewtonWarning
from newton.solvers import SolverSteel
from newton.tests.steel._fixtures import _SQUEEZE_SOLVER, _build_v_jaws
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices

_STEPS = 40
_DT = 1.0 / 240.0


def _add_arm(builder, x, top, *, links=3, free_root=False):
    """A driven, limited capsule chain hanging from ``top`` (optionally on a free root body)."""
    joints, parent = [], -1
    if free_root:
        root = builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, top + 0.2), wp.quat_identity()))
        builder.add_shape_box(root, hx=0.1, hy=0.1, hz=0.05)
        joints.append(builder.add_joint_free(parent=-1, child=root))
        parent = root
    for i in range(links):
        link = builder.add_link(xform=wp.transform(wp.vec3(x, 0.0, top - 0.3 * i), wp.quat_identity()))
        builder.add_shape_capsule(link, radius=0.04, half_height=0.12)
        if parent < 0:
            parent_xform = wp.transform(wp.vec3(x, 0.0, top + 0.15), wp.quat_identity())
        elif free_root and i == 0:
            parent_xform = wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity())
        else:
            parent_xform = wp.transform(wp.vec3(0.0, 0.0, -0.15), wp.quat_identity())
        joints.append(
            builder.add_joint_revolute(
                parent,
                link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=parent_xform,
                child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()),
                limit_lower=-0.6,
                limit_upper=0.6,
                target_ke=200.0,
                target_kd=5.0,
                target_q=0.5,
            )
        )
        parent = link
    builder.add_articulation(joints)


def _add_box(builder, x, z, half=0.08):
    body = builder.add_body(xform=wp.transform(wp.vec3(x, 0.0, z), wp.quat_rpy(0.05, 0.02, 0.1)))
    builder.add_shape_box(body, hx=half, hy=half, hz=half)


def _arm_on_boxes(world):
    """Two driven limited arms, one pressing on a free box, plus a lone box."""
    _add_arm(world, 0.0, 0.92)
    _add_arm(world, 1.5, 1.05)
    _add_box(world, 0.0, 0.09)
    _add_box(world, 3.0, 0.2)


def _box_stack(world):
    for k in range(3):
        _add_box(world, 0.01 * k, 0.1 + 0.17 * k)


def _arm_velocity_limits(world):
    _add_arm(world, 0.0, 1.05)
    _add_box(world, 0.6, 0.09)


def _mixed(world):
    """A floating-base chain falling onto free boxes next to a fixed arm."""
    _add_arm(world, 0.0, 0.6, links=2, free_root=True)
    _add_box(world, 0.0, 0.09)
    _add_box(world, 0.6, 0.09)
    _add_arm(world, 1.5, 0.92)


_SCENES = {
    "arm_on_boxes": (_arm_on_boxes, {}),
    # Regularized updates and the unbiased velocity-only passes.
    "box_stack": (_box_stack, {"contact_regularization": 0.02, "velocity_iterations": 2}),
    # Velocity-only passes freeze the drive rows (velocity_drive_mode="freeze").
    "arm_velocity_limits": (
        _arm_velocity_limits,
        {
            "enable_joint_velocity_limits": True,
            "drive_mode": "rows",
            "velocity_limit_activation_fraction": 0.0,
            "velocity_iterations": 2,
        },
    ),
    "mixed": (_mixed, {"row_schedule": "phased"}),
}


def _build(device, scene):
    world = newton.ModelBuilder()
    _SCENES[scene][0](world)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(world, 2, spacing=(0.0, 6.0, 0.0))
    model = builder.finalize(device=device)
    if scene == "arm_velocity_limits":
        model.joint_velocity_limit.fill_(0.5)
    return model


def _rollout(device, scene, mode):
    model = _build(device, scene)
    with warnings.catch_warnings():
        # solve_mode="colored" on CPU warns that it runs the serial sweep; that is what this module covers.
        warnings.filterwarnings("ignore", message="SolverSteel: solve_mode='colored' runs", category=NewtonWarning)
        solver = SolverSteel(
            model,
            solve_mode=mode[0],
            nesterov_momentum=False,  # Compare the plain sweep implemented by both devices.
            articulated_contact_response=mode[1],
            iterations=12,
            enable_joint_limits=True,
            articulation_constraint_max=64,
            free_body_constraint_max=64,
            # Fixed contact and row order, so the two devices solve the same rows in the same sequence.
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            **_SCENES[scene][1],
        )
    pipeline = newton.CollisionPipeline(model, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state_a, state_b, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_a)
    start = state_a.body_q.numpy().copy()
    q, qd = [], []
    for _ in range(_STEPS):
        state_a.clear_forces()
        pipeline.collide(state_a, contacts)
        solver.step(state_a, state_b, control, contacts, _DT)
        state_a, state_b = state_b, state_a
        q.append(state_a.body_q.numpy().copy())
        qd.append(state_a.body_qd.numpy().copy())
    return solver._propagation_colored, start, np.asarray(q), np.asarray(qd)


@functools.cache
def _cpu_rollout(scene, mode):
    """CPU rollouts are the expensive half of this module; both tests share them."""
    return _rollout("cpu", scene, mode)


# (solve_mode, articulated_contact_response); "colored" runs the serial propagation sweep on CPU.
_MODES = (("serial", "immediate"), ("serial", "propagation"), ("colored", "propagation"))


class TestSteelCpuFallback(unittest.TestCase):
    def test_cpu_rollouts_move_and_stay_finite(self):
        for scene in _SCENES:
            for mode in _MODES:
                with self.subTest(scene=scene, mode=mode):
                    colored, start, q, qd = _cpu_rollout(scene, mode)
                    self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all())
                    # Not a silent no-op: contacts hold the bodies above the ground and the drives swing the arms.
                    self.assertGreater(np.abs(q[-1, :, :3] - start[:, :3]).max(), 1.0e-3)
                    self.assertGreater(q[-1, :, 2].min(), 0.0)
                    self.assertFalse(colored)

    def test_colored_warns_on_cpu(self):
        model = _build("cpu", "box_stack")
        with self.assertWarnsRegex(NewtonWarning, "serial propagation sweep on CPU"):
            SolverSteel(model, solve_mode="colored", articulated_contact_response="propagation")

    def test_cuda_only_features_raise_on_cpu(self):
        model = _build("cpu", "box_stack")
        for options in (
            # Split momentum carries the iterate across launches; only the fused single-launch momentum has a twin.
            {"nesterov_momentum": True, "row_schedule": "phased"},
            {"friction_mode": "bisection", "friction_anchor_beta": 0.0},
            {"enable_joint_friction": True},
            {"contact_compliance": True, "friction_anchor_beta": 0.0},
            {"free_rigid_torsional_friction": 0.01},
        ):
            with self.subTest(options=options), self.assertRaisesRegex(NotImplementedError, "require CUDA"):
                SolverSteel(model, **options)
        arms = _build("cpu", "arm_on_boxes")
        with self.assertRaisesRegex(NotImplementedError, "require CUDA"):
            SolverSteel(
                arms, nesterov_momentum=True, articulated_contact_response="propagation", enable_joint_limits=True
            )

    def test_cpu_momentum_skips_the_cuda_scratch(self):
        """The CPU twin keeps its own momentum history; it does not allocate the native kernel's scratch."""
        solver = SolverSteel(_build("cpu", "box_stack"), nesterov_momentum=True)
        self.assertIsNotNone(solver._cpu_mf_gs_momentum)
        self.assertGreater(solver._cpu_mf_gs_momentum.shape[1], 1)
        self.assertIsNone(solver._momentum_scratch)

    def test_cpu_momentum_extrapolates_from_the_third_sweep(self):
        """The restarted Nesterov step has no lookahead before its third sweep, as in the fused CUDA kernel."""

        def step(iterations, momentum):
            model = _card_house("cpu")
            solver = SolverSteel(model, iterations=iterations, contact_warmstart=True, nesterov_momentum=momentum)
            pipeline = newton.CollisionPipeline(model, contact_matching="latest")
            contacts = pipeline.contacts()
            state, output = model.state(), model.state()
            newton.eval_fk(model, model.joint_q, model.joint_qd, state)
            pipeline.collide(state, contacts, dt=_CARD_DT)
            solver.step(state, output, model.control(), contacts, _CARD_DT)
            return output.body_qd.numpy()

        np.testing.assert_array_equal(step(2, True), step(2, False))
        self.assertGreater(np.abs(step(4, True) - step(4, False)).max(), 1.0e-4)

    def test_cpu_momentum_holds_a_card_house(self):
        """At four iterations the card house needs the momentum the CUDA default runs; plain CPU sweeps let it fall."""
        model = _card_house("cpu")
        solver = SolverSteel(
            model,
            iterations=4,
            contact_warmstart=True,
            nesterov_momentum=True,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
        )
        pipeline = newton.CollisionPipeline(model, contact_matching="latest")
        contacts = pipeline.contacts()
        state, output, control = model.state(), model.state(), model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        start = state.body_q.numpy()[:, :3].copy()
        pipeline.collide(state, contacts, dt=_CARD_DT)
        for _ in range(960):
            pipeline.collide(state, contacts, dt=_CARD_DT)
            solver.step(state, output, control, contacts, _CARD_DT)
            state, output = output, state
        shift = np.linalg.norm(state.body_q.numpy()[:, :3] - start, axis=1)
        self.assertLess(shift.max(), 0.005)


_CARD_DT = 1.0 / 480.0


def _card_house(device):
    """Two leaning card pairs bridged by a flat card, with a slightly skewed pair on top (warm-started patches)."""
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
    return builder.finalize(device=device)


def _wide_chain(device):
    """A 34-link chain lying on the ground: every contact row reaches more than a warp of DOFs and there are no
    free-body rows, so the fused kernel defers its momentum rebuild."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    joints, parent = [], -1
    for i in range(34):
        link = builder.add_link(xform=wp.transform(wp.vec3(0.1 * i, 0.0, 0.03), wp.quat_identity()))
        builder.add_shape_sphere(link, radius=0.035)
        parent_xform = wp.transform(wp.vec3(0.0, 0.0, 0.03), wp.quat_identity()) if parent < 0 else None
        joints.append(
            builder.add_joint_revolute(
                parent,
                link,
                axis=wp.vec3(0.0, 1.0, 0.0),
                parent_xform=parent_xform
                if parent_xform is not None
                else wp.transform(wp.vec3(0.05, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.05, 0.0, 0.0), wp.quat_identity()),
            )
        )
        parent = link
    builder.add_articulation(joints)
    return builder.finalize(device=device)


def _grasp(device):
    return _build_v_jaws(5.0, device=device)[0]


# Scene, solver options and the step whose first sweep launch is compared. Free bodies with warm-started patch anchors,
# a regularized stack with velocity-only passes, an articulated pinch, driven arms with fused velocity clamps and
# stateless limits, and a dense world on the deferred rebuild cadence.
_MOMENTUM_SCENES = {
    "card_house": (_card_house, {"contact_warmstart": True, "iterations": 4}, 90),
    # The same patches with order-free patch steps and with the ellipsoid limit surface.
    "card_house_patch_jacobi": (
        _card_house,
        {"contact_warmstart": True, "iterations": 4, "contact_patch_jacobi": True},
        90,
    ),
    "card_house_ellipsoid": (
        _card_house,
        {"contact_warmstart": True, "iterations": 4, "friction_patch_limit_surface": "ellipsoid"},
        90,
    ),
    "box_stack": (
        functools.partial(_build, scene="box_stack"),
        {**_SCENES["box_stack"][1], "articulation_constraint_max": 64, "free_body_constraint_max": 64},
        20,
    ),
    # Drive rows keep the pinch on the general sweep (augmented drives give CUDA its articulation-local solves).
    "articulated_grasp": (_grasp, {**_SQUEEZE_SOLVER, "friction_anchor_beta": 0.2, "drive_mode": "rows"}, 40),
    "arm_on_boxes": (
        functools.partial(_build, scene="arm_on_boxes"),
        {"enable_joint_limits": True, "articulation_constraint_max": 64, "free_body_constraint_max": 64},
        20,
    ),
    "arm_velocity_limits": (
        functools.partial(_build, scene="arm_velocity_limits"),
        {
            **_SCENES["arm_velocity_limits"][1],
            "enable_joint_limits": False,
            "fuse_joint_velocity_limits": True,
            "articulation_constraint_max": 64,
            "free_body_constraint_max": 64,
        },
        20,
    ),
    "stateless_limits": (
        functools.partial(_build, scene="arm_velocity_limits"),
        {
            **_SCENES["arm_velocity_limits"][1],
            "enable_joint_limits": False,
            "velocity_limit_mode": "stateless",
            "articulation_constraint_max": 64,
            "free_body_constraint_max": 64,
        },
        20,
    ),
    "wide_chain": (_wide_chain, {"articulation_constraint_max": 256, "iterations": 40}, 10),
}

# Every array the CPU twin reads or writes, copied from the CUDA solver so both solve the same rows.
_SWEEP_ARRAYS = (
    "_constraint_count",
    "_world_dof_indices",
    "_diag",
    "_row_w",
    "_J_world",
    "_Y_world",
    "_row_type",
    "_row_parent",
    "_drive_target_vel_bias",
    "_drive_vel_multiplier",
    "_drive_impulse_multiplier",
    "_drive_max_impulse",
    "_drive_vel_limit",
    "_mf_constraint_count",
    "_mf_contact_rows_end",
    "_mf_dof_a",
    "_mf_dof_b",
    "_mf_eff_mass_inv",
    "_mf_row_type",
    "_mf_row_parent",
    "_mf_J_a",
    "_mf_J_b",
    "_mf_MiJt_a",
    "_mf_MiJt_b",
    "_row_mu",
    "_mf_row_mu",
    "_mf_row_w",
)


def _capture_sweep(device, scene, momentum):
    """Step the CUDA solver to the scene's step and keep the inputs of its first sweep launch there."""
    build, options, steps = _MOMENTUM_SCENES[scene]
    model = build(device)
    solver = SolverSteel(model, nesterov_momentum=momentum, deterministic=wp.DeterministicMode.RUN_TO_RUN, **options)
    pipeline = newton.CollisionPipeline(model, contact_matching="latest", deterministic=wp.DeterministicMode.RUN_TO_RUN)
    contacts = pipeline.contacts()
    state, output, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    captured = {}
    launch, pack = solver._launch_mf_gs_phase, solver._pack_mf_meta

    def pack_hook(mf_rhs):
        captured["mf_rhs"] = mf_rhs
        return pack(mf_rhs)

    def launch_hook(row_phase, iterations=1, **kwargs):
        if captured.get("armed"):
            captured.update(
                armed=False,
                row_phase=row_phase,
                kwargs={
                    "regularize": False,
                    "freeze_drive_rows": False,
                    "friction_start_iteration": 0,
                    "iteration_offset": 0,
                    **kwargs,
                    "rhs": wp.clone(kwargs["rhs"]),
                },
                mf_rhs=wp.clone(captured["mf_rhs"]),
                start={name: wp.clone(getattr(solver, name)) for name in ("_impulses", "_mf_impulses", "_v_out")},
            )
        return launch(row_phase, iterations, **kwargs)

    solver._pack_mf_meta, solver._launch_mf_gs_phase = pack_hook, launch_hook
    for step in range(steps + 1):
        captured["armed"] = step == steps
        state.clear_forces()
        pipeline.collide(state, contacts)
        solver.step(state, output, control, contacts, _DT)
        state, output = output, state
    return model, solver, launch, captured


def _cuda_sweeps(solver, launch, captured, iterations):
    for name, value in captured["start"].items():
        wp.copy(getattr(solver, name), value)
    launch(captured["row_phase"], iterations, **captured["kwargs"])
    return [getattr(solver, name).numpy() for name in ("_impulses", "_mf_impulses", "_v_out")]


def _cpu_sweeps(cpu, cuda, captured, iterations):
    for name in (*_SWEEP_ARRAYS, *captured["start"]):
        source = captured["start"].get(name, getattr(cuda, name))
        target = getattr(cpu, name)
        assert source.shape == target.shape, (name, source.shape, target.shape)
        wp.copy(target, source)
    cpu._cpu_mf_meta_rhs = wp.clone(captured["mf_rhs"], device="cpu")
    kwargs = dict(captured["kwargs"])
    kwargs["rhs"] = wp.clone(kwargs["rhs"], device="cpu")
    cpu._launch_cpu_mf_gs_phase(captured["row_phase"] if cpu._mf_gs_row_phases else 0, iterations, **kwargs)
    # A CPU array's numpy() is a view; copy so a later launch does not rewrite this result.
    return [getattr(cpu, name).numpy().copy() for name in ("_impulses", "_mf_impulses", "_v_out")]


def _relative_gap(a, b):
    return max(np.abs(x - y).max() / max(np.abs(x).max(), 1.0e-30) for x, y in zip(a, b, strict=True) if x.size)


def test_cpu_twin_tracks_cuda_sweeps_with_momentum(test, device):
    """Fed one CUDA launch's rows, impulses and velocity, the CPU twin tracks every sweep of the fused kernel.

    The CUDA default runs Nesterov momentum. Before the CPU twin mirrored it, a CPU solve matched CUDA to
    round-off for two sweeps, then departed by 7.5e-2 (relative impulse) at the third, where the first
    extrapolation acts. Measured with the twin: at most 2e-5, except the 34-link chain, whose sweeps amplify
    round-off: there the twin is within 3e-4, and CUDA itself moves 1e-3 for a 1e-6 relative velocity perturbation.
    Plain CPU sweeps miss the momentum by 7e-2 to 1 at four sweeps.
    """
    for scene, (build, options, _) in _MOMENTUM_SCENES.items():
        with test.subTest(scene=scene):
            _, cuda, launch, captured = _capture_sweep(device, scene, True)
            test.assertIn("kwargs", captured)
            cpu = SolverSteel(
                build("cpu"), nesterov_momentum=True, deterministic=wp.DeterministicMode.RUN_TO_RUN, **options
            )
            if scene == "wide_chain":
                test.assertEqual(int(cuda._mf_constraint_count.numpy().max()), 0)
                test.assertGreater(int(cuda._constraint_count.numpy().max()), 32)
            for iterations in (1, 2, 3, 4, 6, 8):
                expected = _cuda_sweeps(cuda, launch, captured, iterations)
                actual = _cpu_sweeps(cpu, cuda, captured, iterations)
                tolerance = 2.0e-3 if scene == "wide_chain" else 1.0e-4
                test.assertLess(_relative_gap(expected, actual), tolerance, msg=f"{scene}, {iterations} sweeps")
                if iterations == 4 and scene in ("card_house", "articulated_grasp", "wide_chain"):
                    # The comparison sees the missing stage: plain CPU sweeps miss the CUDA momentum.
                    plain = SolverSteel(
                        build("cpu"), nesterov_momentum=False, deterministic=wp.DeterministicMode.RUN_TO_RUN, **options
                    )
                    test.assertGreater(_relative_gap(expected, _cpu_sweeps(plain, cuda, captured, iterations)), 1.0e-2)


def test_cpu_tracks_cuda(test, device):
    for scene in _SCENES:
        for mode in _MODES:
            with test.subTest(scene=scene, mode=mode):
                _, _, q_cpu, qd_cpu = _cpu_rollout(scene, mode)
                _, _, q_gpu, qd_gpu = _rollout(device, scene, mode)
                # Serial modes visit the same rows in the same order and differ only in summation order. "colored"
                # runs the serial index-order sweep on CPU and the color-bucket sweep on CUDA, so conflicting rows
                # can run in a different order. Measured worst cases: position 1e-4, 1 - |dot| 3e-7.
                np.testing.assert_allclose(q_cpu[..., :3], q_gpu[..., :3], atol=2.0e-4)
                # q and -q are the same rotation; 1 - |dot| grows with the square of the angle error.
                dot = np.abs(np.sum(q_cpu[..., 3:] * q_gpu[..., 3:], axis=-1))
                np.testing.assert_array_less(1.0 - dot, 1.0e-5)
                # Velocities resolve impacts differently for a step or two (up to ~1 m/s in the regularized box
                # stack, measured), then agree again: bound those steps and the final velocities.
                velocity_gap = np.abs(qd_cpu - qd_gpu).max(axis=(1, 2))
                test.assertLessEqual(int((velocity_gap > 0.15).sum()), 2)
                test.assertLess(velocity_gap[-1], 0.1)


add_function_test(TestSteelCpuFallback, "test_cpu_tracks_cuda", test_cpu_tracks_cuda, devices=get_cuda_test_devices())
add_function_test(
    TestSteelCpuFallback,
    "test_cpu_twin_tracks_cuda_sweeps_with_momentum",
    test_cpu_twin_tracks_cuda_sweeps_with_momentum,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
