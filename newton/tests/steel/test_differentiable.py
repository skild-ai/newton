# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import contextlib
import dataclasses
import gc
import math
import unittest
import warnings
import weakref

import numpy as np
import warp as wp

import newton
from newton._src.core import vmm
from newton._src.solvers.steel._testing import kernel_overrides
from newton._src.solvers.steel.differentiable import (
    TILE_LANES,
    _dense_pgs_sweep,
    _dense_pgs_sweep_tiled,
    _friction_pair,
    _patch_ellipsoid,
)
from newton._src.solvers.steel.kernels import (
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_TORSION,
)
from newton.solvers import steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_MIRRORED = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
# The same backward for tests that read state and control gradients only: it checks no model-array gradients.
_MIRRORED_STATE_GRADIENTS = steel.DifferentiableOptions(
    pgs_adjoint="unrolled", forward="mirrored", checked_parameters=()
)


def SolverSteel(model, **kwargs):
    """Construct Steel on plain sweeps; a differentiable step mirrors that forward and unrolls its sweeps."""
    kwargs.setdefault("nesterov_momentum", False)
    # The mirrored forward clamps velocity limits statelessly.
    kwargs.setdefault("velocity_limit_mode", "stateless")
    if kwargs.get("differentiable"):
        kwargs.setdefault("differentiable_options", _MIRRORED)
    return newton.solvers.SolverSteel(model, **kwargs)


def _build_chain(device, *, drives=False, gravity=-9.81, requires_grad=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, gravity))
    parent = -1
    joints = []
    for i in range(3):
        body = builder.add_link(
            mass=1.0 + 0.3 * i,
            inertia=wp.mat33(np.diag([0.02 + 0.01 * i, 0.03, 0.015 + 0.005 * i])),
            com=wp.vec3(0.25, 0.0, 0.0),
        )
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0) if i % 2 == 0 else (0.0, 0.3, 0.95),
                target_ke=20.0 if drives else 0.0,
                target_kd=1.0 if drives else 0.0,
                armature=0.01,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_floating_chain(device, requires_grad=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    base = builder.add_link(mass=3.0, inertia=wp.mat33(np.diag([0.1, 0.2, 0.15])))
    joints = [builder.add_joint_free(parent=-1, child=base)]
    parent = base
    for axis in ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)):
        body = builder.add_link(mass=0.7, inertia=wp.mat33(np.diag([0.01, 0.02, 0.015])), com=wp.vec3(0.2, 0.0, 0.0))
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
                axis=axis,
                armature=0.01,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_free_body(device, requires_grad=True, anchor=None):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    body = builder.add_link(mass=2.0, inertia=wp.mat33(np.diag([0.08, 0.12, 0.16])))
    parent_xform = None if anchor is None else wp.transform(wp.vec3(0.1, -0.2, 0.3), anchor)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body, parent_xform=parent_xform)])
    return builder.finalize(device=device, requires_grad=requires_grad)


def _build_ball_chain(device, requires_grad=True):
    """A damped ball joint carrying a hinged link: exercises the ball joint's passive damping."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    upper = builder.add_link(mass=1.2, inertia=wp.mat33(np.diag([0.03, 0.02, 0.025])), com=wp.vec3(0.0, 0.0, -0.25))
    lower = builder.add_link(mass=0.6, inertia=wp.mat33(np.diag([0.01, 0.015, 0.012])), com=wp.vec3(0.2, 0.0, 0.0))
    joints = [
        builder.add_joint_ball(-1, upper, armature=0.01, damping=0.4),
        builder.add_joint_revolute(
            upper,
            lower,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            armature=0.01,
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


_MODELS = {
    "chain_drives": lambda device, requires_grad=True: _build_chain(device, drives=True, requires_grad=requires_grad),
    "floating_chain": _build_floating_chain,
    "free_body": _build_free_body,
    # A rotated FREE anchor: the gyroscopic update runs in the anchor frame of the joint velocity.
    "free_body_anchor": lambda device, requires_grad=True: _build_free_body(
        device, requires_grad, wp.quat_from_axis_angle(wp.normalize(wp.vec3(1.0, 2.0, 0.5)), 0.7)
    ),
    "ball_chain": _build_ball_chain,
}


def _initial_state(model, seed):
    rng = np.random.default_rng(seed)
    q = model.joint_q.numpy().copy()
    joint_type = model.joint_type.numpy()
    q_start = model.joint_q_start.numpy()
    for joint, kind in enumerate(joint_type):
        if kind == newton.JointType.REVOLUTE:
            q[q_start[joint]] += 0.3 * rng.normal()
        elif kind == newton.JointType.FREE:
            q[q_start[joint] : q_start[joint] + 3] += 0.3 * rng.normal(size=3)
            quat = rng.normal(size=4)
            q[q_start[joint] + 3 : q_start[joint] + 7] = quat / np.linalg.norm(quat)
    qd = rng.normal(size=model.joint_dof_count)
    return q.astype(np.float32), qd.astype(np.float32)


def _rollout(model, solver, inputs, steps, *, rotate=False, tape=None):
    """Run ``steps`` steps from ``inputs`` and return the final state and the step inputs."""
    state_count = 2 if rotate else steps + 1
    states = [model.state(requires_grad=model.requires_grad) for _ in range(state_count)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    control.joint_target_q.assign(inputs["joint_target_q"])
    control.joint_target_qd.assign(inputs["joint_target_qd"])
    if tape is not None:
        tape.__enter__()
    try:
        for k in range(steps):
            if rotate:
                solver.step(states[0], states[1], control, None, _DT)
                states[0], states[1] = states[1], states[0]
            else:
                solver.step(states[k], states[k + 1], control, None, _DT)
    finally:
        if tape is not None:
            tape.__exit__(None, None, None)
    return states[0] if rotate else states[-1], states[0], control


def _random_inputs(model, seed):
    q, qd = _initial_state(model, seed)
    rng = np.random.default_rng(seed + 1)
    return {
        "joint_q": q,
        "joint_qd": qd,
        "joint_f": rng.normal(size=model.joint_dof_count).astype(np.float32),
        "joint_target_q": (0.3 * rng.normal(size=model.control().joint_target_q.shape[0])).astype(np.float32),
        "joint_target_qd": rng.normal(size=model.joint_dof_count).astype(np.float32),
    }


@wp.kernel
def _weighted_loss(
    q: wp.array[float], wq: wp.array[float], qd: wp.array[float], wqd: wp.array[float], loss: wp.array[float]
):
    i = wp.tid()
    if i < q.shape[0]:
        wp.atomic_add(loss, 0, q[i] * wq[i])
    if i < qd.shape[0]:
        wp.atomic_add(loss, 0, qd[i] * wqd[i])


def test_rejects_unsupported_configs(test, device):
    model = _build_chain(device)
    for kwargs in (
        {"articulated_contact_response": "propagation"},
        {"solve_mode": "colored", "articulated_contact_response": "propagation"},
        {"update_mass_matrix_interval": 2},
        {"contact_compliance": True},
        {"row_schedule": "phased"},
        {"friction_mode": "bisection"},
        {"velocity_iterations": 2},
        {"nesterov_momentum": True},
        {"virtual_memory_buffers": True},
    ):
        with test.subTest(**kwargs), test.assertRaisesRegex(ValueError, "differentiable=True requires"):
            SolverSteel(model, differentiable=True, **kwargs)
    with test.assertRaisesRegex(ValueError, "requires_grad=True"):
        SolverSteel(_build_chain(device, requires_grad=False), differentiable=True)
    with test.assertRaisesRegex(
        ValueError, 'differentiable=True requires friction_patch_limit_surface="anchors" with pgs_adjoint="barrier"'
    ):
        SolverSteel(
            model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="barrier"),
            **_ELLIPSOID_OPTIONS,
        )
    rods = newton.ModelBuilder()
    rods.add_rod(
        rod=newton.Rod.create_straight(
            start=(0.0, 0.0, 0.1), direction=(1.0, 0.0, 0.0), length=0.4, segment_count=4, radius=0.02
        )
    )
    with test.assertRaisesRegex(ValueError, "no rod joints"):
        SolverSteel(rods.finalize(device=device, requires_grad=True), differentiable=True)
    with test.assertRaisesRegex(ValueError, 'velocity_limit_mode="stateless"'):
        SolverSteel(
            _build_limited_chain(device, velocity_limit=1.0),
            differentiable=True,
            enable_joint_limits=False,
            enable_joint_velocity_limits=True,
            velocity_limit_mode="releasable",
        )
    newton.solvers.SolverSteel(
        _build_limited_chain(device, velocity_limit=1.0),
        differentiable=True,
        enable_joint_limits=False,
        enable_joint_velocity_limits=True,
    )
    if wp.get_device(device).is_cuda:
        with test.assertRaisesRegex(ValueError, "fuse_joint_velocity_limits=False"):
            SolverSteel(
                _build_limited_chain(device, velocity_limit=1.0),
                differentiable=True,
                drive_mode="rows",
                enable_joint_limits=False,
                enable_joint_velocity_limits=True,
            )
        with test.assertRaisesRegex(ValueError, "articulated_rolling_friction=False"):
            SolverSteel(model, differentiable=True, articulated_rolling_friction=True)
        # Contact torsion runs on CUDA only.
        hydro = _build_torsion_scene(device, "sphere")
        hydro.shape_flags.assign(hydro.shape_flags.numpy() | int(newton.ShapeFlags.HYDROELASTIC))
        with test.assertRaisesRegex(ValueError, "no hydroelastic shapes with contact torsion"):
            SolverSteel(hydro, differentiable=True, **_TORSION_OPTIONS)
        with test.assertRaisesRegex(
            ValueError, 'differentiable=True requires friction_patch_limit_surface="anchors" with contact torsion'
        ):
            SolverSteel(
                _build_torsion_scene(device, "box"),
                differentiable=True,
                **{**_TORSION_OPTIONS, **_ELLIPSOID_OPTIONS},
            )
        if vmm.is_vmm_supported(wp.get_device(device)):
            boxes = _build_box_chain_on_plane(device)
            pipeline = newton.CollisionPipeline(
                boxes, rigid_contact_max=64, requires_grad=False, virtual_memory_contacts=True
            )
            contacts = pipeline.contacts()
            test.assertTrue(contacts.vmm_enabled)
            state = boxes.state(requires_grad=True)
            pipeline.collide(state, contacts)
            with test.assertRaisesRegex(NotImplementedError, "virtual_memory_buffers=False"):
                SolverSteel(boxes, differentiable=True).step(
                    state, boxes.state(requires_grad=True), None, contacts, _DT
                )

    # The CUDA default turns momentum on; the mirrored forward resolves it to plain sweeps, the default
    # (production) forward keeps the default step's choice.
    test.assertFalse(
        newton.solvers.SolverSteel(model, differentiable=True, differentiable_options=_MIRRORED).nesterov_momentum
    )
    default = newton.solvers.SolverSteel(model, differentiable=True)
    test.assertEqual(default.nesterov_momentum, wp.get_device(device).is_cuda)
    solver = SolverSteel(model, differentiable=True)
    state = model.state(requires_grad=True)
    with test.assertRaisesRegex(ValueError, "distinct input and output states"):
        solver.step(state, state, None, None, _DT)


def _build_chain_and_ball(device, links):
    """A hinged chain of ``links`` capsules above the ground and a free ball resting on it."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent, joints = -1, []
    for _ in range(links):
        body = builder.add_link(mass=0.5, inertia=wp.mat33(np.eye(3) * 0.01))
        builder.add_shape_capsule(body, radius=0.02, half_height=0.1)
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5 if parent < 0 else 0.25), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
            )
        )
        parent = body
    builder.add_articulation(joints)
    ball = builder.add_body(xform=wp.transform(wp.vec3(1.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.1)
    builder.add_ground_plane()
    return builder.finalize(device=device, requires_grad=True)


def test_rejects_free_body_rolling_with_articulations(test, device):
    """Free-body rolling friction beside an articulation needs small implicit damping, or a short chain under barrier."""
    # SolverSteel's own defaults; this module's wrapper picks the unrolled adjoint, which accepts them all.
    Steel = newton.solvers.SolverSteel
    barrier = steel.DifferentiableOptions(pgs_adjoint="barrier")
    fine = steel.DifferentiableOptions(implicit_regularization=1.0e-4, implicit_refinement=2)
    chain = _build_chain_and_ball(device, 4)
    # With the defaults, the barrier adjoint warns that the friction coefficients (they require grad) get no gradient.
    with test.assertWarnsRegex(
        newton.NewtonWarning, r'pgs_adjoint="barrier" does not differentiate friction coefficients'
    ):
        Steel(chain, differentiable=True, differentiable_options=barrier, friction_anchor_beta=0.2)
    if not wp.get_device(device).is_cuda:
        # Free-body angular friction runs on CUDA only.
        return
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    ball = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()))
    builder.add_shape_sphere(ball, radius=0.1)
    builder.add_ground_plane()
    lone = builder.finalize(device=device, requires_grad=True)
    # The barrier gives no friction-coefficient gradient; the cases below test refusals, so they say so instead of warning.
    barrier = steel.DifferentiableOptions(pgs_adjoint="barrier", friction_gradients=False)
    Steel(lone, differentiable=True, free_rigid_rolling_friction=0.001)
    Steel(lone, differentiable=True, differentiable_options=barrier, free_rigid_rolling_friction=0.001)
    Steel(chain, differentiable=True, free_rigid_rolling_friction=0.0)
    Steel(chain, differentiable=True, differentiable_options=fine, free_rigid_rolling_friction=0.001)
    Steel(chain, differentiable=True, differentiable_options=barrier, free_rigid_torsional_friction=0.001)
    SolverSteel(chain, differentiable=True, free_rigid_rolling_friction=0.001)
    with test.assertRaisesRegex(ValueError, "implicit_regularization<=1e-4 with free-body rolling friction"):
        Steel(chain, differentiable=True, free_rigid_rolling_friction=0.001)
    Steel(
        _build_chain_and_ball(device, 3),
        differentiable=True,
        differentiable_options=barrier,
        free_rigid_rolling_friction=0.001,
    )
    with test.assertRaisesRegex(ValueError, 'free-body rolling friction with pgs_adjoint="barrier"'):
        Steel(chain, differentiable=True, differentiable_options=barrier, free_rigid_rolling_friction=0.001)
    # A shape notification that turns on the ball's rolling friction raises before applying it.
    solver = Steel(chain, differentiable=True, free_rigid_torsional_friction=0.001)
    modes = chain.shape_material_friction_mode.numpy()
    rolling = modes.copy()
    rolling[np.flatnonzero(chain.shape_body.numpy() == 4)] = int(newton.ShapeFrictionMode.SLIDING_TORSIONAL_ROLLING)
    chain.shape_material_friction_mode.assign(rolling)
    with test.assertRaisesRegex(ValueError, "with free-body rolling friction"):
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    state_in, state_out = chain.state(requires_grad=True), chain.state(requires_grad=True)
    with test.assertRaisesRegex(ValueError, "with free-body rolling friction"):
        solver.step(state_in, state_out, chain.control(), None, _DT)
    chain.shape_material_friction_mode.assign(modes)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    solver.step(state_in, state_out, chain.control(), None, _DT)
    if wp.is_mempool_enabled(device):
        # A replayed notification could not repeat the checks, so capturing one raises.
        with test.assertRaisesRegex(ValueError, "outside CUDA graph capture"):
            with wp.ScopedCapture(device, force_module_load=False):
                solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
        solver.step(state_in, state_out, chain.control(), None, _DT)


def test_rejects_response_provider(test, device):
    """A response provider changes the default step around the velocity solve, which the adjoints do not see."""

    class Provider:
        def prepare(self, solver, state, augmented, control, contacts, dt):
            pass

        def finish(self, solver, state, augmented, control, contacts, dt):
            pass

    model = _build_chain(device)
    for options in (steel.DifferentiableOptions(), _MIRRORED):
        with kernel_overrides({"response_provider": Provider()}):
            with test.assertRaisesRegex(ValueError, "no response_provider kernel override"):
                newton.solvers.SolverSteel(model, differentiable=True, differentiable_options=options)
    newton.solvers.SolverSteel(model, differentiable=True)


def test_rejects_total_drive_saturation(test, device):
    """drive_effort_saturation="total" changes the augmented drive terms in a way the adjoints do not see.

    Without the refusal the effort-limit gradient of a saturated chain differs from central differences by up to
    60 percent, and the mirrored forward leaves the default step by more than 1e-3.
    """
    model = _build_chain(device, drives=True)
    model.joint_effort_limit.fill_(0.5)
    for options in (steel.DifferentiableOptions(), _MIRRORED):
        with kernel_overrides({"drive_effort_saturation": "total"}):
            with test.assertRaisesRegex(ValueError, 'drive_effort_saturation="explicit"'):
                newton.solvers.SolverSteel(model, differentiable=True, differentiable_options=options)
    # The override has no effect on drive rows, which bound the complete force inside the solve.
    with kernel_overrides({"drive_effort_saturation": "total"}):
        newton.solvers.SolverSteel(model, differentiable=True, differentiable_options=_MIRRORED, drive_mode="rows")
    newton.solvers.SolverSteel(model, differentiable=True)


def test_rejects_patch_jacobi_without_its_sweeps(test, device):
    """contact_patch_jacobi needs the production forward with the implicit or barrier adjoint.

    The mirrored forward and the unrolled replay sweep without the patch step: on a spinning, bouncing box the mirrored
    states followed the default step without the option (2.5e-6) and left the default step with it (1.1e-4 after
    8 steps), and at 8 iterations the replay's gradient stayed that of the plain sweeps (0.036 against FD 0.130).
    """

    def build(requires_grad):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.5, density=1000.0)
        body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.06), wp.quat_identity()))
        builder.add_shape_box(body, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
        builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
        builder.add_ground_plane(cfg=cfg)
        return builder.finalize(device=device, requires_grad=requires_grad)

    for options in (
        _MIRRORED,
        steel.DifferentiableOptions(forward="mirrored"),
        steel.DifferentiableOptions(forward="production", pgs_adjoint="unrolled"),
    ):
        with test.subTest(forward=options.forward, pgs_adjoint=options.pgs_adjoint):
            with test.assertRaisesRegex(ValueError, "contact_patch_jacobi=False"):
                SolverSteel(build(True), differentiable=True, differentiable_options=options, contact_patch_jacobi=True)

    def rollout(model, solver):
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        state_in = model.state(requires_grad=model.requires_grad)
        state_out = model.state(requires_grad=model.requires_grad)
        state_in.joint_qd.assign(np.array([-0.4, 0.3, -0.6, 0.0, 0.0, 4.0], dtype=np.float32))
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
        for _ in range(8):
            contacts = pipeline.contacts()
            pipeline.collide(state_in, contacts)
            solver.step(state_in, state_out, model.control(), contacts, _DT)
            state_in, state_out = state_out, state_in
        return state_in.joint_qd.numpy()

    reference_model = build(False)
    reference = rollout(reference_model, SolverSteel(reference_model, iterations=48, contact_patch_jacobi=True))
    # The barrier adjoint gives no friction-coefficient gradient; this forward check says so instead of warning.
    for options in (
        steel.DifferentiableOptions(),
        steel.DifferentiableOptions(pgs_adjoint="barrier", friction_gradients=False),
    ):
        with test.subTest(pgs_adjoint=options.pgs_adjoint):
            model = build(True)
            solver = SolverSteel(
                model, iterations=48, contact_patch_jacobi=True, differentiable=True, differentiable_options=options
            )
            np.testing.assert_array_equal(rollout(model, solver), reference)


def test_collide_inside_tape_matches_collide_outside(test, device):
    """CollisionPipeline.collide on the tape records none of its rigid work, contact matching included.

    The matching kernels were recorded; one of them takes a struct with an unset array, and ``tape.backward``
    raised ``AttributeError: 'NoneType' object has no attribute 'grad'``.
    """
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, density=100.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0995), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    model = builder.finalize(device=device, requires_grad=True)
    qd0 = np.array([0.3, -0.2, 0.0, 0.0, 0.0, 1.5], dtype=np.float32)

    def gradient(pipeline_options, inside):
        # The comparison is bitwise: the default (not RUN_TO_RUN) solver's CUDA atomics can change the last bits.
        solver = SolverSteel(
            model, differentiable=True, friction_anchor_beta=0.0, deterministic=wp.DeterministicMode.RUN_TO_RUN
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, **pipeline_options)
        states = [model.state(requires_grad=True) for _ in range(4)]
        states[0].joint_qd.assign(qd0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        tape = wp.Tape()
        for k in range(3):
            contacts = pipeline.contacts()
            if not inside:
                pipeline.collide(states[k], contacts)
            with tape:
                if inside:
                    pipeline.collide(states[k], contacts)
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        tape.backward(grads={states[-1].joint_qd: wp.ones_like(states[-1].joint_qd)})
        return states[0].joint_qd.grad.numpy()

    for options in (
        {"contact_matching": "latest"},
        {"contact_matching": "latest", "contact_matching_sort": "keys"},
        {"contact_matching": "latest", "contact_report": True},
        {"contact_matching": "latest", "deterministic": wp.DeterministicMode.RUN_TO_RUN},
    ):
        with test.subTest(**{key: str(value) for key, value in options.items()}):
            outside = gradient(options, inside=False)
            test.assertGreater(float(np.abs(outside).max()), 0.0)
            np.testing.assert_array_equal(gradient(options, inside=True), outside)


def test_sleeping_option_warns(test, device):
    """enable_sleeping=True with differentiable=True warns that every island stays awake.

    It was accepted with no message: on a resting box chain the default step put the chain to sleep (z 0.09934)
    while the differentiable step kept it awake (z 0.10000), 6.6e-4 m apart after 120 steps.
    """
    options = {**_CONTACT_OPTIONS, "enable_sleeping": True, "sleep_quiet_time": 0.05}
    with test.assertWarnsRegex(newton.NewtonWarning, "keeps every island awake"):
        solver = SolverSteel(_build_box_chain_on_plane(device), differentiable=True, **options)
    test.assertIsNone(solver._sleeping)
    with warnings.catch_warnings():
        warnings.simplefilter("error", newton.NewtonWarning)
        test.assertIsNotNone(SolverSteel(_build_box_chain_on_plane(device, requires_grad=False), **options)._sleeping)
        SolverSteel(_build_box_chain_on_plane(device), differentiable=True, **_CONTACT_OPTIONS)


def test_contact_torsion_refusal_names_the_cause(test, device):
    """On CPU, contact torsion's refusal names the device, also with differentiable=True.

    The message was "requires a non-differentiable CUDA model unless differentiable=True", also for a CPU solver
    constructed with differentiable=True.
    """
    if wp.get_device(device).is_cuda:
        SolverSteel(_build_torsion_scene(device, "sphere"), differentiable=True, **_TORSION_OPTIONS)
        return
    for requires_grad, differentiable in ((True, True), (False, False)):
        with test.subTest(requires_grad=requires_grad, differentiable=differentiable):
            with test.assertRaises(ValueError) as raised:
                SolverSteel(
                    _build_torsion_scene(device, "sphere", requires_grad=requires_grad),
                    differentiable=differentiable,
                    **_TORSION_OPTIONS,
                )
            message = str(raised.exception)
            test.assertRegex(message, "Contact torsion requires a CUDA device")
            test.assertNotIn("unless differentiable=True", message)


def test_forward_matches_default(test, device):
    steps = 30
    for name, build in _MODELS.items():
        inputs = _random_inputs(build(device), seed=0)
        model = build(device, requires_grad=False)
        reference, _, _ = _rollout(model, SolverSteel(model, friction_anchor_beta=0.0), inputs, steps, rotate=True)
        model = build(device)
        result, _, _ = _rollout(model, SolverSteel(model, differentiable=True), inputs, steps)
        for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
            expected = getattr(reference, attribute).numpy()
            actual = getattr(result, attribute).numpy()
            with test.subTest(model=name, attribute=attribute):
                if wp.get_device(device).is_cpu:
                    # Identical kernels and operation order on the serial CPU path.
                    np.testing.assert_array_equal(actual, expected)
                else:
                    # CUDA defaults select tiled/fused kernels that round differently.
                    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.0e-4)


def test_drive_stiffness_theta_matches_default(test, device):
    """Augmented drives with drive_stiffness_theta below one follow the default step and its finite differences."""
    inputs = _random_inputs(_build_chain(device, drives=True), seed=0)
    for theta in (0.0, 0.5):
        model = _build_chain(device, drives=True, requires_grad=False)
        reference, _, _ = _rollout(model, SolverSteel(model, drive_stiffness_theta=theta), inputs, 20, rotate=True)
        model = _build_chain(device, drives=True)
        solver = SolverSteel(model, differentiable=True, drive_stiffness_theta=theta)
        result, _, _ = _rollout(model, solver, inputs, 20)
        with test.subTest(theta=theta):
            if wp.get_device(device).is_cpu:
                np.testing.assert_array_equal(result.joint_qd.numpy(), reference.joint_qd.numpy())
            else:
                np.testing.assert_allclose(result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=2.0e-4)

        ones_q = wp.ones(model.joint_coord_count, dtype=float, device=device)
        ones_qd = wp.ones(model.joint_dof_count, dtype=float, device=device)

        def loss_of(values, tape=None, solver=solver, model=model, ones_q=ones_q, ones_qd=ones_qd):
            final, _, control = _rollout(model, solver, values, 3, tape=tape)
            loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            with tape if tape is not None else contextlib.nullcontext():
                wp.launch(
                    _weighted_loss,
                    dim=max(model.joint_coord_count, model.joint_dof_count),
                    inputs=[final.joint_q, ones_q, final.joint_qd, ones_qd],
                    outputs=[loss],
                    device=device,
                )
            return loss, control

        tape = wp.Tape()
        loss, control = loss_of(inputs, tape)
        tape.backward(loss)
        direction = np.ones(model.joint_dof_count, np.float32) / np.sqrt(model.joint_dof_count)
        analytic = float(control.joint_target_q.grad.numpy() @ direction)
        eps = 1.0e-2
        plus = dict(inputs, joint_target_q=inputs["joint_target_q"] + eps * direction)
        minus = dict(inputs, joint_target_q=inputs["joint_target_q"] - eps * direction)
        fd = (loss_of(plus)[0].numpy()[0] - loss_of(minus)[0].numpy()[0]) / (2.0 * eps)
        with test.subTest(theta=theta, gradient="joint_target_q"):
            test.assertGreater(abs(fd), 1.0e-3)
            test.assertAlmostEqual(analytic, fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_non_root_free(device, layout, requires_grad=True):
    """A torque-free body on a FREE joint that is not its articulation's first; return the model and the body.

    ``layout`` is ``"second_free_root"`` (after a spinning free root) or ``"below_moving_link"`` (below a revolute
    link of a spinning free root). The body sits 1.5 m from the articulation origin with an off-origin COM.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    inertia = wp.mat33(*np.diag((0.1, 0.2, 0.3)).flatten())

    def link(x, y):
        return builder.add_link(
            xform=wp.transform((x, y, 1.0), wp.quat_identity()),
            mass=1.3,
            com=wp.vec3(0.05, -0.03, 0.02),
            inertia=inertia,
        )

    root = link(1.5, 0.0)
    joints = [builder.add_joint_free(root)]
    parent, anchor = -1, wp.transform_identity()
    if layout == "below_moving_link":
        parent = link(1.5, 0.5)
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 0.3)
        joints.append(
            builder.add_joint_revolute(
                root, parent, axis=newton.Axis.Z, parent_xform=wp.transform((0.0, 0.5, 0.0), tilt)
            )
        )
        anchor = wp.transform((-1.5, -0.5, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.4))
    body = link(0.0, 0.0)
    joints.append(builder.add_joint_free(parent=parent, child=body, parent_xform=anchor))
    builder.add_articulation(joints)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    model.steel.rigid_body_angular_damping.zero_()
    model.steel.rigid_body_linear_damping.zero_()
    joint_qd = model.joint_qd.numpy()
    joint_qd[0:6] = (0.3, 0.1, -0.2, -1.0, 2.5, 0.7)
    if layout == "below_moving_link":
        joint_qd[6] = 1.5
    model.joint_qd.assign(joint_qd)
    # Give the body a world twist and let eval_ik express it in its joint's moving parent frame.
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    body_qd = state.body_qd.numpy()
    body_qd[body] = (0.5, -0.2, 0.1, 3.0, 2.0, 1.0)
    state.body_qd.assign(body_qd)
    newton.eval_ik(model, state, model.joint_q, model.joint_qd)
    return model, body


def test_non_root_free_joint_matches_default(test, device):
    """A FREE joint below the articulation root takes its twist at the child COM, as in the default step."""
    steps = 60
    for layout in ("second_free_root", "below_moving_link"):
        results = {}
        for differentiable in (False, True):
            model, body = _build_non_root_free(device, layout, requires_grad=differentiable)
            inputs = {
                "joint_q": model.joint_q.numpy(),
                "joint_qd": model.joint_qd.numpy(),
                "joint_f": np.zeros(model.joint_dof_count, np.float32),
                "joint_target_q": np.zeros(model.control().joint_target_q.shape[0], np.float32),
                "joint_target_qd": np.zeros(model.joint_dof_count, np.float32),
            }
            solver = SolverSteel(model, differentiable=differentiable)
            start, _, _ = _rollout(model, solver, inputs, 0)
            com_velocity_0 = start.body_qd.numpy()[body][:3].copy()
            final, _, _ = _rollout(model, solver, inputs, steps)
            results[differentiable] = (final.joint_qd.numpy(), final.body_qd.numpy()[body][:3])
        with test.subTest(layout=layout):
            np.testing.assert_allclose(results[True][0], results[False][0], rtol=0.0, atol=1.0e-4)
            # Torque-free: the COM keeps its velocity up to first-order integration error (0.2 here); a twist
            # read at the articulation origin accelerates it by -(alpha x r + omega x (omega x r)), a drift above 10.
            drift = np.linalg.norm(results[True][1] - com_velocity_0) / np.linalg.norm(com_velocity_0)
            test.assertLess(drift, 0.5)

    model, _ = _build_non_root_free(device, "below_moving_link")
    solver = SolverSteel(model, differentiable=True)
    inputs = {
        "joint_q": model.joint_q.numpy(),
        "joint_qd": model.joint_qd.numpy(),
        "joint_f": np.zeros(model.joint_dof_count, np.float32),
        "joint_target_q": np.zeros(model.control().joint_target_q.shape[0], np.float32),
        "joint_target_qd": np.zeros(model.joint_dof_count, np.float32),
    }
    rng = np.random.default_rng(3)
    wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)

    def loss_of(values, tape=None):
        final, initial, _ = _rollout(model, solver, values, 3, tape=tape)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=max(model.joint_coord_count, model.joint_dof_count),
                inputs=[final.joint_q, wq, final.joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, initial

    tape = wp.Tape()
    loss, initial = loss_of(inputs, tape)
    tape.backward(loss)
    direction = rng.normal(size=model.joint_dof_count).astype(np.float32)
    direction /= np.linalg.norm(direction)
    analytic = float(initial.joint_qd.grad.numpy() @ direction)
    eps = 1.0e-2
    plus = dict(inputs, joint_qd=inputs["joint_qd"] + eps * direction)
    minus = dict(inputs, joint_qd=inputs["joint_qd"] - eps * direction)
    fd = (loss_of(plus)[0].numpy()[0] - loss_of(minus)[0].numpy()[0]) / (2.0 * eps)
    test.assertAlmostEqual(analytic, fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_gradient_matches_finite_difference(test, device):
    steps = 3
    eps = 1.0e-2
    for name, build in _MODELS.items():
        model = build(device)
        solver = SolverSteel(model, differentiable=True)
        inputs = _random_inputs(model, seed=1)
        rng = np.random.default_rng(2)
        wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
        wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)

        def loss_of(values, tape=None, solver=solver, model=model, wq=wq, wqd=wqd):
            final, initial, control = _rollout(model, solver, values, steps, tape=tape)
            loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            with tape if tape is not None else contextlib.nullcontext():
                wp.launch(
                    _weighted_loss,
                    dim=max(model.joint_coord_count, model.joint_dof_count),
                    inputs=[final.joint_q, wq, final.joint_qd, wqd],
                    outputs=[loss],
                    device=device,
                )
            return loss, initial, control

        tape = wp.Tape()
        loss, initial, control = loss_of(inputs, tape)
        tape.backward(loss)
        gradients = {
            "joint_q": initial.joint_q.grad.numpy(),
            "joint_qd": initial.joint_qd.grad.numpy(),
            "joint_f": control.joint_f.grad.numpy(),
            "joint_target_q": control.joint_target_q.grad.numpy(),
            "joint_target_qd": control.joint_target_qd.grad.numpy(),
        }
        joint_type = model.joint_type.numpy()
        q_start = model.joint_q_start.numpy()
        for key, gradient in gradients.items():
            if key.startswith("joint_target") and name != "chain_drives":
                continue
            direction = rng.normal(size=gradient.shape[0]).astype(np.float32)
            if key == "joint_q":
                for joint in np.flatnonzero(joint_type == newton.JointType.FREE):
                    direction[q_start[joint] + 3 : q_start[joint] + 7] = 0.0
                for joint in np.flatnonzero(joint_type == newton.JointType.BALL):
                    direction[q_start[joint] : q_start[joint] + 4] = 0.0
            direction /= np.linalg.norm(direction)
            plus = dict(inputs, **{key: inputs[key] + eps * direction})
            minus = dict(inputs, **{key: inputs[key] - eps * direction})
            fd = (loss_of(plus)[0].numpy()[0] - loss_of(minus)[0].numpy()[0]) / (2.0 * eps)
            analytic = float(gradient @ direction)
            with test.subTest(model=name, input=key):
                test.assertAlmostEqual(analytic, fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_gradient_matches_analytic_pendulum(test, device):
    # Without gravity a single hinge about its COM has constant generalized inertia.
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.diag([0.02, 0.03, 0.04])))
    builder.add_articulation([builder.add_joint_revolute(-1, body, axis=(0.0, 1.0, 0.0), armature=0.01)])
    model = builder.finalize(device=device, requires_grad=True)
    solver = SolverSteel(model, differentiable=True)
    solver._rigid_body_angular_damping.zero_()
    steps = 10
    inputs = {"joint_q": np.zeros(1, np.float32), "joint_qd": np.zeros(1, np.float32)}
    inputs.update(
        joint_f=np.array([0.5], np.float32),
        joint_target_q=np.zeros(1, np.float32),
        joint_target_qd=np.zeros(1, np.float32),
    )
    tape = wp.Tape()
    final, initial, control = _rollout(model, solver, inputs, steps, tape=tape)
    tape.backward(grads={final.joint_q: wp.ones(1, dtype=float, device=device)})
    # Semi-implicit Euler: q_T = q_0 + T dt qd_0 + dt^2 T(T+1)/2 f / I.
    inertia = 0.03 + 0.01
    np.testing.assert_allclose(initial.joint_qd.grad.numpy(), [steps * _DT], rtol=1.0e-5)
    np.testing.assert_allclose(control.joint_f.grad.numpy(), [_DT**2 * steps * (steps + 1) / 2 / inertia], rtol=1.0e-5)
    np.testing.assert_allclose(initial.joint_q.grad.numpy(), [1.0], rtol=1.0e-6)


def _build_bending_cantilever(device, *, driven_mount, requires_grad=True):
    """Four thin links on 3-axis angular D6 drive springs, held at 0.3 rad by a fixed or a stiffly driven root joint."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    length, radius, links, mount = 0.17, 0.002, 4, 0.3
    segment = length / links
    mass = 1500.0 * math.pi * radius**2 * segment
    inertia = wp.mat33(np.diag([0.5 * mass * radius**2, mass * segment**2 / 12.0, mass * segment**2 / 12.0]))
    bodies = [builder.add_link(mass=mass, inertia=inertia) for _ in range(links)]
    child_xform = wp.transform(wp.vec3(-0.5 * segment, 0.0, 0.0), wp.quat_identity())
    if driven_mount:
        root = builder.add_joint_revolute(
            -1,
            bodies[0],
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity()),
            child_xform=child_xform,
            axis=(0.0, 1.0, 0.0),
            target_ke=200.0,
            target_kd=2.0,
            target_q=mount,
        )
    else:
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), mount)
        root = builder.add_joint_fixed(
            -1, bodies[0], parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), tilt), child_xform=child_xform
        )
    joints = [root]
    bend = [
        newton.ModelBuilder.JointDofConfig(axis=axis, target_ke=2.0e-3, target_kd=2.0e-5, armature=1.0e-7)
        for axis in range(3)
    ]
    for i in range(1, links):
        joints.append(
            builder.add_joint_d6(
                bodies[i - 1],
                bodies[i],
                angular_axes=bend,
                parent_xform=wp.transform(wp.vec3(0.5 * segment, 0.0, 0.0), wp.quat_identity()),
                child_xform=child_xform,
            )
        )
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _quat_mul(a, b):
    """Product of two xyzw quaternions."""
    return np.array(
        [
            a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
            a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
            a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
            a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
        ]
    )


def test_model_parameter_gradients_match_finite_difference(test, device):
    """Tape against central differences for the drive gains and the joint parent frames."""
    steps, eps = 4, 1.0e-2
    scenes = {
        "chain": lambda: _build_chain(device, drives=True),
        "cantilever_fixed_mount": lambda: _build_bending_cantilever(device, driven_mount=False),
        "cantilever_driven_mount": lambda: _build_bending_cantilever(device, driven_mount=True),
    }
    configs = [(name, "implicit", {"differentiable_options": steel.DifferentiableOptions()}) for name in scenes]
    # Augmented drives put part of each gain on the mass-matrix diagonal; drive rows carry it in PGS rows.
    configs.append(("chain", "mirrored_drive_rows", {"drive_mode": "rows"}))
    for scene, mode, options in configs:
        model = scenes[scene]()
        rng = np.random.default_rng(3)
        control = model.control()
        inputs = {
            "joint_q": (model.joint_q.numpy() + 0.2 * rng.normal(size=model.joint_coord_count)).astype(np.float32),
            "joint_qd": rng.normal(size=model.joint_dof_count).astype(np.float32),
            "joint_f": np.zeros(model.joint_dof_count, np.float32),
            "joint_target_q": control.joint_target_q.numpy(),
            "joint_target_qd": control.joint_target_qd.numpy(),
        }
        wq = rng.normal(size=model.joint_coord_count)
        wqd = rng.normal(size=model.joint_dof_count)
        base = {
            name: getattr(model, name).numpy().copy() for name in ("joint_target_ke", "joint_target_kd", "joint_X_p")
        }
        directions = {
            "joint_target_ke": rng.normal(size=model.joint_dof_count) * base["joint_target_ke"],
            "joint_target_kd": rng.normal(size=model.joint_dof_count) * base["joint_target_kd"],
        }
        # The stiff driven mount makes differences of the frames step-size dependent.
        if scene != "cantilever_driven_mount":
            frames = np.zeros_like(base["joint_X_p"])
            for joint, frame in enumerate(base["joint_X_p"]):
                frames[joint, :3] = 0.05 * rng.normal(size=3)
                frames[joint, 3:] = _quat_mul(np.append(0.5 * rng.normal(size=3), 0.0), frame[3:])
            directions["joint_X_p"] = frames

        def loss_of(
            name=None,
            step=0.0,
            tape=None,
            model=model,
            scene=scene,
            options=options,
            inputs=inputs,
            wq=wq,
            wqd=wqd,
            base=base,
            directions=directions,
        ):
            evaluated = scenes[scene]() if tape is None else model
            if name is not None:
                value = base[name] + step * directions[name]
                if name == "joint_X_p":
                    value[:, 3:] /= np.linalg.norm(value[:, 3:], axis=1, keepdims=True)
                getattr(evaluated, name).assign(value.astype(np.float32))
            solver = SolverSteel(evaluated, differentiable=True, **options)
            final, _, _ = _rollout(evaluated, solver, inputs, steps, tape=tape)
            return final, float(wq @ final.joint_q.numpy() + wqd @ final.joint_qd.numpy())

        tape = wp.Tape()
        # Drive rows build no row for a DOF whose gains are both zero, so its gain gradient stays zero; the
        # directions are zero on those DOFs, and the solver says so at the first taped step.
        zero_gain_rows = (
            test.assertWarnsRegex(newton.NewtonWarning, r'joint_target_ke \(drive_mode="rows" builds no drive row')
            if mode == "mirrored_drive_rows"
            else contextlib.nullcontext()
        )
        with zero_gain_rows:
            final, _ = loss_of(tape=tape)
        tape.backward(
            grads={
                final.joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
            }
        )
        for name, direction in directions.items():
            analytic = float(np.sum(getattr(model, name).grad.numpy() * direction))
            fd = (loss_of(name, eps)[1] - loss_of(name, -eps)[1]) / (2.0 * eps)
            tolerance = 1.0e-2 if name == "joint_X_p" else 5.0e-3
            with test.subTest(scene=scene, mode=mode, parameter=name):
                test.assertAlmostEqual(analytic, fd, delta=tolerance * max(abs(fd), 0.1))


def test_linear_damping_matches_default_and_scales_adjoint(test, device):
    """Linear damping matches the default step, and the adjoint carries its ``1 - d dt`` per step."""
    damping, steps = 3.0, 10
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(mass=2.0, inertia=wp.mat33(np.diag([0.08, 0.12, 0.16])))
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    model = builder.finalize(device=device, requires_grad=True)
    solver = SolverSteel(model, differentiable=True)
    solver._rigid_body_angular_damping.zero_()
    solver._rigid_body_linear_damping.fill_(damping)
    inputs = dict(_random_inputs(model, seed=4), joint_f=np.zeros(6, np.float32))
    inputs["joint_qd"][3:] = 0.0
    tape = wp.Tape()
    final, initial, _ = _rollout(model, solver, inputs, steps, tape=tape)
    scale = (1.0 - damping * _DT) ** steps
    np.testing.assert_allclose(final.joint_qd.numpy()[:3], scale * inputs["joint_qd"][:3], rtol=1.0e-5)
    tape.backward(grads={final.joint_qd: wp.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=float, device=device)})
    np.testing.assert_allclose(initial.joint_qd.grad.numpy()[:3], scale, rtol=1.0e-5)

    inputs = _random_inputs(_build_floating_chain(device), seed=5)
    reference_model, model = _build_floating_chain(device, requires_grad=False), _build_floating_chain(device)
    reference_solver = SolverSteel(reference_model, friction_anchor_beta=0.0)
    solver = SolverSteel(model, differentiable=True)
    reference_solver._rigid_body_linear_damping.fill_(damping)
    solver._rigid_body_linear_damping.fill_(damping)
    reference, _, _ = _rollout(reference_model, reference_solver, inputs, 30, rotate=True)
    result, _, _ = _rollout(model, solver, inputs, 30)
    for attribute in ("joint_q", "joint_qd"):
        expected, actual = getattr(reference, attribute).numpy(), getattr(result, attribute).numpy()
        if wp.get_device(device).is_cpu:
            np.testing.assert_array_equal(actual, expected)
        else:
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2.0e-4)

    rng = np.random.default_rng(6)
    wqd = rng.normal(size=model.joint_dof_count).astype(np.float32)
    direction = rng.normal(size=model.joint_dof_count).astype(np.float32)
    direction /= np.linalg.norm(direction)

    def loss_of(joint_qd, tape=None):
        final, initial, _ = _rollout(model, solver, dict(inputs, joint_qd=joint_qd), 3, tape=tape)
        return float(final.joint_qd.numpy() @ wqd), final, initial

    tape = wp.Tape()
    _, final, initial = loss_of(inputs["joint_qd"], tape)
    tape.backward(grads={final.joint_qd: wp.array(wqd, dtype=float, device=device)})
    analytic = float(initial.joint_qd.grad.numpy() @ direction)
    eps = 1.0e-2
    fd = (loss_of(inputs["joint_qd"] + eps * direction)[0] - loss_of(inputs["joint_qd"] - eps * direction)[0]) / (
        2 * eps
    )
    test.assertAlmostEqual(analytic, fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_repeated_backward_is_stable(test, device):
    model = _build_floating_chain(device)
    solver = SolverSteel(model, differentiable=True)
    inputs = _random_inputs(model, seed=3)
    tape = wp.Tape()
    final, initial, _ = _rollout(model, solver, inputs, 5, tape=tape)
    seed_grads = {final.joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)}
    tape.backward(grads=seed_grads)
    first = initial.joint_q.grad.numpy().copy()
    tape.zero()
    tape.backward(grads=seed_grads)
    if wp.get_device(device).is_cpu:
        np.testing.assert_array_equal(initial.joint_q.grad.numpy(), first)
    else:
        # CUDA adjoint atomics accumulate in a nondeterministic order.
        np.testing.assert_allclose(initial.joint_q.grad.numpy(), first, rtol=0.0, atol=1.0e-6 * np.max(np.abs(first)))
    test.assertTrue(np.all(np.isfinite(first)))


# A friction gap limit no contact reaches gives normal rows only.
_CONTACT_OPTIONS = {"friction_anchor_beta": 0.0, "contact_friction_gap_max": -math.inf, "enable_restitution": False}


def _build_box_chain_on_plane(device, *, restitution=0.0, free_box=False, extra_free_box=False, requires_grad=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.0, restitution=restitution)
    base = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    builder.add_shape_box(base, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
    joints = [builder.add_joint_free(parent=-1, child=base)]
    if not free_box:
        link = builder.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, 0.098), wp.quat_identity()))
        builder.add_shape_box(link, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
        joints.append(
            builder.add_joint_revolute(
                base,
                link,
                parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
                armature=0.01,
            )
        )
    builder.add_articulation(joints)
    if extra_free_box:
        box = builder.add_link(xform=wp.transform(wp.vec3(1.5, 0.0, 0.098), wp.quat_identity()))
        builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
        builder.add_articulation([builder.add_joint_free(parent=-1, child=box)])
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _contact_rollout(model, pipeline, inputs, steps, *, differentiable, use_contacts=True, tape=None):
    """Collide every step outside the tape; return the loss inputs and per-step contact counts."""
    solver = SolverSteel(model, differentiable=differentiable, iterations=8, **_CONTACT_OPTIONS)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    contacts = pipeline.contacts()
    counts = []
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        counts.append(int(contacts.rigid_contact_count.numpy()[0]))
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts if use_contacts else None, _DT)
    return states, control, counts


def _contact_inputs(model):
    rng = np.random.default_rng(0)
    return {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
    }


def test_contact_forward_matches_default(test, device):
    model = _build_box_chain_on_plane(device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    inputs = _contact_inputs(model)
    reference_model = _build_box_chain_on_plane(device, requires_grad=False)
    reference, _, reference_counts = _contact_rollout(reference_model, pipeline, inputs, 20, differentiable=False)
    result, _, counts = _contact_rollout(model, pipeline, inputs, 20, differentiable=True)
    test.assertEqual(counts, reference_counts)
    test.assertGreater(min(counts), 0)
    for attribute in ("joint_q", "joint_qd", "body_q", "body_qd"):
        expected = getattr(reference[-1], attribute).numpy()
        actual = getattr(result[-1], attribute).numpy()
        with test.subTest(attribute=attribute):
            # The default sweep recomputes J v every iteration and rounds differently.
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-5)


def test_articulated_depenetration_clamp_matches_default(test, device):
    """The max depenetration velocity bounds articulated contact rows as in the default step."""
    inputs = _contact_inputs(_build_box_chain_on_plane(device))
    # 1 cm of penetration, so the Baumgarte term exceeds the clamp.
    inputs["joint_q"][2] -= 0.008
    inputs["joint_qd"][:] = 0.0
    results = {}
    for differentiable, clamp in ((False, None), (False, 0.02), (True, 0.02)):
        model = _build_box_chain_on_plane(device, requires_grad=differentiable)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        solver = SolverSteel(model, differentiable=differentiable, iterations=8, **_CONTACT_OPTIONS)
        if clamp is not None:
            solver._rigid_body_max_depenetration_velocity.fill_(clamp)
        states = [model.state(requires_grad=True) for _ in range(4)]
        states[0].joint_q.assign(inputs["joint_q"])
        states[0].joint_qd.assign(inputs["joint_qd"])
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        contacts = pipeline.contacts()
        for k in range(3):
            pipeline.collide(states[k], contacts)
            solver.step(states[k], states[k + 1], model.control(), contacts, _DT)
        results[differentiable, clamp] = states[-1].joint_qd.numpy()
    test.assertGreater(float(np.abs(results[False, None] - results[False, 0.02]).max()), 1.0e-2)
    np.testing.assert_allclose(results[True, 0.02], results[False, 0.02], rtol=0.0, atol=1.0e-5)


def test_contact_gradient_matches_finite_difference(test, device):
    model = _build_box_chain_on_plane(device)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    inputs = _contact_inputs(model)
    steps = 5
    eps = 1.0e-3
    rng = np.random.default_rng(6)
    wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)

    def loss_of(values, *, tape=None, use_contacts=True):
        states, control, counts = _contact_rollout(
            model, pipeline, values, steps, differentiable=True, use_contacts=use_contacts, tape=tape
        )
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=max(model.joint_coord_count, model.joint_dof_count),
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, states, control, counts

    gradients = {}
    for use_contacts in (True, False):
        tape = wp.Tape()
        loss, states, control, counts = loss_of(inputs, tape=tape, use_contacts=use_contacts)
        tape.backward(loss)
        gradients[use_contacts] = {
            "joint_q": states[0].joint_q.grad.numpy(),
            "joint_qd": states[0].joint_qd.grad.numpy(),
            "joint_f": control.joint_f.grad.numpy(),
        }
        if use_contacts:
            nominal_counts = counts
            # Every row stays active, which keeps the FD interval off active-set kinks.
            for state in states[1:]:
                rows = state._steel_differentiable_buffers.contacts
                count = int(rows.row_count.numpy()[0])
                test.assertGreater(float(np.min(rows.impulses[-1].numpy()[0, :count])), 1.0e-5)
    for key, gradient in gradients[True].items():
        direction = rng.normal(size=gradient.shape[0]).astype(np.float32)
        if key == "joint_q":
            direction[3:7] = 0.0
        direction /= np.linalg.norm(direction)
        plus_loss, _, _, plus_counts = loss_of(dict(inputs, **{key: inputs[key] + eps * direction}))
        minus_loss, _, _, minus_counts = loss_of(dict(inputs, **{key: inputs[key] - eps * direction}))
        fd = (plus_loss.numpy()[0] - minus_loss.numpy()[0]) / (2.0 * eps)
        analytic = float(gradient @ direction)
        with test.subTest(input=key):
            # The local derivative holds the contact set fixed.
            test.assertEqual(plus_counts, nominal_counts)
            test.assertEqual(minus_counts, nominal_counts)
            test.assertAlmostEqual(analytic, fd, delta=3.0e-3 * max(1.0, abs(fd)))

    # The contact solve changes the gradient.
    with_contacts = np.concatenate(list(gradients[True].values()))
    without_contacts = np.concatenate(list(gradients[False].values()))
    test.assertGreater(np.linalg.norm(with_contacts - without_contacts), 0.1 * np.linalg.norm(with_contacts))


def _build_slider_on_plane(device, requires_grad=True):
    """Sphere on a prismatic x/y/z chain resting on a plane: one contact with one friction pair."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    inertia = wp.mat33(np.eye(3) * 0.01)
    link_x = builder.add_link(mass=1.0, inertia=inertia)
    link_y = builder.add_link(mass=0.5, inertia=inertia)
    link_z = builder.add_link(mass=0.3, xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    builder.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
    joints = [
        builder.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
        builder.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
        builder.add_joint_prismatic(
            link_y,
            link_z,
            axis=(0.0, 0.0, 1.0),
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()),
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def test_gradient_view_keeps_pool_alive(test, device):
    """A step buffer's gradient view keeps its pool's storage alive after the buffer set is released."""
    model = _build_slider_on_plane(device)
    solver = SolverSteel(model, differentiable=True, iterations=8, **_CONTACT_OPTIONS)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    state_in, state_out = model.state(requires_grad=True), model.state(requires_grad=True)
    contacts = pipeline.contacts()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, model.control(), contacts, _DT)
    buffers = state_out._steel_differentiable_buffers
    storage = weakref.ref(buffers.gradients.buffer)
    # A tape holds arrays like this one; backward accumulates into its gradient.
    body_q = buffers.body_q
    del buffers, state_out, state_in, solver, contacts, pipeline
    gc.collect()
    test.assertIsNotNone(storage())
    body_q.grad.zero_()


def test_friction_gradient_matches_finite_difference(test, device):
    model = _build_slider_on_plane(device)
    reference_model = _build_slider_on_plane(device, requires_grad=False)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    steps = 5
    eps = 1.0e-3
    rng = np.random.default_rng(7)
    wq = wp.array(rng.normal(size=3).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=3).astype(np.float32), device=device)
    options = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}

    def rollout(values, *, differentiable, tape=None):
        stepped = model if differentiable else reference_model
        solver = SolverSteel(stepped, differentiable=differentiable, iterations=8, **options)
        states = [stepped.state(requires_grad=True) for _ in range(steps + 1)]
        states[0].joint_qd.assign(values["joint_qd"])
        states[0].joint_q.assign(values["joint_q"])
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        control.joint_f.assign(values["joint_f"])
        contacts = pipeline.contacts()
        for k in range(steps):
            pipeline.collide(states[k], contacts)
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=3,
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, states, control

    # Coulomb budget mu * m_sphere * g is about 22 N: 2 N sticks, 60 N slides.
    for regime, push in (("stick", 2.0), ("slide", 60.0)):
        inputs = {
            "joint_q": np.zeros(3, np.float32),
            "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
            "joint_f": np.array([push, 0.4 * push, 0.0], np.float32),
        }
        _, reference, _ = rollout(inputs, differentiable=False)
        tape = wp.Tape()
        loss, states, control = rollout(inputs, differentiable=True, tape=tape)
        tape.backward(loss)
        with test.subTest(regime=regime, check="forward"):
            np.testing.assert_allclose(states[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy(), atol=1.0e-6)
        for state in states[1:]:
            rows = state._steel_differentiable_buffers.contacts
            impulse = rows.impulses[-1].numpy()[0, :3]
            budget = 0.5 * impulse[0]
            tangential = np.hypot(impulse[1], impulse[2])
            with test.subTest(regime=regime, check="regime"):
                if regime == "stick":
                    test.assertLess(tangential, 0.9 * budget)
                else:
                    test.assertAlmostEqual(tangential, budget, delta=1.0e-5 * budget)
        gradients = {
            "joint_q": states[0].joint_q.grad.numpy(),
            "joint_qd": states[0].joint_qd.grad.numpy(),
            "joint_f": control.joint_f.grad.numpy(),
        }
        for key, gradient in gradients.items():
            direction = rng.normal(size=3).astype(np.float32)
            direction /= np.linalg.norm(direction)
            plus = rollout(dict(inputs, **{key: inputs[key] + eps * direction}), differentiable=True)[0]
            minus = rollout(dict(inputs, **{key: inputs[key] - eps * direction}), differentiable=True)[0]
            fd = (plus.numpy()[0] - minus.numpy()[0]) / (2.0 * eps)
            with test.subTest(regime=regime, input=key):
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_substeps_gradient_matches_finite_difference(test, device):
    """substeps=2: a taped step records both substeps. The production forward equals the default substep loop
    bitwise, and the tape matches central differences of that loop in the stick and slide regimes."""
    model = _build_slider_on_plane(device)
    reference_model = _build_slider_on_plane(device, requires_grad=False)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    steps = 3
    eps = 1.0e-3
    rng = np.random.default_rng(11)
    wq = wp.array(rng.normal(size=3).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=3).astype(np.float32), device=device)
    options = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None, "iterations": 8, "substeps": 2}
    forwards = {
        "production": steel.DifferentiableOptions(forward="production", implicit_regularization=1.0e-6),
        "mirrored": _MIRRORED,
    }

    def rollout(values, *, forward=None, tape=None):
        stepped = model if forward else reference_model
        if forward:
            solver = SolverSteel(stepped, differentiable=True, differentiable_options=forwards[forward], **options)
        else:
            solver = SolverSteel(stepped, **options)
        states = [stepped.state(requires_grad=forward is not None) for _ in range(steps + 1)]
        states[0].joint_qd.assign(values["joint_qd"])
        states[0].joint_q.assign(values["joint_q"])
        newton.eval_fk(stepped, states[0].joint_q, states[0].joint_qd, states[0])
        control = stepped.control()
        control.joint_f.assign(values["joint_f"])
        contacts = pipeline.contacts()
        for k in range(steps):
            pipeline.collide(states[k], contacts)
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=3,
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, states, control

    for regime, push in (("stick", 2.0), ("slide", 60.0)):
        inputs = {
            "joint_q": np.zeros(3, np.float32),
            "joint_qd": np.array([0.02, -0.01, 0.0], np.float32),
            "joint_f": np.array([push, 0.4 * push, 0.0], np.float32),
        }
        _, reference, _ = rollout(inputs)
        directions = {}
        fds = {}
        for key in ("joint_q", "joint_qd", "joint_f"):
            direction = rng.normal(size=3).astype(np.float32)
            direction /= np.linalg.norm(direction)
            plus = rollout(dict(inputs, **{key: inputs[key] + eps * direction}))[0]
            minus = rollout(dict(inputs, **{key: inputs[key] - eps * direction}))[0]
            directions[key] = direction
            fds[key] = (plus.numpy()[0] - minus.numpy()[0]) / (2.0 * eps)
        for forward in forwards:
            tape = wp.Tape()
            loss, states, control = rollout(inputs, forward=forward, tape=tape)
            tape.backward(loss)
            with test.subTest(regime=regime, forward=forward, check="forward"):
                if forward == "production":
                    np.testing.assert_array_equal(states[-1].joint_q.numpy(), reference[-1].joint_q.numpy())
                    np.testing.assert_array_equal(states[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy())
                else:
                    np.testing.assert_allclose(states[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy(), atol=1.0e-6)
            gradients = {
                "joint_q": states[0].joint_q.grad.numpy(),
                "joint_qd": states[0].joint_qd.grad.numpy(),
                "joint_f": control.joint_f.grad.numpy(),
            }
            for key, gradient in gradients.items():
                fd = fds[key]
                # Float32 rounding of the loss gives about 1e-4 of noise in each difference quotient; the bound
                # stays below the smallest nonzero difference quotient (about 2e-3), so a dropped substep fails.
                with test.subTest(regime=regime, forward=forward, input=key):
                    test.assertAlmostEqual(float(gradient @ directions[key]), fd, delta=5.0e-4 + 2.0e-3 * abs(fd))


def test_substeps_shared_contact_batch_requires_untaped_steps(test, device):
    """Propagation substeps that share one contact batch run untaped but raise on a taped step."""
    model = _build_slider_on_plane(device)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=steel.DifferentiableOptions(forward="production"),
        substeps=2,
        articulated_contact_response="propagation",
        propagation_same_articulation_rows=True,
        **{**_CONTACT_OPTIONS, "contact_friction_gap_max": None},
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    contacts = pipeline.contacts()
    state_in, state_out = model.state(requires_grad=True), model.state(requires_grad=True)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, model.control(), contacts, _DT)
    with test.assertRaisesRegex(ValueError, "share one contact batch"), wp.Tape():
        solver.step(state_in, state_out, model.control(), contacts, _DT)


@wp.kernel
def _body_height_loss(body_q: wp.array[wp.transform], target: wp.vec3, loss: wp.array[float]):
    delta = wp.transform_get_translation(body_q[0]) - target
    loss[0] = wp.dot(delta, delta)


def test_sphere_multistep_gradient_flow(test, device):
    """Steel counterpart of test_differentiable_contacts.test_multistep_gradient_flow."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 2.0)))
    builder.add_shape_sphere(body=body, radius=0.5)
    builder.add_ground_plane()
    model = builder.finalize(device=device, requires_grad=True)
    pipeline = newton.CollisionPipeline(model, broad_phase="explicit", soft_contact_gap=10.0, requires_grad=True)
    substeps = 4
    dt = 1.0 / 60.0 / substeps
    target = wp.vec3(0.0, 0.0, 5.0)

    def loss_of(height, tape=None):
        solver = SolverSteel(model, differentiable=True, **_CONTACT_OPTIONS)
        states = [model.state(requires_grad=True) for _ in range(substeps + 1)]
        q = states[0].joint_q.numpy()
        q[2] = height
        states[0].joint_q.assign(q)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        contacts = pipeline.contacts()
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        counts = []
        for k in range(substeps):
            pipeline.collide(states[k], contacts)
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], None, contacts, dt)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(_body_height_loss, dim=1, inputs=[states[-1].body_q, target], outputs=[loss], device=device)
        return loss, states, counts

    tape = wp.Tape()
    loss, states, counts = loss_of(2.0, tape)
    tape.backward(loss)
    analytic_dz = float(states[0].joint_q.grad.numpy()[2])
    eps = 1.0e-3
    plus, _, plus_counts = loss_of(2.0 + eps)
    minus, _, minus_counts = loss_of(2.0 - eps)
    fd_dz = (plus.numpy()[0] - minus.numpy()[0]) / (2.0 * eps)
    # As in the SemiImplicit reference, the sphere starts well above the plane.
    test.assertEqual(plus_counts, counts)
    test.assertEqual(minus_counts, counts)
    test.assertLess(analytic_dz, 0.0)
    test.assertAlmostEqual(analytic_dz, fd_dz, delta=1.0e-3 * abs(fd_dz))


def test_sphere_friction_matches_default_and_finite_difference(test, device):
    """Resting sphere sliding to a stop: free rigid-body rows, which the default solves matrix-free."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    reference_model = builder.finalize(device=device, requires_grad=False)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    options = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}
    steps = 5
    rng = np.random.default_rng(8)
    wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
    inputs = {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": np.array([0.5, 0.2, 0.0, 0.0, 0.0, 0.3], np.float32),
        "joint_f": np.zeros(6, np.float32),
    }

    def rollout(values, *, differentiable, tape=None):
        stepped = model if differentiable else reference_model
        solver = SolverSteel(stepped, differentiable=differentiable, iterations=8, **options)
        states = [stepped.state(requires_grad=True) for _ in range(steps + 1)]
        states[0].joint_q.assign(values["joint_q"])
        states[0].joint_qd.assign(values["joint_qd"])
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        control.joint_f.assign(values["joint_f"])
        contacts = pipeline.contacts()
        counts = []
        for k in range(steps):
            pipeline.collide(states[k], contacts)
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=7,
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, states, control, counts

    _, reference, _, reference_counts = rollout(inputs, differentiable=False)
    tape = wp.Tape()
    loss, states, control, counts = rollout(inputs, differentiable=True, tape=tape)
    tape.backward(loss)
    test.assertEqual(counts, reference_counts)
    # The default solves free-body rows matrix-free: same Gauss-Seidel law, different rounding.
    np.testing.assert_allclose(states[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy(), rtol=0.0, atol=1.0e-5)
    np.testing.assert_allclose(states[-1].joint_q.numpy(), reference[-1].joint_q.numpy(), rtol=0.0, atol=1.0e-6)
    gradients = {
        "joint_q": states[0].joint_q.grad.numpy(),
        "joint_qd": states[0].joint_qd.grad.numpy(),
        "joint_f": control.joint_f.grad.numpy(),
    }
    test.assertTrue(all(np.all(np.isfinite(gradient)) for gradient in gradients.values()))
    eps = 1.0e-3
    for key, gradient in gradients.items():
        direction = rng.normal(size=gradient.shape[0]).astype(np.float32)
        if key == "joint_q":
            direction[3:7] = 0.0
        direction /= np.linalg.norm(direction)
        plus = rollout(dict(inputs, **{key: inputs[key] + eps * direction}), differentiable=True)
        minus = rollout(dict(inputs, **{key: inputs[key] - eps * direction}), differentiable=True)
        fd = (plus[0].numpy()[0] - minus[0].numpy()[0]) / (2.0 * eps)
        with test.subTest(input=key):
            test.assertEqual(plus[3], counts)
            test.assertEqual(minus[3], counts)
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def test_repeated_rollouts_reuse_buffers(test, device):
    """One solver and one State list reused across identical rollouts reproduce values and gradients."""
    scenes = {
        "chain_drives": (_MODELS["chain_drives"](device), None, {}),
        "floating_chain": (_MODELS["floating_chain"](device), None, {}),
        "free_body": (_MODELS["free_body"](device), None, {}),
        "box_chain_contacts": (_build_box_chain_on_plane(device), 64, _CONTACT_OPTIONS),
        "slider_friction": (_build_slider_on_plane(device), 16, {**_CONTACT_OPTIONS, "contact_friction_gap_max": None}),
    }
    steps = 6
    for name, (model, contact_max, options) in scenes.items():
        solver = SolverSteel(model, differentiable=True, **options)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=contact_max) if contact_max else None
        contacts = pipeline.contacts() if pipeline else None
        states = [model.state(requires_grad=True) for _ in range(steps + 1)]
        control = model.control()
        q0, qd0 = _initial_state(model, seed=9) if contact_max is None else (model.joint_q.numpy(), None)
        rng = np.random.default_rng(10)
        qd0 = (0.05 * rng.normal(size=model.joint_dof_count)).astype(np.float32) if qd0 is None else qd0
        control.joint_f.assign((rng.normal(size=model.joint_dof_count)).astype(np.float32))
        tape = wp.Tape()
        results = []
        for _rollout in range(3):
            states[0].joint_q.assign(q0)
            states[0].joint_qd.assign(qd0)
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            tape.reset()
            for k in range(steps):
                if pipeline:
                    pipeline.collide(states[k], contacts)
                with tape:
                    solver.step(states[k], states[k + 1], control, contacts, _DT)
            tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
            results.append(
                (
                    states[-1].joint_q.numpy().copy(),
                    states[0].joint_q.grad.numpy().copy(),
                    control.joint_f.grad.numpy().copy(),
                )
            )
            tape.zero()
        for rollout in results[1:]:
            for index, (expected, actual) in enumerate(zip(results[0], rollout, strict=True)):
                with test.subTest(scene=name, output=index):
                    test.assertTrue(np.all(np.isfinite(actual)))
                    if index == 0 or wp.get_device(device).is_cpu:
                        np.testing.assert_array_equal(actual, expected)
                    else:
                        # CUDA adjoint atomics accumulate in a nondeterministic order.
                        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-6 * np.max(np.abs(expected)))


def test_restitution_bounce_matches_default_and_finite_difference(test, device):
    """A sphere bounces (e = 0.5) at the same step in every FD sample; the firing step is the nonsmooth event."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, restitution=0.5)
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.15), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    reference_model = builder.finalize(device=device, requires_grad=False)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
    options = {"friction_anchor_beta": 0.0, "enable_restitution": True, "iterations": 8}
    steps = 20
    dt = 1.0 / 240.0
    wq = wp.array(np.array([1.0, 0.5, 2.0, 0.0, 0.0, 0.0, 0.0], np.float32), device=device)
    wqd = wp.array(np.array([0.3, 0.2, 1.0, 0.1, 0.1, 0.1], np.float32), device=device)
    qd0 = np.array([0.3, 0.0, -2.0, 0.0, 0.0, 0.0], np.float32)

    def rollout(qd, *, differentiable, tape=None):
        stepped = model if differentiable else reference_model
        # The loss reads state gradients only; restitution coefficients get no gradient here.
        backward = {"differentiable_options": _MIRRORED_STATE_GRADIENTS} if differentiable else {}
        solver = SolverSteel(stepped, differentiable=differentiable, **options, **backward)
        states = [stepped.state(requires_grad=True) for _ in range(steps + 1)]
        states[0].joint_qd.assign(qd)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        contacts = pipeline.contacts()
        fired = []
        for k in range(steps):
            pipeline.collide(states[k], contacts)
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], None, contacts, dt)
            if differentiable:
                rows = states[k + 1]._steel_differentiable_buffers.contacts
                count = int(rows.row_count.numpy()[0])
                if not np.array_equal(rows.rhs.numpy()[0, :count], rows.rhs_restituted.numpy()[0, :count]):
                    fired.append(k)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=7,
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, states, fired

    _, reference, _ = rollout(qd0, differentiable=False)
    tape = wp.Tape()
    loss, states, fired = rollout(qd0, differentiable=True, tape=tape)
    tape.backward(loss)
    test.assertEqual(len(fired), 1)
    test.assertGreater(states[-1].joint_qd.numpy()[2], -1.0)
    np.testing.assert_allclose(states[-1].joint_qd.numpy(), reference[-1].joint_qd.numpy(), rtol=0.0, atol=1.0e-5)
    gradient = states[0].joint_qd.grad.numpy()
    rng = np.random.default_rng(11)
    eps = 1.0e-2
    for _trial in range(2):
        direction = rng.normal(size=6).astype(np.float32)
        direction /= np.linalg.norm(direction)
        plus, _, plus_fired = rollout(qd0 + eps * direction, differentiable=True)
        minus, _, minus_fired = rollout(qd0 - eps * direction, differentiable=True)
        test.assertEqual(plus_fired, fired)
        test.assertEqual(minus_fired, fired)
        fd = (plus.numpy()[0] - minus.numpy()[0]) / (2.0 * eps)
        test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_material_combine_matches_default(test, device):
    """A box lands and slides on a plane with unequal per-shape mu and e under every combine mode."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    body = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.12), wp.quat_identity()))
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, restitution=0.8))
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=0.2, restitution=0.4))
    models = {flag: builder.finalize(device=device, requires_grad=flag) for flag in (False, True)}
    pipeline = newton.CollisionPipeline(models[True], rigid_contact_max=8)

    def rollout(differentiable, mode):
        model = models[differentiable]
        solver = SolverSteel(
            model,
            differentiable=differentiable,
            friction_anchor_beta=0.0,
            enable_restitution=True,
            iterations=8,
            friction_combine=mode,
            restitution_combine=mode,
        )
        states = [model.state(requires_grad=differentiable) for _ in range(31)]
        states[0].joint_qd.assign(np.array([2.0, 0.0, -2.0, 0.0, 0.0, 0.0], np.float32))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        contacts = pipeline.contacts()
        for k in range(30):
            pipeline.collide(states[k], contacts)
            solver.step(states[k], states[k + 1], None, contacts, 1.0 / 240.0)
        return states[-1].joint_qd.numpy()

    results = {}
    for mode in ("average", "min", "multiply", "max"):
        with test.subTest(mode=mode):
            results[mode] = rollout(False, mode)
            np.testing.assert_allclose(rollout(True, mode), results[mode], rtol=0.0, atol=1.0e-5)
    test.assertGreater(abs(results["max"][0] - results["min"][0]), 0.05)
    test.assertGreater(abs(results["max"][2] - results["min"][2]), 0.05)


def _build_free_shape(device, shape, *, restitution=0.0, requires_grad=True):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, density=1000.0, restitution=restitution)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_link(mass=0.0)
    if shape == "box":
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    else:
        builder.add_shape_sphere(body, radius=0.1, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    return builder.finalize(device=device, requires_grad=requires_grad)


def _free_body_rollout(model, solver, q0, qd0, steps, dt, contacts=None, tape=None):
    """Collide every step unless contacts are given (then they are reused, frozen)."""
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(np.asarray(q0, np.float32))
    states[0].joint_qd.assign(np.asarray(qd0, np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    frozen = contacts if contacts is not None else [pipeline.contacts() for _ in range(steps)]
    for k in range(steps):
        if contacts is None:
            pipeline.collide(states[k], frozen[k])
        # ``with tape`` exits the tape even when the step raises, so a failing test leaves no active tape behind.
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], None, frozen[k], dt)
    return states, frozen


def _velocity_jacobians(model, options, q0, qd0, dt):
    """Tape and central-FD Jacobians of joint_qd after one step w.r.t. initial joint_qd (contacts frozen)."""
    device = model.device
    solver = SolverSteel(model, differentiable=True, **options)
    _, contacts = _free_body_rollout(model, solver, q0, qd0, 1, dt)
    tape_jacobian = np.zeros((6, 6))
    for row in range(6):
        tape = wp.Tape()
        states, _ = _free_body_rollout(model, solver, q0, qd0, 1, dt, contacts, tape)
        seed = np.zeros(6, np.float32)
        seed[row] = 1.0
        tape.backward(grads={states[1].joint_qd: wp.array(seed, dtype=float, device=device)})
        tape_jacobian[row] = states[0].joint_qd.grad.numpy()
    fd_jacobian = np.zeros((6, 6))
    for column in range(6):
        step = np.zeros(6, np.float32)
        step[column] = 3.0e-3
        plus = _free_body_rollout(model, solver, q0, qd0 + step, 1, dt, contacts)[0][1].joint_qd.numpy()
        minus = _free_body_rollout(model, solver, q0, qd0 - step, 1, dt, contacts)[0][1].joint_qd.numpy()
        fd_jacobian[:, column] = (plus.astype(np.float64) - minus) / 6.0e-3
    return tape_jacobian, fd_jacobian


def test_sliding_box_velocity_jacobian(test, device):
    """Four sliding friction pairs: every entry, including rotational couplings, matches FD."""
    model = _build_free_shape(device, "box")
    q0 = [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 1.0]
    qd0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    options = {"friction_anchor_beta": 0.0, "iterations": 12}
    tape_jacobian, fd_jacobian = _velocity_jacobians(model, options, q0, qd0, 1.0 / 240.0)
    np.testing.assert_allclose(tape_jacobian, fd_jacobian, rtol=0.0, atol=2.0e-3)
    # Rolling-free sliding: Coulomb gives d(vx)/d(vz0) = mu and no induced spin.
    test.assertAlmostEqual(fd_jacobian[0, 2], 0.5, delta=1.0e-3)


def test_frictional_impact_matches_default(test, device):
    """A sphere hitting the plane with tangential velocity rebounds as in the default matrix-free solve."""
    q0 = [0.0, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0]
    qd0 = np.array([0.3, 0.0, -1.0, 0.0, 0.0, 0.0], np.float32)
    dt = 1.0 / 240.0
    results = {}
    for differentiable in (False, True):
        model = _build_free_shape(device, "sphere", restitution=0.5, requires_grad=differentiable)
        solver = SolverSteel(model, differentiable=differentiable, friction_anchor_beta=0.0)
        results[differentiable] = _free_body_rollout(model, solver, q0, qd0, 12, dt)[0][-1].joint_qd.numpy()
    test.assertGreater(results[True][2], 0.0)
    test.assertGreater(abs(results[True][4]), 1.0)
    np.testing.assert_allclose(results[True], results[False], rtol=0.0, atol=1.0e-6)
    model = _build_free_shape(device, "sphere", restitution=0.5)
    # The Jacobian is a state gradient: check no model-array gradients (restitution coefficients get none here).
    tape_jacobian, fd_jacobian = _velocity_jacobians(
        model,
        {"friction_anchor_beta": 0.0, "differentiable_options": _MIRRORED_STATE_GRADIENTS},
        [0.0, 0.0, 0.102, 0, 0, 0, 1],
        qd0,
        dt,
    )
    np.testing.assert_allclose(tape_jacobian, fd_jacobian, rtol=0.0, atol=2.0e-3)


def test_frictionless_mode_matches_default(test, device):
    """Shapes with ShapeFrictionMode.NONE slide without friction, on free and articulated contact rows."""
    q0 = [0.0, 0.0, 0.099, 0.0, 0.0, 0.0, 1.0]
    qd0 = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)
    for scene in ("free_box", "box_chain"):
        results = {}
        for differentiable in (False, True):
            if scene == "free_box":
                model = _build_free_shape(device, "box", requires_grad=differentiable)
            else:
                model = _build_box_chain_on_plane(device, requires_grad=differentiable)
                model.shape_material_mu.fill_(0.5)
            model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.NONE))
            solver = SolverSteel(model, differentiable=differentiable, friction_anchor_beta=0.0)
            start = model.joint_q.numpy().copy()
            start[:7] = q0
            velocity = np.zeros(model.joint_dof_count, np.float32)
            velocity[:6] = qd0
            results[differentiable] = _free_body_rollout(model, solver, start, velocity, 6, _DT)[0][-1].joint_qd.numpy()
        with test.subTest(scene=scene):
            test.assertAlmostEqual(float(results[False][0]), 0.5, delta=1.0e-3)
            np.testing.assert_allclose(results[True], results[False], rtol=0.0, atol=1.0e-5)


def test_contact_law_options(test, device):
    """Shared anchors, the default patch friction and runtime depenetration clamps follow the default."""
    q0 = [0.0, 0.0, 0.09, 0.0, 0.0, 0.0, 1.0]
    qd0 = np.array([0.4, 0.1, 0.0, 0.0, 0.0, 0.2], np.float32)
    cases = (
        ({"friction_anchor_beta": 0.0, "contact_shared_anchor": True}, None),
        ({"friction_anchor_beta": 0.0, "contact_friction_shared_anchor": True}, None),
        ({"friction_anchor_beta": 0.0}, 0.05),
        # An omitted friction_anchor_beta selects the default persistent patch friction.
        ({}, None),
    )
    for options, clamp in cases:
        results = {}
        for differentiable in (False, True):
            model = _build_free_shape(device, "box", requires_grad=differentiable)
            solver = SolverSteel(model, differentiable=differentiable, **options)
            if clamp is not None:
                solver._rigid_body_max_depenetration_velocity.fill_(clamp)
            results[differentiable] = _free_body_rollout(model, solver, q0, qd0, 4, _DT)[0][-1]
        with test.subTest(options=options, clamp=clamp):
            np.testing.assert_allclose(
                results[True].joint_qd.numpy(), results[False].joint_qd.numpy(), rtol=0.0, atol=1.0e-5
            )
            if clamp is not None:
                # The 1 cm penetration recovers at the clamped speed.
                test.assertAlmostEqual(float(results[True].joint_qd.numpy()[2]), clamp, delta=1.0e-3)


def test_contact_hertz_bias_matches_default(test, device):
    """contact_hertz=30: the differentiable contact bias uses the default step's frequency factor, not baumgarte.

    A free box starts 8 mm deep with frozen contacts. The mirrored forward must equal the default step, and the tape
    derivative of a velocity loss with respect to the start pose must match central differences of the default step.
    """
    dt = 1.0 / 120.0
    q0 = np.array([0.0, 0.0, 0.092, 0.0, 0.0, 0.0, 1.0], np.float32)
    qd0 = np.array([0.2, 0.0, -0.3, 0.0, 0.0, 0.0], np.float32)
    weights = np.array([0.3, 0.2, 1.0, 0.1, -0.2, 0.05])
    options = {"friction_anchor_beta": 0.0, "enable_restitution": False, "iterations": 16, "contact_hertz": 30.0}
    model = _build_free_shape(device, "box", requires_grad=False)
    solver = SolverSteel(model, **options)
    _, contacts = _free_body_rollout(model, solver, q0, qd0, 1, dt)

    def loss(q):
        return float(_free_body_rollout(model, solver, q, qd0, 1, dt, contacts)[0][1].joint_qd.numpy() @ weights)

    reference = _free_body_rollout(model, solver, q0, qd0, 1, dt, contacts)[0][1].joint_qd.numpy()
    step = np.array([0.0, 0.0, 1.0e-3, 0.0, 0.0, 0.0, 0.0], np.float32)
    fd = (loss(q0 + step) - loss(q0 - step)) / 2.0e-3
    # The contact bias -beta phi / dt dominates: beta from contact_hertz is about twice baumgarte here.
    test.assertLess(fd, -30.0)
    # The derivative read is a state gradient: check no model-array gradients; the barrier adjoint gives no
    # friction-coefficient gradient, so it says so instead of warning.
    cases = (
        ("mirrored", "unrolled", {"checked_parameters": ()}),
        ("mirrored", "implicit", {"implicit_regularization": 1.0e-6, "checked_parameters": ()}),
        ("mirrored", "barrier", {"checked_parameters": (), "friction_gradients": False}),
        ("production", "implicit", {"implicit_regularization": 1.0e-6, "checked_parameters": ()}),
    )
    for forward, adjoint, extra in cases:
        taped_model = _build_free_shape(device, "box")
        taped = SolverSteel(
            taped_model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint=adjoint, forward=forward, **extra),
            **options,
        )
        tape = wp.Tape()
        states, _ = _free_body_rollout(taped_model, taped, q0, qd0, 1, dt, contacts, tape)
        tape.backward(grads={states[1].joint_qd: wp.array(weights.astype(np.float32), dtype=float, device=device)})
        derivative = float(states[0].joint_q.grad.numpy()[2])
        with test.subTest(forward=forward, adjoint=adjoint):
            np.testing.assert_allclose(states[1].joint_qd.numpy(), reference, rtol=0.0, atol=1.0e-5)
            # Float32 central differences of a loss near 1 with a 1 mm step carry about 1e-4 relative noise;
            # the baumgarte bias was 55 % off.
            test.assertAlmostEqual(derivative, fd, delta=1.0e-3 * abs(fd))
    # Joint-limit rows keep baumgarte under contact_hertz, as the default step does.
    limit_options = {"iterations": 12, "enable_joint_limits": True, "contact_hertz": 30.0}
    model = _build_limited_chain(device, requires_grad=False)
    reference = _limited_rollout(model, SolverSteel(model, **limit_options), _LIMIT_FORCE, 40)[0][-1]
    model = _build_limited_chain(device)
    result = _limited_rollout(model, SolverSteel(model, differentiable=True, **limit_options), _LIMIT_FORCE, 40)[0][-1]
    np.testing.assert_allclose(result.joint_q.numpy(), reference.joint_q.numpy(), rtol=0.0, atol=1.0e-5)


def test_isotropic_friction_orientation_gradient(test, device):
    """An offset sphere sticking under an isotropic tangent block: the tangent-direction pose derivative matches FD."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_link(
        mass=1.0,
        inertia=wp.mat33(np.diag([2.0, 1.0, 2.0])),
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.99), wp.quat_identity()),
    )
    cfg = newton.ModelBuilder.ShapeConfig(mu=2.0, density=0.0, restitution=0.0)
    builder.add_shape_sphere(body, radius=1.0, xform=wp.transform(wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()), cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=body)])
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    solver = SolverSteel(
        model,
        differentiable=True,
        friction_anchor_beta=0.0,
        iterations=1,
        baumgarte=0.0,
        cfm=0.0,
        enable_restitution=False,
    )
    solver._rigid_body_angular_damping.zero_()
    q0 = model.joint_q.numpy().copy()
    qd0 = np.array([0.2, 0.3, -0.5, 0.0, 0.0, 0.0], np.float32)
    initial = model.state()
    initial.joint_q.assign(q0)
    newton.eval_fk(model, initial.joint_q, initial.joint_qd, initial)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
    contacts = pipeline.contacts()
    pipeline.collide(initial, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)

    def run(theta, seed=None):
        state, output = model.state(requires_grad=True), model.state(requires_grad=True)
        q = q0.copy()
        q[3:7] = [np.sin(theta / 2), 0.0, 0.0, np.cos(theta / 2)]
        state.joint_q.assign(q)
        state.joint_qd.assign(qd0)
        tape = wp.Tape()
        with tape:
            solver.step(state, output, None, contacts, 0.01)
        if seed is None:
            return output.joint_qd.numpy().astype(np.float64)
        tape.backward(grads={output.joint_qd: wp.array(seed, dtype=float, device=device)})
        direction = np.array([0, 0, 0, 0.5 * np.cos(theta / 2), 0, 0, -0.5 * np.sin(theta / 2)])
        return float(state.joint_q.grad.numpy() @ direction)

    # At theta = 0 the pair sticks strictly inside its cone with a 2I tangent block, so FD is smooth.
    for theta in (0.0, 0.05):
        tape_derivative = np.array([run(theta, np.eye(6, dtype=np.float32)[j]) for j in range(6)])
        fd = (run(theta + 3.0e-3) - run(theta - 3.0e-3)) / 6.0e-3
        with test.subTest(theta=theta):
            test.assertGreater(abs(fd[1]), 5.0e-3)
            np.testing.assert_allclose(tape_derivative, fd, rtol=0.0, atol=1.0e-4)


def _pair_sweep(device, a, c, d, rhs, seed=(0.0, 1.0, 0.0)):
    """One sweep over a normal row and its friction pair; return impulses and the tangent-block gradients."""

    def array(values, dtype=float):
        return wp.array(np.asarray(values), dtype=dtype, device=device, requires_grad=True)

    diag = array([[1.0, a, d]])
    matrix = array([[[1.0, 0.0, 0.0], [0.0, a, c], [0.0, c, d]]])
    bias = array([rhs])
    residuals = wp.zeros((1, 3), device=device, requires_grad=True)
    impulses = wp.zeros((1, 3), device=device, requires_grad=True)
    row_type = [[PGS_CONSTRAINT_TYPE_CONTACT, PGS_CONSTRAINT_TYPE_FRICTION, PGS_CONSTRAINT_TYPE_FRICTION]]
    tape = wp.Tape()
    with tape:
        wp.launch(
            _dense_pgs_sweep,
            dim=1,
            inputs=[
                array([3], int),
                diag,
                matrix,
                bias,
                array(row_type, int),
                array([[-1, 0, 0]], int),
                array([[1.0, 1.0, 1.0]]),
                array([[1.0, 1.0, 1.0]]),
                0,
                1.0,
                0,
                0,
                array([[0, 0, 0]], int),
                *(array([[0.0]]) for _ in range(4)),
                array([[0.0, 0.0, 0.0]]),
            ],
            outputs=[residuals, wp.zeros((1, 3), device=device), impulses],
            device=device,
        )
    tape.backward(grads={impulses: array([seed])})
    matrix_grad, diag_grad = matrix.grad.numpy()[0], diag.grad.numpy()[0]
    block_grad = [diag_grad[1], matrix_grad[1, 2] + matrix_grad[2, 1], diag_grad[2]]
    return impulses.numpy()[0], np.array([*block_grad, *bias.grad.numpy()[0, 1:]], np.float64)


def test_friction_pair_off_diagonal_gradient(test, device):
    """One sweep over a normal row and its friction pair: the tangent off-diagonal derivative matches FD."""
    eps = 1.0e-3
    for a, c, d in ((1.0, 0.0, 1.0), (1.0, 0.2, 2.0)):
        for rhs in ((-1.0, 0.2, 0.3), (-1.0, 2.0, 3.0)):
            with test.subTest(block=(a, c, d), rhs=rhs):
                plus = _pair_sweep(device, a, c + eps, d, rhs)[0][1]
                minus = _pair_sweep(device, a, c - eps, d, rhs)[0][1]
                fd = (float(plus) - float(minus)) / (2.0 * eps)
                test.assertGreater(abs(fd), 0.03)
                test.assertAlmostEqual(_pair_sweep(device, a, c, d, rhs)[1][1], fd, delta=2.0e-4)


def test_friction_pair_gradient_scale_invariance(test, device):
    """Scaling the tangent block and its bias by s keeps the impulse and scales every block derivative by 1/s."""
    cases = (
        ((1.0, 0.2, 2.0), (0.2, 0.3)),  # sticking
        ((1.0, 0.2, 2.0), (2.0, 3.0)),  # sliding
        ((0.0, 0.0, 2.25), (0.0, 0.3)),  # sticking on a rank-one block
    )
    for (a, c, d), tangent_rhs in cases:
        reference_impulses, reference_grad = _pair_sweep(device, a, c, d, (-1.0, *tangent_rhs), seed=(0.0, 1.0, 1.0))
        test.assertGreater(np.max(np.abs(reference_grad)), 0.01)
        for scale in (1.0e-22, 1.0e22):
            with test.subTest(block=(a, c, d), rhs=tangent_rhs, scale=scale):
                impulses, grad = _pair_sweep(
                    device,
                    a * scale,
                    c * scale,
                    d * scale,
                    (-1.0, tangent_rhs[0] * scale, tangent_rhs[1] * scale),
                    seed=(0.0, 1.0, 1.0),
                )
                np.testing.assert_allclose(impulses, reference_impulses, rtol=1.0e-5, atol=1.0e-6)
                np.testing.assert_allclose(grad * scale, reference_grad, rtol=1.0e-4, atol=1.0e-6)


@wp.kernel
def _friction_pair_kernel(rows: wp.array2d[float], out: wp.array[wp.vec2]):
    i = wp.tid()
    out[i] = _friction_pair(
        rows[i, 0],
        rows[i, 1],
        rows[i, 2],
        wp.vec2(rows[i, 3], rows[i, 4]),
        wp.vec2(rows[i, 5], rows[i, 6]),
        rows[i, 7],
        rows[i, 8],
    )


def test_friction_pair_shift_dominated_slide(test, device):
    """Sliding on a vanishing tangent block, where the root's shift dwarfs the block: x = -R r / |r| exactly."""
    residual = np.array([0.01, 0.005])
    radius = 0.01
    seed = np.array([1.0, 0.3])
    unit = residual / np.linalg.norm(residual)
    expected = -radius / np.linalg.norm(residual) * (np.eye(2) - np.outer(unit, unit)) @ seed
    for block in (1.0e-20, 0.0):
        with test.subTest(block=block):
            rows = wp.array(
                [[block, 0.0, block, *residual, 0.0, 0.0, radius, 1.0]], dtype=float, device=device, requires_grad=True
            )
            out = wp.zeros(1, dtype=wp.vec2, device=device, requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch(_friction_pair_kernel, dim=1, inputs=[rows], outputs=[out], device=device)
            tape.backward(grads={out: wp.array([seed], dtype=wp.vec2, device=device)})
            np.testing.assert_allclose(out.numpy()[0], -radius * unit, rtol=1.0e-5)
            np.testing.assert_allclose(rows.grad.numpy()[0, 3:5], expected, rtol=1.0e-4)


def test_rank_one_friction_pose_gradient(test, device):
    """A prismatic-hinge chain whose contact has a rank-one tangent block: the hinge-angle derivative matches FD."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    slider = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    body = builder.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)))
    prismatic = builder.add_joint_prismatic(
        -1, slider, axis=(0.0, 0.0, 1.0), parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.49), wp.quat_identity())
    )
    hinge = builder.add_joint_revolute(slider, body, axis=(0.0, 1.0, 0.0))
    builder.add_articulation([prismatic, hinge])
    cfg = newton.ModelBuilder.ShapeConfig(mu=10.0, density=0.0, restitution=0.0)
    builder.add_shape_sphere(body, radius=1.0, xform=wp.transform(wp.vec3(1.0, 0.0, -0.5), wp.quat_identity()), cfg=cfg)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=True)
    initial = model.state()
    newton.eval_fk(model, initial.joint_q, initial.joint_qd, initial)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=8)
    contacts = pipeline.contacts()
    pipeline.collide(initial, contacts)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 1)
    solver = SolverSteel(
        model,
        differentiable=True,
        friction_anchor_beta=0.0,
        iterations=1,
        baumgarte=0.0,
        cfm=0.0,
        enable_restitution=False,
    )
    solver._rigid_body_angular_damping.zero_()

    def run(angle, grad=False):
        state, output = model.state(requires_grad=True), model.state(requires_grad=True)
        state.joint_q.assign(np.array([0.0, angle], np.float32))
        state.joint_qd.assign(np.array([-1.0, 0.4], np.float32))
        tape = wp.Tape()
        with tape:
            solver.step(state, output, None, contacts, 0.01)
        if not grad:
            return float(output.joint_qd.numpy()[1])
        # The y-tangent row has no Jacobian for these two DOFs, so the tangent block stays rank one.
        rows = output._steel_differentiable_buffers.contacts
        diag = rows.diag.numpy()[0]
        test.assertEqual(float(diag[1]), 0.0)
        test.assertGreater(float(diag[2]), 0.1)
        # The pair sticks strictly inside the friction disk, away from the stick/slip switch.
        impulses = rows.impulses[-1].numpy()[0]
        test.assertLess(float(np.hypot(impulses[1], impulses[2])), 0.5 * 10.0 * float(impulses[0]))
        tape.backward(grads={output.joint_qd: wp.array([0.0, 1.0], dtype=float, device=device)})
        return float(state.joint_q.grad.numpy()[1])

    for angle in (0.0, 0.1, 0.3):
        with test.subTest(angle=angle):
            fd = (run(angle + 3.0e-3) - run(angle - 3.0e-3)) / 6.0e-3
            test.assertAlmostEqual(run(angle, grad=True), fd, delta=2.0e-3)


@wp.func_native(
    snippet="""
#if defined(__CUDA_ARCH__)
unsigned long long start = clock64();
while (clock64() - start < (unsigned long long) ticks) {}
#endif
"""
)
def _spin(ticks: wp.int64): ...


@wp.kernel
def _publish_after_delay(count: wp.array[int], value: int, ticks: wp.int64):
    _spin(ticks)
    count[0] = value


def test_free_body_rows_use_dense_capacity(test, device):
    """Free-body contact rows take articulation_constraint_max slots; free_body_constraint_max does not cover them."""
    q0 = [0.0, 0.0, 0.095, 0.0, 0.0, 0.0, 1.0]
    qd0 = np.array([0.2, 0.3, -0.5, 0.0, 0.0, 0.0], np.float32)
    for capacity in (3, 32):
        results = {}
        for differentiable in (False, True):
            model = _build_free_shape(device, "box", requires_grad=differentiable)
            solver = SolverSteel(
                model,
                differentiable=differentiable,
                friction_anchor_beta=0.0,
                articulation_constraint_max=capacity,
                free_body_constraint_max=32,
                iterations=1,
            )
            states, contacts = _free_body_rollout(model, solver, q0, qd0, 1, 0.01)
            test.assertEqual(int(contacts[0].rigid_contact_count.numpy()[0]), 4)
            results[differentiable] = states[1].joint_qd.numpy()
            with test.subTest(capacity=capacity, differentiable=differentiable):
                if differentiable and capacity == 3:
                    with test.assertRaisesRegex(RuntimeError, "capacity exceeded"):
                        solver.check_constraint_capacity()
                else:
                    solver.check_constraint_capacity()
        if capacity == 32:
            np.testing.assert_allclose(results[True], results[False], rtol=0.0, atol=1.0e-5)


def test_runtime_disabled_tree_joint_is_reported(test, device):
    """A tree joint disabled after construction fails the status check, eagerly and in a replayed graph."""
    model = _build_chain(device)
    solver = SolverSteel(model, differentiable=True)
    state, output = model.state(requires_grad=True), model.state(requires_grad=True)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    capture = None
    if wp.get_device(device).is_cuda:
        solver.step(state, output, None, None, _DT)
        with wp.ScopedCapture(device) as capture:
            solver.step(state, output, None, None, _DT)
    enabled = model.joint_enabled.numpy()

    def step():
        if capture is None:
            solver.step(state, output, None, None, _DT)
        else:
            wp.capture_launch(capture.graph)

    step()
    solver.check_constraint_capacity()
    enabled[1] = False
    model.joint_enabled.assign(enabled)
    step()
    with test.assertRaisesRegex(RuntimeError, "disables an articulation tree joint"):
        solver.check_constraint_capacity()


def test_unarticulated_body_contact_matches_default(test, device):
    """A raised body outside every articulation supports the slider: its pose reaches the contact rows."""

    def build(requires_grad):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
        inertia = wp.mat33(np.eye(3) * 0.01)
        link_x = builder.add_link(mass=1.0, inertia=inertia)
        link_y = builder.add_link(mass=0.5, inertia=inertia)
        link_z = builder.add_link(mass=0.3, xform=wp.transform(wp.vec3(0.0, 0.0, 0.598), wp.quat_identity()))
        builder.add_shape_sphere(link_z, radius=0.1, cfg=cfg)
        builder.add_articulation(
            [
                builder.add_joint_prismatic(-1, link_x, axis=(1.0, 0.0, 0.0)),
                builder.add_joint_prismatic(link_x, link_y, axis=(0.0, 1.0, 0.0)),
                builder.add_joint_prismatic(
                    link_y,
                    link_z,
                    axis=(0.0, 0.0, 1.0),
                    parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.598), wp.quat_identity()),
                ),
            ]
        )
        support = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()))
        builder.add_shape_box(support, hx=1.0, hy=1.0, hz=0.25, cfg=cfg)
        return builder.finalize(device=device, requires_grad=requires_grad), support

    options = {**_CONTACT_OPTIONS, "contact_friction_gap_max": None, "iterations": 8}
    qd0 = np.array([0.3, -0.2, -0.5], np.float32)
    results = {}
    for differentiable in (False, True):
        model, support = build(differentiable)
        solver = SolverSteel(model, differentiable=differentiable, **options)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        contacts = pipeline.contacts()
        states = [model.state(requires_grad=True) for _ in range(9)]
        states[0].joint_qd.assign(qd0)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        for k in range(8):
            pipeline.collide(states[k], contacts)
            test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
            solver.step(states[k], states[k + 1], None, contacts, _DT)
        results[differentiable] = states[-1]
        np.testing.assert_array_equal(states[-1].body_q.numpy()[support], states[0].body_q.numpy()[support])
    # The sphere rests on the support, half a metre above the ground plane it never reaches.
    test.assertGreater(float(results[True].joint_q.numpy()[2]), -0.05)
    for attribute in ("joint_q", "joint_qd"):
        expected = getattr(results[False], attribute).numpy()
        actual = getattr(results[True], attribute).numpy()
        with test.subTest(attribute=attribute):
            # The default sweep recomputes J v every iteration and rounds differently.
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1.0e-5)


def _contact_scene_rollout(model, options, inputs, steps, *, differentiable, dt=_DT):
    """Step a contact scene from ``inputs``, colliding every step; return the final state."""
    solver = SolverSteel(model, differentiable=differentiable, **options)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        solver.step(states[k], states[k + 1], control, contacts, dt)
    return states[-1], solver


_MATRIX_FREE_SCENES = {
    "box_chain": _build_box_chain_on_plane,
    "slider": lambda device, requires_grad=True: _build_slider_on_plane(device, requires_grad=requires_grad),
    "free_box": lambda device, requires_grad=True: _build_free_shape(device, "box", requires_grad=requires_grad),
}


def test_serial_contacts_match_default(test, device):
    """The dense sweep follows the serial matrix-free Gauss-Seidel solve."""
    options = {"friction_anchor_beta": 0.0, "iterations": 8}
    for name, build in _MATRIX_FREE_SCENES.items():
        model = build(device, requires_grad=False)
        rng = np.random.default_rng(0)
        inputs = {
            "joint_q": model.joint_q.numpy().copy(),
            "joint_qd": (0.3 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
            "joint_f": (0.5 * rng.normal(size=model.joint_dof_count)).astype(np.float32),
        }
        reference, _ = _contact_scene_rollout(model, options, inputs, 20, differentiable=False)
        result, _ = _contact_scene_rollout(build(device), options, inputs, 20, differentiable=True)
        for attribute in ("joint_q", "joint_qd"):
            with test.subTest(scene=name, attribute=attribute):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=1.0e-5
                )


def _build_torsion_scene(device, shape, *, requires_grad=True, radius=0.05):
    """A sphere (one contact) or box (four) floating base carrying a hinged arm, with contact torsion."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    base = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.099), wp.quat_identity()))
    if shape == "sphere":
        builder.add_shape_sphere(base, radius=0.1, cfg=cfg)
    else:
        builder.add_shape_box(base, hx=0.2, hy=0.15, hz=0.1, cfg=cfg)
    arm = builder.add_link(
        mass=0.2, inertia=wp.mat33(np.eye(3) * 1.0e-3), xform=wp.transform(wp.vec3(0.0, 0.0, 0.3), wp.quat_identity())
    )
    joints = [
        builder.add_joint_free(parent=-1, child=base),
        builder.add_joint_revolute(
            base,
            arm,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()),
            axis=(1.0, 0.0, 0.0),
            armature=0.01,
        ),
    ]
    builder.add_articulation(joints)
    builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    set_torsion_radius(model, radius)
    return model


_TORSION_OPTIONS = {"friction_anchor_beta": 0.0, "iterations": 8}


def _torsion_inputs(model, spin):
    return {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": np.array([0.2, 0.1, 0.0, 0.0, 0.0, spin, 0.5], np.float32),
        "joint_f": np.zeros(model.joint_dof_count, np.float32),
    }


def test_contact_torsion_requires_eager_steps(test, device):
    """Either contact_torsion_device setting groups on the host: capturing a torsion contact step raises."""
    # Without device preparation the solver's own capture check raises first.
    for device_preparation, message in ((False, "contact_torsion_device=True"), (True, "step eagerly")):
        model = _build_torsion_scene(device, "sphere")
        solver = SolverSteel(
            model, differentiable=True, **{**_TORSION_OPTIONS, "contact_torsion_device": device_preparation}
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        contacts = pipeline.contacts()
        state, output = model.state(requires_grad=True), model.state(requires_grad=True)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        pipeline.collide(state, contacts)
        solver.step(state, output, None, contacts, _DT)
        with test.subTest(contact_torsion_device=device_preparation), test.assertRaisesRegex(RuntimeError, message):
            with wp.ScopedCapture(device):
                solver.step(state, output, None, contacts, _DT)


def test_contact_torsion_matches_default(test, device):
    """Spin rows of sliding (saturated) and sticking contact groups follow the default matrix-free solve."""
    # The device preparation builds the host's groups; the differentiable step groups on the host for both.
    cases = (
        ("sphere", 20.0, 4, False),
        ("sphere", 3.0, 10, False),
        ("box", 20.0, 4, False),
        ("sphere", 20.0, 4, True),
    )
    for shape, spin, steps, device_preparation in cases:
        options = {**_TORSION_OPTIONS, "contact_torsion_device": device_preparation}
        inputs = _torsion_inputs(_build_torsion_scene(device, shape), spin)
        reference_model = _build_torsion_scene(device, shape, requires_grad=False)
        reference, _ = _contact_scene_rollout(reference_model, options, inputs, steps, differentiable=False)
        result, _ = _contact_scene_rollout(
            _build_torsion_scene(device, shape), options, inputs, steps, differentiable=True
        )
        untwisted, _ = _contact_scene_rollout(
            _build_torsion_scene(device, shape, requires_grad=False, radius=0.0),
            options,
            inputs,
            steps,
            differentiable=False,
        )
        with test.subTest(shape=shape, spin=spin, contact_torsion_device=device_preparation):
            rows = result._steel_differentiable_buffers.contacts
            spin_rows = rows.row_type.numpy()[0, : int(rows.row_count.numpy()[0])] == PGS_CONSTRAINT_TYPE_TORSION
            test.assertEqual(int(np.count_nonzero(spin_rows)), 1)
            if shape == "sphere":
                # One witness has no spin resistance without its spin row; the sliding box corners use the whole
                # shared budget, which leaves the spin row a zero bound.
                test.assertGreater(abs(float(untwisted.joint_qd.numpy()[5] - reference.joint_qd.numpy()[5])), 0.5)
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=1.0e-6, atol=1.0e-5
                )


def test_contact_torsion_gradient_matches_finite_difference(test, device):
    """Tape against central differences for spin rows at their bound and inside it."""
    for shape, spin in (("sphere", 20.0), ("sphere", 0.3), ("box", 0.3)):
        model = _build_torsion_scene(device, shape)
        solver = SolverSteel(model, differentiable=True, **_TORSION_OPTIONS)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        rng = np.random.default_rng(3)
        wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
        wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
        qd0 = _torsion_inputs(model, spin)["joint_qd"]

        def loss_of(qd, tape=None, model=model, solver=solver, pipeline=pipeline, wq=wq, wqd=wqd):
            states = [model.state(requires_grad=True) for _ in range(5)]
            states[0].joint_qd.assign(qd)
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            counts = []
            for k in range(4):
                contacts = pipeline.contacts()
                pipeline.collide(states[k], contacts)
                counts.append(int(contacts.rigid_contact_count.numpy()[0]))
                with tape if tape is not None else contextlib.nullcontext():
                    solver.step(states[k], states[k + 1], None, contacts, _DT)
            loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
            with tape if tape is not None else contextlib.nullcontext():
                wp.launch(
                    _weighted_loss,
                    dim=max(model.joint_coord_count, model.joint_dof_count),
                    inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                    outputs=[loss],
                    device=device,
                )
            return float(loss.numpy()[0]), states, counts

        tape = wp.Tape()
        _, states, counts = loss_of(qd0, tape)
        tape.backward(grads={tape.launches[-1][4][0]: wp.ones(1, dtype=float, device=device)})
        gradient = states[0].joint_qd.grad.numpy().astype(np.float64)
        eps = 3.0e-3
        for trial in range(3):
            direction = rng.normal(size=model.joint_dof_count)
            direction /= np.linalg.norm(direction)
            plus = loss_of((qd0 + eps * direction).astype(np.float32))
            minus = loss_of((qd0 - eps * direction).astype(np.float32))
            fd = (plus[0] - minus[0]) / (2.0 * eps)
            with test.subTest(shape=shape, spin=spin, trial=trial):
                test.assertEqual(plus[2], counts)
                test.assertEqual(minus[2], counts)
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_arm_on_box_stack(device, *, requires_grad=True, stack=True):
    """A two-link arm pressing a stack of two free boxes, or one box, on the ground, all in one world."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    builder.add_ground_plane(cfg=cfg)
    lower = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0995), wp.quat_identity()))
    builder.add_shape_box(lower, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    if stack:
        upper = builder.add_body(xform=wp.transform(wp.vec3(0.02, 0.01, 0.2985), wp.quat_identity()))
        builder.add_shape_box(upper, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    height = 0.6 if stack else 0.4
    inertia = wp.mat33(np.eye(3) * 0.01)
    link0 = builder.add_link(
        mass=1.0, inertia=inertia, xform=wp.transform(wp.vec3(-0.3, 0.0, height), wp.quat_identity())
    )
    link1 = builder.add_link(
        mass=0.5, inertia=inertia, xform=wp.transform(wp.vec3(0.0, 0.0, height), wp.quat_identity())
    )
    builder.add_shape_capsule(link1, radius=0.03, half_height=0.12, cfg=cfg)
    joints = [
        builder.add_joint_revolute(
            -1,
            link0,
            parent_xform=wp.transform(wp.vec3(-0.3, 0.0, height), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            armature=0.01,
        ),
        builder.add_joint_revolute(
            link0,
            link1,
            parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            armature=0.01,
        ),
    ]
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


# Every contact row takes an articulated slot in the differentiable step, free-body rows included.
_ARM_ON_BOX_OPTIONS = {
    "friction_anchor_beta": 0.0,
    "iterations": 16,
    "articulation_constraint_max": 64,
}


def _arm_on_box_inputs(model):
    joint_f = np.zeros(model.joint_dof_count, np.float32)
    joint_f[-2:] = (3.0, 2.0)
    return {
        "joint_q": model.joint_q.numpy().copy(),
        "joint_qd": np.zeros(model.joint_dof_count, np.float32),
        "joint_f": joint_f,
    }


def test_mixed_world_contacts_match_default(test, device):
    """A world with articulated and free-body contacts follows the matrix-free solve, which sweeps them in turn."""
    for extra in (
        {},
        {"deterministic": wp.DeterministicMode.RUN_TO_RUN},
        {"contact_regularization": 0.01},
        {"contact_regularization": 0.5},
    ):
        options = {**_ARM_ON_BOX_OPTIONS, **extra}
        inputs = _arm_on_box_inputs(_build_arm_on_box_stack(device))
        reference, solver = _contact_scene_rollout(
            _build_arm_on_box_stack(device, requires_grad=False), options, inputs, 20, differentiable=False
        )
        test.assertGreater(int(solver._constraint_count.numpy()[0]), 0)
        test.assertGreater(int(solver._mf_constraint_count.numpy()[0]), 0)
        result, solver = _contact_scene_rollout(
            _build_arm_on_box_stack(device), options, inputs, 20, differentiable=True
        )
        solver.check_constraint_capacity()
        with test.subTest(**extra):
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=1.0e-5, atol=2.0e-5
                )


def test_deterministic_contacts_match_default(test, device):
    """deterministic=RUN_TO_RUN: contact steps match the default step and repeat bitwise."""
    options = {"friction_anchor_beta": 0.0, "iterations": 16, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
    inputs = _contact_inputs(_build_box_chain_on_plane(device))
    reference, _ = _contact_scene_rollout(
        _build_box_chain_on_plane(device, requires_grad=False), options, inputs, 20, differentiable=False
    )
    results = [
        _contact_scene_rollout(_build_box_chain_on_plane(device), options, inputs, 20, differentiable=True)[0]
        for _ in range(2)
    ]
    np.testing.assert_array_equal(results[1].joint_qd.numpy(), results[0].joint_qd.numpy())
    np.testing.assert_allclose(results[0].joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1.0e-6)


def test_deterministic_rollouts_repeat(test, device):
    """deterministic=RUN_TO_RUN reserves rows in contact order and sums articulations in order: repeats are bitwise."""
    options = {**_ARM_ON_BOX_OPTIONS, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
    inputs = _arm_on_box_inputs(_build_arm_on_box_stack(device))
    results = [
        _contact_scene_rollout(_build_arm_on_box_stack(device), options, inputs, 20, differentiable=True)[0]
        for _ in range(3)
    ]
    for result in results[1:]:
        np.testing.assert_array_equal(result.joint_qd.numpy(), results[0].joint_qd.numpy())
        np.testing.assert_array_equal(result.body_q.numpy(), results[0].body_q.numpy())


def test_mixed_world_gradient_matches_finite_difference(test, device):
    """Tape against central differences through the arm's contact with a free box stack, with and without
    contact regularization."""
    for extra in ({}, {"contact_regularization": 0.01}):
        with test.subTest(**extra):
            _check_arm_on_box_gradient(test, device, {**_ARM_ON_BOX_OPTIONS, **extra})


def _check_arm_on_box_gradient(test, device, options):
    model = _build_arm_on_box_stack(device)
    solver = SolverSteel(model, differentiable=True, **options)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    rng = np.random.default_rng(5)
    wq = wp.array(rng.normal(size=model.joint_coord_count).astype(np.float32), device=device)
    wqd = wp.array(rng.normal(size=model.joint_dof_count).astype(np.float32), device=device)
    inputs = _arm_on_box_inputs(model)
    steps = 4

    def loss_of(joint_f, tape=None):
        states = [model.state(requires_grad=True) for _ in range(steps + 1)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        control.joint_f.assign(joint_f)
        counts = []
        for k in range(steps):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            counts.append(int(contacts.rigid_contact_count.numpy()[0]))
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(
                _weighted_loss,
                dim=max(model.joint_coord_count, model.joint_dof_count),
                inputs=[states[-1].joint_q, wq, states[-1].joint_qd, wqd],
                outputs=[loss],
                device=device,
            )
        return loss, control, counts

    tape = wp.Tape()
    loss, control, counts = loss_of(inputs["joint_f"], tape)
    tape.backward(loss)
    gradient = control.joint_f.grad.numpy().astype(np.float64)
    eps = 1.0e-2
    for trial in range(3):
        direction = rng.normal(size=model.joint_dof_count)
        direction /= np.linalg.norm(direction)
        plus = loss_of((inputs["joint_f"] + eps * direction).astype(np.float32))
        minus = loss_of((inputs["joint_f"] - eps * direction).astype(np.float32))
        fd = (float(plus[0].numpy()[0]) - float(minus[0].numpy()[0])) / (2.0 * eps)
        with test.subTest(trial=trial):
            test.assertEqual(plus[2], counts)
            test.assertEqual(minus[2], counts)
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_free_body_restitution_matches_default(test, device):
    """Rebound targets of articulated and free-body rows follow the matrix-free route, regularized or not."""
    scenes = {
        "box_chain": lambda requires_grad: _build_box_chain_on_plane(
            device, restitution=0.5, requires_grad=requires_grad
        ),
        "sphere": lambda requires_grad: _build_free_shape(
            device, "sphere", restitution=0.5, requires_grad=requires_grad
        ),
    }
    for name, build in scenes.items():
        for regularization in (0.0, 0.01):
            options = {
                "friction_anchor_beta": 0.0,
                "iterations": 8,
                "contact_regularization": regularization,
            }
            model = build(False)
            inputs = {
                "joint_q": model.joint_q.numpy().copy(),
                "joint_qd": np.zeros(model.joint_dof_count, np.float32),
                "joint_f": np.zeros(model.joint_dof_count, np.float32),
            }
            # Raised and dropped, so the rows fire their rebound target on impact.
            inputs["joint_q"][2] += 0.05
            inputs["joint_qd"][2] = -1.5
            reference, _ = _contact_scene_rollout(model, options, inputs, 24, differentiable=False, dt=1.0 / 240.0)
            result, _ = _contact_scene_rollout(build(True), options, inputs, 24, differentiable=True, dt=1.0 / 240.0)
            with test.subTest(scene=name, contact_regularization=regularization):
                test.assertGreater(float(reference.joint_qd.numpy()[2]), 0.1)
                np.testing.assert_allclose(
                    result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=1.0e-5, atol=1.0e-5
                )


def _build_limited_chain(device, *, requires_grad=True, velocity_limit=1.0e6):
    """Three hinges with position limits [-0.3, 0.4] rad and a joint velocity limit [rad/s]."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    parent = -1
    joints = []
    for i in range(3):
        body = builder.add_link(
            mass=1.0 + 0.3 * i, inertia=wp.mat33(np.diag([0.02, 0.03, 0.015])), com=wp.vec3(0.25, 0.0, 0.0)
        )
        joints.append(
            builder.add_joint_revolute(
                parent,
                body,
                parent_xform=wp.transform(wp.vec3(0.5 if parent >= 0 else 0.0, 0.0, 0.0), wp.quat_identity()),
                axis=(0.0, 1.0, 0.0),
                armature=0.01,
                limit_lower=-0.3,
                limit_upper=0.4,
                velocity_limit=velocity_limit,
            )
        )
        parent = body
    builder.add_articulation(joints)
    return builder.finalize(device=device, requires_grad=requires_grad)


_LIMIT_FORCE = np.array([5.0, -3.0, 2.0], np.float32)


_LIMIT_CASES = (
    ({"enable_joint_limits": True, "joint_limit_activation_gap": 0.2}, 1.0e6),
    ({"enable_joint_limits": True}, 1.0e6),
    (
        {"enable_joint_limits": False, "enable_joint_velocity_limits": True, "velocity_limit_activation_fraction": 0.7},
        1.5,
    ),
    (
        {
            "enable_joint_limits": True,
            "joint_limit_activation_gap": 0.2,
            "enable_joint_velocity_limits": True,
            "velocity_limit_activation_fraction": 0.7,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        },
        1.5,
    ),
)


def _limited_rollout(model, solver, joint_f, steps, joint_qd=None, tape=None):
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    if joint_qd is not None:
        states[0].joint_qd.assign(joint_qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(joint_f)
    with tape if tape is not None else contextlib.nullcontext():
        for k in range(steps):
            solver.step(states[k], states[k + 1], control, None, _DT)
    return states, control


def test_joint_limits_match_default(test, device):
    """Position-limit rows, velocity-limit rows and the velocity prescale follow the default step."""
    for limit_options, velocity_limit in _LIMIT_CASES:
        options = {"iterations": 12, **limit_options}
        model = _build_limited_chain(device, requires_grad=False, velocity_limit=velocity_limit)
        reference = _limited_rollout(model, SolverSteel(model, **options), _LIMIT_FORCE, 40)[0][-1]
        model = _build_limited_chain(device, requires_grad=False, velocity_limit=velocity_limit)
        free_solver = SolverSteel(model, iterations=12, enable_joint_limits=False)
        free = _limited_rollout(model, free_solver, _LIMIT_FORCE, 40)[0][-1]
        model = _build_limited_chain(device, velocity_limit=velocity_limit)
        result = _limited_rollout(model, SolverSteel(model, differentiable=True, **options), _LIMIT_FORCE, 40)[0][-1]
        with test.subTest(**options):
            test.assertGreater(float(np.abs(free.joint_q.numpy() - reference.joint_q.numpy()).max()), 0.5)
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=1.0e-5
                )


def test_joint_limits_gradient_matches_finite_difference(test, device):
    """Tape against central differences with active position- and velocity-limit rows."""
    for limit_options, velocity_limit in _LIMIT_CASES:
        options = {"iterations": 12, **limit_options}
        model = _build_limited_chain(device, velocity_limit=velocity_limit)
        solver = SolverSteel(model, differentiable=True, **options)
        # Start inside the activation band and push toward the limits.
        qd0 = np.array([1.2, -1.3, 1.1], np.float32)
        rng = np.random.default_rng(13)
        wq = rng.normal(size=3)

        def loss_of(joint_f, joint_qd, tape=None, model=model, solver=solver, wq=wq):
            states, control = _limited_rollout(model, solver, joint_f, 10, joint_qd, tape)
            final = states[-1]
            return float(wq @ final.joint_q.numpy() + wq @ final.joint_qd.numpy()), states, control

        tape = wp.Tape()
        _, states, control = loss_of(_LIMIT_FORCE, qd0, tape)
        seed = wp.array(wq.astype(np.float32), dtype=float, device=device)
        tape.backward(grads={states[-1].joint_q: seed, states[-1].joint_qd: seed})
        gradients = {"joint_f": control.joint_f.grad.numpy(), "joint_qd": states[0].joint_qd.grad.numpy()}
        rows = [int(state._steel_differentiable_buffers.contacts.row_count.numpy()[0]) for state in states[1:]]
        test.assertGreater(max(rows), 0)
        eps = 1.0e-3
        for name, gradient in gradients.items():
            for trial in range(2):
                direction = rng.normal(size=3)
                direction /= np.linalg.norm(direction)
                values = []
                for sign in (1.0, -1.0):
                    joint_f, joint_qd = _LIMIT_FORCE, qd0
                    if name == "joint_f":
                        joint_f = (_LIMIT_FORCE + sign * eps * direction).astype(np.float32)
                    else:
                        joint_qd = (qd0 + sign * eps * direction).astype(np.float32)
                    loss, perturbed, _ = loss_of(joint_f, joint_qd)
                    test.assertEqual(
                        [
                            int(state._steel_differentiable_buffers.contacts.row_count.numpy()[0])
                            for state in perturbed[1:]
                        ],
                        rows,
                    )
                    values.append(loss)
                fd = (values[0] - values[1]) / (2.0 * eps)
                with test.subTest(**options, input=name, trial=trial):
                    test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-3 * max(1.0, abs(fd)))


def _free_rigid_angular_options(rolling, torsional):
    return {
        "friction_anchor_beta": 0.0,
        "iterations": 8,
        "free_rigid_rolling_friction": rolling,
        "free_rigid_torsional_friction": torsional,
    }


def _rolling_inputs(shape):
    return {
        "joint_q": np.array([0.0, 0.0, 0.099 if shape == "sphere" else 0.0995, 0.0, 0.0, 0.0, 1.0], np.float32),
        "joint_qd": np.array([1.0, 0.3, 0.0, -3.0, 10.0, 4.0], np.float32),
        "joint_f": np.zeros(6, np.float32),
    }


def test_free_rigid_angular_friction_matches_default(test, device):
    """Free-body rolling pairs and spin rows follow the matrix-free route's angular rows."""
    cases = (
        ("sphere", 0.001, 0.0, 30, 1.0e-5),
        ("sphere", 0.001, 0.01, 30, 1.0e-5),
        ("sphere", 0.02, 0.0, 30, 1.0e-5),
        # A tumbling box rounds chaotically.
        ("box", 0.001, 0.0, 20, 1.0e-4),
    )
    for shape, rolling, torsional, steps, tolerance in cases:
        options = _free_rigid_angular_options(rolling, torsional)
        inputs = _rolling_inputs(shape)
        reference, _ = _contact_scene_rollout(
            _build_free_shape(device, shape, requires_grad=False), options, inputs, steps, differentiable=False
        )
        plain, _ = _contact_scene_rollout(
            _build_free_shape(device, shape, requires_grad=False),
            _free_rigid_angular_options(None, None),
            inputs,
            steps,
            differentiable=False,
        )
        result, _ = _contact_scene_rollout(
            _build_free_shape(device, shape), options, inputs, steps, differentiable=True
        )
        with test.subTest(shape=shape, rolling=rolling, torsional=torsional):
            test.assertGreater(float(np.abs(plain.joint_qd.numpy() - reference.joint_qd.numpy()).max()), 0.1)
            np.testing.assert_allclose(result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=tolerance)


def test_free_rigid_angular_friction_gradient_matches_finite_difference(test, device):
    """Tape against central differences for a sphere rolling against its rolling and spin bounds."""
    for rolling, torsional in ((0.02, 0.0), (0.001, 0.01)):
        model = _build_free_shape(device, "sphere")
        solver = SolverSteel(model, differentiable=True, **_free_rigid_angular_options(rolling, torsional))
        inputs = _rolling_inputs("sphere")
        rng = np.random.default_rng(17)
        weights = rng.normal(size=6)

        def loss_of(joint_qd, tape=None, model=model, solver=solver, inputs=inputs, weights=weights):
            states, _ = _free_body_rollout(model, solver, inputs["joint_q"], joint_qd, 5, _DT, tape=tape)
            return float(weights @ states[-1].joint_qd.numpy()), states

        tape = wp.Tape()
        _, states = loss_of(inputs["joint_qd"], tape)
        tape.backward(grads={states[-1].joint_qd: wp.array(weights.astype(np.float32), dtype=float, device=device)})
        gradient = states[0].joint_qd.grad.numpy().astype(np.float64)
        eps = 1.0e-3
        for trial in range(3):
            direction = rng.normal(size=6)
            direction /= np.linalg.norm(direction)
            plus = loss_of((inputs["joint_qd"] + eps * direction).astype(np.float32))[0]
            minus = loss_of((inputs["joint_qd"] - eps * direction).astype(np.float32))[0]
            fd = (plus - minus) / (2.0 * eps)
            with test.subTest(rolling=rolling, torsional=torsional, trial=trial):
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_sleeping_option_keeps_islands_awake(test, device):
    """enable_sleeping=True is accepted and has no effect: while no island of the default step sleeps, they match."""
    options = {**_ARM_ON_BOX_OPTIONS, "enable_sleeping": True}
    inputs = _arm_on_box_inputs(_build_arm_on_box_stack(device))
    reference, _ = _contact_scene_rollout(
        _build_arm_on_box_stack(device, requires_grad=False), options, inputs, 20, differentiable=False
    )
    # The option is accepted and the solver says that it has no effect.
    with test.assertWarnsRegex(newton.NewtonWarning, "differentiable=True keeps every island awake"):
        result, solver = _contact_scene_rollout(
            _build_arm_on_box_stack(device), options, inputs, 20, differentiable=True
        )
    test.assertIsNone(solver._sleeping)
    np.testing.assert_allclose(result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=1.0e-5, atol=2.0e-5)


_PATCH_OPTIONS = {**_ARM_ON_BOX_OPTIONS, "friction_anchor_beta": 0.2}


def test_friction_patches_match_default(test, device):
    """Persistent patch friction, with and without shared anchors, follows the default step's patches."""
    for shared in (False, True):
        options = {**_PATCH_OPTIONS, "contact_shared_anchor": shared, "contact_friction_shared_anchor": shared}
        inputs = _arm_on_box_inputs(_build_arm_on_box_stack(device, stack=False))
        with warnings.catch_warnings():
            # Patch friction warns that it picks its own friction locations under shared anchors.
            warnings.simplefilter("ignore", UserWarning)
            reference, _ = _contact_scene_rollout(
                _build_arm_on_box_stack(device, requires_grad=False, stack=False),
                options,
                inputs,
                40,
                differentiable=False,
            )
            point, _ = _contact_scene_rollout(
                _build_arm_on_box_stack(device, requires_grad=False, stack=False),
                {**options, "friction_anchor_beta": 0.0},
                inputs,
                40,
                differentiable=False,
            )
            result, _ = _contact_scene_rollout(
                _build_arm_on_box_stack(device, stack=False), options, inputs, 40, differentiable=True
            )
        with test.subTest(shared=shared):
            test.assertGreater(float(np.abs(point.joint_q.numpy() - reference.joint_q.numpy()).max()), 1.0e-3)
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=1.0e-4
                )


def test_friction_patches_backward_ignores_later_steps(test, device):
    """The patch state a step reads is its own: stepping the solver again before backward leaves the gradient."""
    options = {**_PATCH_OPTIONS, "deterministic": wp.DeterministicMode.RUN_TO_RUN}
    model = _build_arm_on_box_stack(device, stack=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(model, differentiable=True, **options)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    settle, steps, later = 30, 6, 4
    states = [model.state(requires_grad=True) for _ in range(settle + steps + later + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control, later_control = model.control(), model.control()
    control.joint_f.assign(_arm_on_box_inputs(model)["joint_f"])
    later_control.joint_f.assign(-2.0 * _arm_on_box_inputs(model)["joint_f"])
    tape = wp.Tape()
    for k in range(settle + steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape if k >= settle else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    final = states[settle + steps]
    seed = wp.array(np.random.default_rng(4).normal(size=model.joint_dof_count).astype(np.float32), device=device)
    gradients = []
    for extra_steps in (0, later):
        for k in range(settle + steps, settle + steps + extra_steps):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            solver.step(states[k], states[k + 1], later_control, contacts, _DT)
        tape.zero()
        tape.backward(grads={final.joint_qd: seed})
        gradients.append(states[settle].joint_qd.grad.numpy().copy())
    test.assertGreater(float(np.abs(gradients[0]).max()), 0.0)
    np.testing.assert_array_equal(gradients[1], gradients[0])


def test_friction_patches_gradient_matches_finite_difference(test, device):
    """Tape against central differences over steps whose patches carry history from earlier steps."""
    for shared in (False, True):
        options = {**_PATCH_OPTIONS, "contact_shared_anchor": shared, "contact_friction_shared_anchor": shared}
        model = _build_arm_on_box_stack(device, stack=False)
        rng = np.random.default_rng(5)
        weights_q = rng.normal(size=model.joint_coord_count)
        weights_qd = rng.normal(size=model.joint_dof_count)
        settle, steps = 30, 6
        joint_f = _arm_on_box_inputs(model)["joint_f"]

        def loss_of(
            force,
            tape=None,
            model=model,
            options=options,
            weights_q=weights_q,
            weights_qd=weights_qd,
            settle=settle,
            steps=steps,
            joint_f=joint_f,
        ):
            # A fresh solver repeats the same settling steps, so every evaluation starts from the same history.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                solver = SolverSteel(model, differentiable=True, **options)
            pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
            states = [model.state(requires_grad=True) for _ in range(settle + steps + 1)]
            newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
            settling, control = model.control(), model.control()
            settling.joint_f.assign(joint_f)
            control.joint_f.assign(force)
            rows = []
            for k in range(settle + steps):
                contacts = pipeline.contacts()
                pipeline.collide(states[k], contacts)
                live = k >= settle
                with tape if (tape is not None and live) else contextlib.nullcontext():
                    solver.step(states[k], states[k + 1], control if live else settling, contacts, _DT)
                if live:
                    rows.append(int(states[k + 1]._steel_differentiable_buffers.contacts.row_count.numpy()[0]))
            carried = int(np.count_nonzero(solver._friction_patches.current.source.numpy() >= 0))
            final = states[-1]
            loss = float(weights_q @ final.joint_q.numpy() + weights_qd @ final.joint_qd.numpy())
            return loss, final, control, rows, carried

        tape = wp.Tape()
        _, final, control, rows, carried = loss_of(joint_f, tape)
        test.assertGreater(carried, 0)
        tape.backward(
            grads={
                final.joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
            }
        )
        gradient = control.joint_f.grad.numpy().astype(np.float64)
        eps = 1.0e-2
        for trial in range(3):
            direction = rng.normal(size=model.joint_dof_count)
            direction /= np.linalg.norm(direction)
            plus = loss_of((joint_f + eps * direction).astype(np.float32))
            minus = loss_of((joint_f - eps * direction).astype(np.float32))
            fd = (plus[0] - minus[0]) / (2.0 * eps)
            with test.subTest(shared=shared, trial=trial):
                test.assertEqual(plus[3], rows)
                test.assertEqual(minus[3], rows)
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


_ELLIPSOID_OPTIONS = {"friction_anchor_beta": 0.2, "friction_patch_limit_surface": "ellipsoid"}


@wp.kernel
def _patch_ellipsoid_kernel(
    A: wp.array[wp.mat44],
    r: wp.array[wp.vec4],
    x: wp.array[wp.vec4],
    bound: wp.array[float],
    omega: float,
    out: wp.array[wp.vec4],
):
    out[0] = _patch_ellipsoid(A[0], r[0], x[0], 0.4, 0.6, 2.0, bound[0], omega)


def test_patch_ellipsoid_adjoint_matches_finite_differences(test, device):
    """The coupled patch solve's adjoint against central differences, sticking and sliding, relaxed or not."""
    rng = np.random.default_rng(0)
    jacobian = rng.normal(size=(4, 6))
    operator = jacobian @ jacobian.T + 0.1 * np.eye(4)
    seed = rng.normal(size=4)

    def solve(A, r, x, bound, omega, tape=None):
        inputs = [
            wp.array([A], dtype=wp.mat44, device=device, requires_grad=True),
            wp.array([r], dtype=wp.vec4, device=device, requires_grad=True),
            wp.array([x], dtype=wp.vec4, device=device, requires_grad=True),
            wp.array([bound], dtype=float, device=device, requires_grad=True),
        ]
        out = wp.zeros(1, dtype=wp.vec4, device=device, requires_grad=True)
        with tape if tape is not None else contextlib.nullcontext():
            wp.launch(_patch_ellipsoid_kernel, dim=1, inputs=[*inputs, omega], outputs=[out], device=device)
        return inputs, out

    def measure(impulses):
        # |y| of the reduced impulse y = (F, kappa e.g), with g parallel to e after the solve.
        force = impulses[:2] + impulses[2:]
        couple = 0.4 * impulses[2:] - 0.6 * impulses[:2]
        return float(np.sqrt(force @ force + 4.0 * couple @ couple))

    # (residual scale, impulse scale, relaxation, bound); the last relaxes from outside the ball and projects.
    cases = {
        "stick": (0.05, 0.1, 1.0, 1.0),
        "slide": (100.0, 0.1, 1.0, 1.0),
        "relaxed_slide": (100.0, 0.1, 0.7, 1.0),
        "projected": (2.0, 2.0, 0.7, 0.5),
    }
    for name, (residual_scale, impulse_scale, omega, bound) in cases.items():
        r = residual_scale * rng.normal(size=4)
        x = impulse_scale * rng.normal(size=4)
        tape = wp.Tape()
        inputs, out = solve(operator, r, x, bound, omega, tape)
        tape.backward(grads={out: wp.array([seed], dtype=wp.vec4, device=device)})
        grads = [array.grad.numpy().reshape(-1).astype(np.float64) for array in inputs]
        if name == "stick":
            test.assertLess(measure(out.numpy()[0].astype(np.float64)), 0.99 * bound)
        elif name != "relaxed_slide":
            test.assertAlmostEqual(measure(out.numpy()[0].astype(np.float64)), bound, delta=1.0e-4 * bound)
        for index, label in enumerate(("A", "r", "x", "bound")):
            direction = rng.normal(size=grads[index].size)
            if label == "A":
                direction = (direction.reshape(4, 4) + direction.reshape(4, 4).T).reshape(-1)
            for h in (1.0e-2, 3.0e-3, 1.0e-3):
                values = []
                for sign in (1.0, -1.0):
                    args = [operator, r, x, bound]
                    step = sign * h * direction
                    args[index] = args[index] + (
                        step.reshape(4, 4) if label == "A" else step[0] if label == "bound" else step
                    )
                    values.append(float(seed @ solve(*args, omega)[1].numpy()[0]))
                fd = (values[0] - values[1]) / (2.0 * h)
                with test.subTest(case=name, input=label, h=h):
                    test.assertAlmostEqual(float(grads[index] @ direction), fd, delta=1.5e-4 + 1.0e-3 * abs(fd))


def _build_patch_box(device, *, requires_grad=True):
    """A free box lying on the ground at a yaw, whose face contact is one two-anchor friction patch."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    builder.add_ground_plane(cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_rpy(0.0, 0.0, 0.3)))
    builder.add_shape_box(body, hx=0.15, hy=0.08, hz=0.05, cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _patch_box_loss(model, options, force, weights, *, settle=20, steps=4, tape=None, deterministic=None):
    """Push the settled box with ``force`` (wrench on its free joint) for ``steps`` steps; return the loss.

    A fresh solver repeats the same settling steps, so every evaluation starts from the same patch history.
    """
    backward = options.get("differentiable_options")
    if backward is not None and options.get("friction_patch_limit_surface") == "ellipsoid":
        # These tests read force and state gradients only. The ellipsoid gives no friction-coefficient gradient, so
        # say so instead of warning, and check no model-array gradients, unless a test sets these itself.
        backward = dataclasses.replace(
            backward,
            friction_gradients=False if backward.friction_gradients is None else backward.friction_gradients,
            checked_parameters=() if backward.checked_parameters is None else backward.checked_parameters,
        )
        options = {**options, "differentiable_options": backward}
    solver = newton.solvers.SolverSteel(model, **options)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * model.body_count, deterministic=deterministic)
    states = [model.state(requires_grad=True) for _ in range(settle + steps + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    settling, control = model.control(), model.control()
    control.joint_f.assign(force)
    for k in range(settle + steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        live = k >= settle
        with tape if tape is not None and live else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control if live else settling, contacts, _DT)
    final = states[-1]
    loss = float(weights[0] @ final.joint_q.numpy() + weights[1] @ final.joint_qd.numpy())
    return loss, final, control, solver


def test_friction_patch_ellipsoid_matches_default(test, device):
    """The mirrored sweeps solve a coupled patch's anchors together, as the default step does."""
    # The last case solves friction in the final iterations only, so the earlier sweeps skip it.
    for adjoint, friction_iterations in (("unrolled", -1), ("truncated", -1), ("unrolled", 6)):
        options = {
            **_PATCH_OPTIONS,
            **_ELLIPSOID_OPTIONS,
            "contact_friction_position_iterations": friction_iterations,
        }
        inputs = _arm_on_box_inputs(_build_arm_on_box_stack(device, stack=False))
        reference, _ = _contact_scene_rollout(
            _build_arm_on_box_stack(device, requires_grad=False, stack=False), options, inputs, 40, differentiable=False
        )
        anchors, _ = _contact_scene_rollout(
            _build_arm_on_box_stack(device, requires_grad=False, stack=False),
            {**options, "friction_patch_limit_surface": "anchors"},
            inputs,
            40,
            differentiable=False,
        )
        # The ellipsoid gives no friction-coefficient gradient and this forward check reads no gradients: say so.
        mirrored = steel.DifferentiableOptions(
            pgs_adjoint=adjoint, forward="mirrored", friction_gradients=False, checked_parameters=()
        )
        result, _ = _contact_scene_rollout(
            _build_arm_on_box_stack(device, stack=False),
            {**options, "differentiable_options": mirrored},
            inputs,
            40,
            differentiable=True,
        )
        with test.subTest(pgs_adjoint=adjoint, contact_friction_position_iterations=friction_iterations):
            test.assertGreaterEqual(
                int(np.max(result._steel_differentiable_buffers.contacts.ellipsoid_partner.numpy())), 0
            )
            test.assertGreater(float(np.abs(anchors.joint_q.numpy() - reference.joint_q.numpy()).max()), 1.0e-3)
            for attribute in ("joint_q", "joint_qd"):
                np.testing.assert_allclose(
                    getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=1.0e-4
                )


def test_friction_patch_ellipsoid_gradient_matches_finite_difference(test, device):
    """Tape against central differences while a coupled patch slides and twists, for each supported adjoint."""
    model = _build_patch_box(device)
    rng = np.random.default_rng(3)
    weights = (rng.normal(size=model.joint_coord_count), rng.normal(size=model.joint_dof_count))
    # Past the patch's Coulomb budget along x, with a twist about the normal.
    force = np.array([32.0, 8.0, 0.0, 0.0, 0.0, 2.4], np.float32)
    precise = {"implicit_regularization": 1.0e-4, "implicit_refinement": 2}
    adjoints = {
        "unrolled": steel.DifferentiableOptions(pgs_adjoint="unrolled"),
        "implicit_mirrored": steel.DifferentiableOptions(pgs_adjoint="implicit", forward="mirrored", **precise),
        "implicit_production": steel.DifferentiableOptions(pgs_adjoint="implicit", **precise),
    }
    directions = [unit / np.linalg.norm(unit) for unit in rng.normal(size=(2, model.joint_dof_count))]
    differences = {}
    for name, differentiable_options in adjoints.items():
        options = {
            **_ELLIPSOID_OPTIONS,
            "iterations": 64,
            "nesterov_momentum": False,
            "differentiable": True,
            "differentiable_options": differentiable_options,
        }
        tape = wp.Tape()
        _, final, control, _ = _patch_box_loss(model, options, force, weights, tape=tape)
        test.assertGreaterEqual(int(np.max(final._steel_differentiable_buffers.contacts.ellipsoid_partner.numpy())), 0)
        tape.backward(
            grads={
                final.joint_q: wp.array(weights[0].astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(weights[1].astype(np.float32), dtype=float, device=device),
            }
        )
        gradient = control.joint_f.grad.numpy().astype(np.float64)
        forward = differentiable_options.forward
        for trial, direction in enumerate(directions):
            # Smaller steps sink into the float32 forward's noise.
            for eps in (1.0e-1, 5.0e-2, 3.0e-2):
                key = (forward, trial, eps)
                if key not in differences:
                    plus = _patch_box_loss(model, options, (force + eps * direction).astype(np.float32), weights)[0]
                    minus = _patch_box_loss(model, options, (force - eps * direction).astype(np.float32), weights)[0]
                    differences[key] = (plus - minus) / (2.0 * eps)
                fd = differences[key]
                with test.subTest(adjoint=name, trial=trial, eps=eps):
                    test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-4 + 2.0e-3 * abs(fd))


def _build_stretching_sheet_box(device, *, requires_grad=True):
    """The patch box on a static mesh sheet whose surface stretches along x about the box's center."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0, restitution=0.0)
    sheet = newton.Mesh.create_box(1.0, 1.0, 0.05, compute_inertia=False)
    sheet.enable_surface_velocity = True
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), mesh=sheet, cfg=cfg)
    body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_rpy(0.0, 0.0, 0.3)))
    builder.add_shape_box(body, hx=0.15, hy=0.08, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    points = sheet.mesh.points.numpy()
    sheet.mesh.velocities.assign(np.stack([6.0 * points[:, 0], np.zeros(len(points)), np.zeros(len(points))], axis=1))
    return model


def test_friction_patch_ellipsoid_twist_axis_gradient(test, device):
    """Tape against central differences while the surface under a sliding coupled patch stretches along its span.

    The stretch gives the patch's null couple a velocity, so the implicit adjoint's twist axis term is nonzero.
    """
    model = _build_stretching_sheet_box(device)
    rng = np.random.default_rng(3)
    weights = (rng.normal(size=model.joint_coord_count), rng.normal(size=model.joint_dof_count))
    force = np.array([32.0, 8.0, 0.0, 0.0, 0.0, 2.4], np.float32)
    precise = {"implicit_regularization": 1.0e-4, "implicit_refinement": 2}
    adjoints = {
        "unrolled": steel.DifferentiableOptions(pgs_adjoint="unrolled"),
        "implicit_mirrored": steel.DifferentiableOptions(pgs_adjoint="implicit", forward="mirrored", **precise),
        "implicit_production": steel.DifferentiableOptions(pgs_adjoint="implicit", **precise),
    }
    directions = [unit / np.linalg.norm(unit) for unit in rng.normal(size=(2, model.joint_dof_count))]
    deterministic = wp.DeterministicMode.RUN_TO_RUN
    gradients, differences = {}, {}
    for name, differentiable_options in adjoints.items():
        options = {
            **_ELLIPSOID_OPTIONS,
            "iterations": 64,
            "nesterov_momentum": False,
            "differentiable": True,
            "differentiable_options": differentiable_options,
        }
        tape = wp.Tape()
        _, final, control, solver = _patch_box_loss(
            model, options, force, weights, tape=tape, deterministic=deterministic
        )
        test.assertGreaterEqual(int(np.max(final._steel_differentiable_buffers.contacts.ellipsoid_partner.numpy())), 0)
        tape.backward(
            grads={
                final.joint_q: wp.array(weights[0].astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(weights[1].astype(np.float32), dtype=float, device=device),
            }
        )
        gradients[name] = gradient = control.joint_f.grad.numpy().astype(np.float64)
        if differentiable_options.pgs_adjoint == "implicit":
            # The twist axis term's C_bar block of the first step, the last one the backward ran.
            axis_block = solver._differentiable_step._ellipsoid_scratch["block_bar"].numpy()
            test.assertGreater(float(np.abs(axis_block).max()), 1.0e-2)
        forward = differentiable_options.forward
        for trial, direction in enumerate(directions):
            for eps in (5.0e-2, 3.0e-2, 2.0e-2):
                key = (forward, trial, eps)
                if key not in differences:
                    losses = [
                        _patch_box_loss(
                            model,
                            options,
                            (force + sign * eps * direction).astype(np.float32),
                            weights,
                            deterministic=deterministic,
                        )[0]
                        for sign in (1.0, -1.0)
                    ]
                    differences[key] = (losses[0] - losses[1]) / (2.0 * eps)
                fd = differences[key]
                with test.subTest(adjoint=name, trial=trial, eps=eps):
                    test.assertAlmostEqual(float(gradient @ direction), fd, delta=3.0e-4 + 2.0e-3 * abs(fd))
    # Both differentiate the mirrored forward's solution.
    np.testing.assert_allclose(gradients["implicit_mirrored"], gradients["unrolled"], rtol=0.0, atol=1.0e-4)


def test_friction_patch_ellipsoid_forward_residual(test, device):
    """The production forward's convergence check sweeps a coupled patch on its ellipsoid, densely or not."""
    model = _build_patch_box(device)
    force = np.array([32.0, 8.0, 0.0, 0.0, 0.0, 2.4], np.float32)
    weights = (np.zeros(model.joint_coord_count), np.zeros(model.joint_dof_count))
    for policy in ("flag", "refine"):
        # The ellipsoid gives no friction-coefficient gradient and this residual check reads none: say so.
        differentiable_options = steel.DifferentiableOptions(
            world_diagnostics=True,
            forward_residual_policy=policy,
            friction_gradients=False,
            checked_parameters=(),
        )
        options = {
            **_ELLIPSOID_OPTIONS,
            "iterations": 64,
            "differentiable": True,
            "differentiable_options": differentiable_options,
        }
        _, final, _, solver = _patch_box_loss(model, options, force, weights, tape=wp.Tape())
        diagnostics = solver.differentiable_diagnostics(final)
        with test.subTest(forward_residual_policy=policy):
            test.assertEqual(int(diagnostics.flags.numpy()[0]) & steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED, 0)
            test.assertLess(float(diagnostics.forward_residual.numpy()[0]), 1.0e-4)


def test_friction_patch_ellipsoid_skipped_sweep_reads_no_stale_output(test, device):
    """A sweep that skips friction reads the upper anchor's rows from its input, whatever its output held.

    It then matches the same sweep with uncoupled anchors, since it solves no friction row."""
    model = _build_patch_box(device)
    options = {
        **_ELLIPSOID_OPTIONS,
        "iterations": 16,
        "contact_friction_position_iterations": 4,
        "differentiable": True,
        "differentiable_options": steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored"),
    }
    force = np.array([32.0, 8.0, 0.0, 0.0, 0.0, 2.4], np.float32)
    weights = (np.zeros(model.joint_coord_count), np.zeros(model.joint_dof_count))
    _, final, _, solver = _patch_box_loss(model, options, force, weights, steps=1)
    c = final._steel_differentiable_buffers.contacts
    rows = int(c.row_count.numpy()[0])
    partner = c.ellipsoid_partner.numpy()[0]
    lower = int(np.argmax(partner >= 0))
    upper = int(partner[lower])
    test.assertGreaterEqual(upper, 0)
    # The upper anchor's normal row sits between the anchors and couples to the upper anchor's rows.
    test.assertGreater(float(np.abs(c.C.numpy()[0, upper - 1, upper : upper + 2]).max()), 0.0)
    impulses_in = wp.array(np.full(c.impulses[0].shape, 0.25, np.float32), dtype=float, device=device)
    kernels = [_dense_pgs_sweep] + ([_dense_pgs_sweep_tiled] if wp.get_device(device).is_cuda else [])
    for kernel in kernels:
        outputs = []
        for patches, fill in ((2, 0.0), (2, 0.7), (1, 0.7)):
            out = wp.array(np.full(c.impulses[0].shape, fill, np.float32), dtype=float, device=device)
            tiled = kernel is _dense_pgs_sweep_tiled
            wp.launch(
                kernel,
                dim=(1, TILE_LANES) if tiled else 1,
                block_dim=TILE_LANES if tiled else 256,
                inputs=[
                    c.row_count,
                    c.diag,
                    c.C,
                    c.rhs,
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    c.row_w,
                    int(solver._regularization_enabled),
                    solver._relaxation,
                    1,
                    patches,
                    c.ring,
                    c.drive_bias,
                    c.drive_velocity_scale,
                    c.drive_impulse_scale,
                    c.drive_max_impulse,
                    impulses_in,
                ],
                outputs=[wp.zeros_like(c.residuals[0]), wp.zeros_like(c.pair_load[0]), out],
                device=device,
            )
            outputs.append(out.numpy()[0, :rows])
        with test.subTest(kernel=kernel.key):
            np.testing.assert_array_equal(outputs[1], outputs[0])
            np.testing.assert_array_equal(outputs[2], outputs[0])


def test_friction_patch_island_refinement_matches_compact(test, device):
    """Refined implicit gradients of a world solved by islands match a world small enough for the compact solve."""

    def gradient(count, surface):
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
        builder.add_ground_plane(cfg=cfg)
        for k in range(count):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.6 * k, 0.0, 0.0495), wp.quat_rpy(0.0, 0.0, 0.3)))
            builder.add_shape_box(body, hx=0.15, hy=0.08, hz=0.05, cfg=cfg)
        model = builder.finalize(device=device, requires_grad=True)
        model.rigid_contact_max = 64 * count
        options = {
            **_ELLIPSOID_OPTIONS,
            "friction_patch_limit_surface": surface,
            "iterations": 64,
            "differentiable": True,
            "differentiable_options": steel.DifferentiableOptions(
                implicit_regularization=1.0e-2, implicit_refinement=2
            ),
        }
        force = np.tile(np.array([32.0, 8.0, 0.0, 0.0, 0.0, 2.4], np.float32), count)
        weights = (np.zeros(model.joint_coord_count), np.tile([0.3, -0.2, 0.1, 0.5, -0.4, 0.2], count))
        tape = wp.Tape()
        _, final, control, solver = _patch_box_loss(model, options, force, weights, tape=tape)
        tape.backward(grads={final.joint_qd: wp.array(weights[1].astype(np.float32), dtype=float, device=device)})
        active = int(solver._differentiable_step._mf_implicit_scratch["active_count"].numpy()[0])
        return control.joint_f.grad.numpy().reshape(count, 6), active

    for surface in ("anchors", "ellipsoid"):
        compact, compact_active = gradient(1, surface)
        islands, island_active = gradient(24, surface)
        with test.subTest(friction_patch_limit_surface=surface):
            test.assertLessEqual(compact_active, 128)
            test.assertGreater(island_active, 128)
            np.testing.assert_allclose(islands, np.broadcast_to(compact, islands.shape), rtol=0.0, atol=1.5e-6)


# Every option a production Steel profile sets, so each is either accepted here or listed as rejected.
_PRODUCTION_PROFILE = {
    "iterations": 32,
    "velocity_iterations": 0,
    "contact_regularization": 0.01,
    "articulation_constraint_max": 1024,
    "free_body_constraint_max": 4096,
    "row_schedule": "interleaved",
    "articulated_contact_response": "immediate",
    "drive_mode": "augmented",
    "baumgarte": 0.2,
    "cfm": 1.0e-6,
    "contact_warmstart": False,
    "update_mass_matrix_interval": 1,
    "contact_speculative_scale": 1.0,
    "contact_friction_gap_max": 0.001,
    "contact_friction_position_iterations": -1,
    "contact_shared_anchor": True,
    "contact_friction_shared_anchor": True,
    "friction_anchor_beta": 0.2,
    "deterministic": wp.DeterministicMode.RUN_TO_RUN,
    "enable_joint_limits": True,
    "joint_limit_activation_gap": 0.2,
    "enable_joint_velocity_limits": True,
    "velocity_limit_activation_fraction": 0.7,
    "enable_bilateral_preelimination": False,
    "contact_torsion_device": True,
    "contact_compliance": False,
    "enable_restitution": True,
    "warn_constraint_overflow": True,
    "row_watermark": True,
    "enable_sleeping": True,
    "sleep_linear_threshold": 0.05,
    "sleep_angular_threshold": 0.15,
    "sleep_quiet_time": 0.5,
    "sleep_skip_constraints": True,
    "free_rigid_rolling_friction": 0.001,
    "free_rigid_torsional_friction": 0.0,
}


def _build_gripper(device, *, requires_grad=True, round_fingers=False, worlds=1):
    """A lift and two prismatic fingers squeezing a free box on the ground, with contact torsion on every shape.

    The box carries the speed and depenetration bounds of production task objects. ``worlds > 1`` replicates the
    gripper and box over a shared ground.
    """
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.8, restitution=0.0)
    if worlds == 1:
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverSteel.register_custom_attributes(builder)
        builder.add_ground_plane(cfg=cfg)
        _add_gripper(builder, cfg, round_fingers)
    else:
        robot = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverSteel.register_custom_attributes(robot)
        _add_gripper(robot, cfg, round_fingers)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        newton.solvers.SolverSteel.register_custom_attributes(builder)
        builder.replicate(robot, worlds, spacing=(1.0, 0.0, 0.0))
        builder.add_ground_plane(cfg=cfg)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    set_torsion_radius(model, 0.01)
    return model


def _add_gripper(builder, cfg, round_fingers):
    # The rigid-body bounds production task objects carry.
    box = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()),
        custom_attributes={
            "steel:rigid_body_max_linear_velocity": 2.0,
            "steel:rigid_body_max_angular_velocity": 2.0 * math.pi,
            "steel:rigid_body_max_depenetration_velocity": 0.5,
        },
    )
    builder.add_shape_box(box, hx=0.05, hy=0.05, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(mu=0.8, density=200.0))
    lift = builder.add_link(
        mass=1.0, inertia=wp.mat33(np.eye(3) * 0.002), xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity())
    )
    fingers = []
    for side in (-1.0, 1.0):
        finger = builder.add_link(
            mass=0.2,
            inertia=wp.mat33(np.eye(3) * 2.0e-4),
            xform=wp.transform(wp.vec3(0.075 * side, 0.0, 0.05), wp.quat_identity()),
        )
        if round_fingers:
            builder.add_shape_sphere(finger, radius=0.02, cfg=cfg)
        else:
            builder.add_shape_box(finger, hx=0.015, hy=0.03, hz=0.03, cfg=cfg)
        fingers.append(finger)
    joints = [
        builder.add_joint_prismatic(
            -1,
            lift,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
            axis=(0.0, 0.0, 1.0),
            target_ke=400.0,
            target_kd=40.0,
            limit_lower=-0.02,
            limit_upper=0.3,
            velocity_limit=0.5,
            armature=0.01,
        )
    ]
    for side, finger in zip((-1.0, 1.0), fingers, strict=True):
        joints.append(
            builder.add_joint_prismatic(
                lift,
                finger,
                parent_xform=wp.transform(wp.vec3(0.075 * side, 0.0, 0.0), wp.quat_identity()),
                axis=(-side, 0.0, 0.0),
                target_ke=300.0,
                target_kd=20.0,
                limit_lower=-0.02,
                limit_upper=0.03,
                velocity_limit=0.3,
                armature=0.01,
            )
        )
    builder.add_articulation(joints)


def _production_solver(model, profile, differentiable=False):
    with warnings.catch_warnings():
        # The profile pairs patch friction with contact_shared_anchor, which warns about the combination.
        warnings.simplefilter("ignore", UserWarning)
        return SolverSteel(model, differentiable=differentiable, **profile)


def _production_pipeline(model):
    return newton.CollisionPipeline(
        model,
        rigid_contact_max=128,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        convex_face_clip=True,
        contact_matching="sticky",
        reduce_contacts=False,
    )


def _gripper_targets(control, lift):
    targets = control.joint_target_q.numpy()
    targets[-3:] = (lift, 0.03, 0.03)
    control.joint_target_q.assign(targets)


# The production profile, and the same with PhysX drive rows in place of the augmented drives.
_PRODUCTION_VARIANTS = {
    "augmented": _PRODUCTION_PROFILE,
    "rows": {**_PRODUCTION_PROFILE, "drive_mode": "rows", "fuse_joint_velocity_limits": False},
}


def test_production_profile_matches_default(test, device):
    """The production option set: each differentiable step matches the default step from the same state.

    The default's grasp is sensitive to rounding when the fingers land, so the steps are compared one at a time
    along the default's trajectory, a squeeze and a lift.
    """
    for name, profile in _PRODUCTION_VARIANTS.items():
        with test.subTest(drives=name):
            _check_production_profile_step(test, device, profile)


def _check_production_profile_step(test, device, profile):
    model = _build_gripper(device, requires_grad=False)
    reference_solver = _production_solver(model, profile)
    twin = _build_gripper(device)
    solver = _production_solver(twin, profile, differentiable=True)
    pipeline = _production_pipeline(model)
    states = [model.state() for _ in range(161)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control, twin_control = model.control(), twin.control()
    errors = []
    for k in range(160):
        for each in (control, twin_control):
            _gripper_targets(each, 0.0 if k < 40 else 0.1)
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        state = twin.state(requires_grad=True)
        state.joint_q.assign(states[k].joint_q)
        state.joint_qd.assign(states[k].joint_qd)
        newton.eval_fk(twin, state.joint_q, state.joint_qd, state)
        output = twin.state(requires_grad=True)
        reference_solver.step(states[k], states[k + 1], control, contacts, 1.0 / 240.0)
        solver.step(state, output, twin_control, contacts, 1.0 / 240.0)
        errors.append(float(np.abs(output.joint_qd.numpy() - states[k + 1].joint_qd.numpy()).max()))
    # The fingers lift the box off the ground.
    test.assertGreater(float(states[-1].body_q.numpy()[0][2]), 0.09)
    test.assertLess(max(errors), 2.0e-5)


def test_production_profile_gradient_matches_finite_difference(test, device):
    """Tape against central differences of the lift and finger targets, after a grasp, with the production options.

    Round fingers keep the grasp to one contact per finger; flat fingers make the force split indeterminate.
    """
    for name, profile in _PRODUCTION_VARIANTS.items():
        with test.subTest(drives=name):
            _check_production_profile_gradient(test, device, profile)


def _check_production_profile_gradient(test, device, profile):
    model = _build_gripper(device, round_fingers=True)
    rng = np.random.default_rng(2)
    weights_q = rng.normal(size=model.joint_coord_count)
    weights_qd = rng.normal(size=model.joint_dof_count)
    # One step: within a few more the grasp meets contact events, where the differences jump between step sizes.
    settle, steps = 30, 1
    base = np.array([0.1, 0.03, 0.03], np.float32)

    def loss_of(target, tape=None):
        # The test reads target (control) gradients only: check no model-array gradients.
        solver = _production_solver(
            model, {**profile, "differentiable_options": _MIRRORED_STATE_GRADIENTS}, differentiable=True
        )
        pipeline = _production_pipeline(model)
        states = [model.state(requires_grad=True) for _ in range(settle + steps + 1)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        settling, control = model.control(), model.control()
        _gripper_targets(settling, 0.0)
        targets = control.joint_target_q.numpy()
        targets[-3:] = target
        control.joint_target_q.assign(targets)
        rows = []
        for k in range(settle + steps):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            live = k >= settle
            with tape if (tape is not None and live) else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], control if live else settling, contacts, 1.0 / 240.0)
            if live:
                rows.append(int(states[k + 1]._steel_differentiable_buffers.contacts.row_count.numpy()[0]))
        final = states[-1]
        return float(weights_q @ final.joint_q.numpy() + weights_qd @ final.joint_qd.numpy()), final, control, rows

    tape = wp.Tape()
    _, final, control, rows = loss_of(base, tape)
    tape.backward(
        grads={
            final.joint_q: wp.array(weights_q.astype(np.float32), dtype=float, device=device),
            final.joint_qd: wp.array(weights_qd.astype(np.float32), dtype=float, device=device),
        }
    )
    gradient = control.joint_target_q.grad.numpy()[-3:].astype(np.float64)
    test.assertGreater(min(rows), 0)
    for trial in range(2):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        # Contact and stick/slip events make isolated step sizes see a different regime: take the median.
        differences = []
        for eps in (3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2):
            plus = loss_of((base + eps * direction).astype(np.float32))[0]
            minus = loss_of((base - eps * direction).astype(np.float32))[0]
            differences.append((plus - minus) / (2.0 * eps))
        fd = float(np.median(differences))
        with test.subTest(trial=trial):
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_effort_limited_chain(device, effort_limit, *, requires_grad=True):
    model = _build_chain(device, drives=True, requires_grad=requires_grad)
    if effort_limit is not None:
        model.joint_effort_limit.fill_(effort_limit)
    return model


def test_drive_rows_match_default(test, device):
    """PhysX drive rows follow the matrix-free solve, with and without the drive force clamp."""
    for effort_limit in (None, 10.0):
        for extra in ({}, {"deterministic": wp.DeterministicMode.RUN_TO_RUN}):
            options = {"iterations": 12, "drive_mode": "rows", **extra}
            inputs = _random_inputs(_build_chain(device, drives=True), seed=0)
            model = _build_effort_limited_chain(device, effort_limit, requires_grad=False)
            reference, _, _ = _rollout(model, SolverSteel(model, **options), inputs, 30, rotate=True)
            model = _build_chain(device, requires_grad=False)
            undriven, _, _ = _rollout(model, SolverSteel(model, **options), inputs, 30, rotate=True)
            model = _build_effort_limited_chain(device, effort_limit)
            result, _, _ = _rollout(model, SolverSteel(model, differentiable=True, **options), inputs, 30)
            with test.subTest(effort_limit=effort_limit, **extra):
                test.assertGreater(float(np.abs(undriven.joint_qd.numpy() - reference.joint_qd.numpy()).max()), 0.5)
                for attribute in ("joint_q", "joint_qd"):
                    np.testing.assert_allclose(
                        getattr(result, attribute).numpy(), getattr(reference, attribute).numpy(), rtol=0.0, atol=2.0e-5
                    )


def test_drive_rows_gradient_matches_finite_difference(test, device):
    """Tape against central differences through PhysX drive rows, with free and partly clamped drive forces."""
    steps, eps = 3, 1.0e-2
    for effort_limit in (None, 10.0):
        model = _build_effort_limited_chain(device, effort_limit)
        # Input gradients only: zero-gain DOFs get no drive row (so no gain gradient), and the test reads none.
        solver = SolverSteel(
            model,
            differentiable=True,
            iterations=12,
            drive_mode="rows",
            differentiable_options=_MIRRORED_STATE_GRADIENTS,
        )
        inputs = _random_inputs(model, seed=1)
        rng = np.random.default_rng(2)
        wq = rng.normal(size=model.joint_coord_count)
        wqd = rng.normal(size=model.joint_dof_count)

        def loss_of(values, tape=None, model=model, solver=solver, wq=wq, wqd=wqd):
            final, initial, control = _rollout(model, solver, values, steps, tape=tape)
            return float(wq @ final.joint_q.numpy() + wqd @ final.joint_qd.numpy()), final, initial, control

        tape = wp.Tape()
        _, final, initial, control = loss_of(inputs, tape)
        tape.backward(
            grads={
                final.joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
                final.joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
            }
        )
        gradients = {
            "joint_q": initial.joint_q.grad.numpy(),
            "joint_qd": initial.joint_qd.grad.numpy(),
            "joint_target_q": control.joint_target_q.grad.numpy(),
            "joint_target_qd": control.joint_target_qd.grad.numpy(),
        }
        for key, gradient in gradients.items():
            direction = rng.normal(size=gradient.shape[0])
            direction /= np.linalg.norm(direction)
            plus = loss_of(dict(inputs, **{key: (inputs[key] + eps * direction).astype(np.float32)}))[0]
            minus = loss_of(dict(inputs, **{key: (inputs[key] - eps * direction).astype(np.float32)}))[0]
            fd = (plus - minus) / (2.0 * eps)
            with test.subTest(effort_limit=effort_limit, input=key):
                test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_speed_limited_boxes(device, *, requires_grad=True):
    """Two free boxes with a 1 m/s and 2 rad/s speed limit, one on the ground and one in the air."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    newton.solvers.SolverSteel.register_custom_attributes(builder)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.3, restitution=0.0)
    builder.add_ground_plane(cfg=cfg)
    for height in (0.0995, 1.0):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(0.0, 2.0 * height, height), wp.quat_identity()),
            custom_attributes={
                "steel:rigid_body_max_linear_velocity": 1.0,
                "steel:rigid_body_max_angular_velocity": 2.0,
            },
        )
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _speed_limited_inputs(model):
    joint_qd = np.tile(np.array([3.0, -0.4, 0.0, 0.5, -1.0, 4.0], np.float32), 2)
    return {"joint_q": model.joint_q.numpy().copy(), "joint_qd": joint_qd, "joint_f": np.zeros(12, np.float32)}


def test_rigid_velocity_limits_match_default(test, device):
    """Free bodies' linear and angular speed limits are solved as the matrix-free route's velocity-limit rows."""
    for fraction in (0.0, 0.7):
        options = {
            "friction_anchor_beta": 0.0,
            "iterations": 8,
            "velocity_limit_activation_fraction": fraction,
            "articulation_constraint_max": 64,
        }
        inputs = _speed_limited_inputs(_build_speed_limited_boxes(device))
        reference, solver = _contact_scene_rollout(
            _build_speed_limited_boxes(device, requires_grad=False), options, inputs, 10, differentiable=False
        )
        test.assertTrue(solver._has_rigid_body_velocity_limits)
        result, _ = _contact_scene_rollout(_build_speed_limited_boxes(device), options, inputs, 10, differentiable=True)
        with test.subTest(velocity_limit_activation_fraction=fraction):
            # Both boxes end within their limits, from three times the linear one.
            test.assertLess(float(np.abs(reference.joint_qd.numpy()[:3]).max()), 1.0 + 1.0e-4)
            np.testing.assert_allclose(result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1.0e-5)


def test_rigid_velocity_limit_rows_report_overflow(test, device):
    """Speed-limit rows past articulation_constraint_max fail check_constraint_capacity; enough capacity passes."""
    for capacity, overflows in ((4, True), (32, False)):
        model = _build_speed_limited_boxes(device)
        values = _speed_limited_inputs(model)
        solver = SolverSteel(
            model,
            differentiable=True,
            friction_anchor_beta=0.0,
            articulation_constraint_max=capacity,
            iterations=8,
        )
        state, output = model.state(requires_grad=True), model.state(requires_grad=True)
        state.joint_q.assign(values["joint_q"])
        state.joint_qd.assign(values["joint_qd"])
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver.step(state, output, model.control(), None, 1.0 / 240.0)
        with test.subTest(capacity=capacity):
            test.assertEqual(bool(solver.constraint_overflow.numpy().any()), overflows)
            if overflows:
                with test.assertRaises(RuntimeError):
                    solver.check_constraint_capacity()
            else:
                solver.check_constraint_capacity()
                test.assertLess(float(np.abs(output.joint_qd.numpy()).max()), 2.0 + 1.0e-3)


def test_rigid_velocity_limits_gradient_matches_finite_difference(test, device):
    """Tape against central differences with active free-body speed-limit rows."""
    model = _build_speed_limited_boxes(device)
    options = {
        "friction_anchor_beta": 0.0,
        "iterations": 8,
        "articulation_constraint_max": 64,
    }
    solver = SolverSteel(model, differentiable=True, **options)
    inputs = _speed_limited_inputs(model)
    rng = np.random.default_rng(23)
    weights = rng.normal(size=12)

    def loss_of(joint_qd, tape=None):
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
        states = [model.state(requires_grad=True) for _ in range(5)]
        states[0].joint_qd.assign(joint_qd)
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        for k in range(4):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            with tape if tape is not None else contextlib.nullcontext():
                solver.step(states[k], states[k + 1], None, contacts, _DT)
        return float(weights @ states[-1].joint_qd.numpy()), states

    tape = wp.Tape()
    _, states = loss_of(inputs["joint_qd"], tape)
    tape.backward(grads={states[-1].joint_qd: wp.array(weights.astype(np.float32), dtype=float, device=device)})
    gradient = states[0].joint_qd.grad.numpy().astype(np.float64)
    # Smaller steps are dominated by float32 rounding of the four-step rollout.
    eps = 1.0e-2
    for trial in range(3):
        direction = rng.normal(size=12)
        direction /= np.linalg.norm(direction)
        plus = loss_of((inputs["joint_qd"] + eps * direction).astype(np.float32))[0]
        minus = loss_of((inputs["joint_qd"] - eps * direction).astype(np.float32))[0]
        fd = (plus - minus) / (2.0 * eps)
        with test.subTest(trial=trial):
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def _build_kinematic_belt(device, *, requires_grad=True):
    """A free box on a kinematic belt."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0, restitution=0.0, density=500.0)
    belt = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()))
    builder.add_shape_box(belt, hx=2.0, hy=2.0, hz=0.05, cfg=cfg)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    builder.body_flags[belt] = int(newton.BodyFlags.KINEMATIC)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _kinematic_inputs(model):
    joint_qd = np.zeros(model.joint_dof_count, np.float32)
    # The belt moves at 0.5 m/s along x.
    joint_qd[0] = 0.5
    return {"joint_q": model.joint_q.numpy().copy(), "joint_qd": joint_qd, "joint_f": np.zeros_like(joint_qd)}


def test_kinematic_bodies_match_default(test, device):
    """Kinematic bodies drive contact rows through their prescribed velocity, as in the default step."""
    for beta in (0.0, 0.2):
        options = {
            "friction_anchor_beta": beta,
            "iterations": 32,
            "articulation_constraint_max": 64,
        }
        inputs = _kinematic_inputs(_build_kinematic_belt(device))
        reference, _ = _contact_scene_rollout(
            _build_kinematic_belt(device, requires_grad=False),
            options,
            inputs,
            60,
            differentiable=False,
            dt=1.0 / 240.0,
        )
        result, _ = _contact_scene_rollout(
            _build_kinematic_belt(device), options, inputs, 60, differentiable=True, dt=1.0 / 240.0
        )
        with test.subTest(friction_anchor_beta=beta):
            # The belt drags the box to its speed.
            test.assertAlmostEqual(float(reference.joint_qd.numpy()[6]), 0.5, delta=1.0e-3)
            np.testing.assert_allclose(result.joint_qd.numpy(), reference.joint_qd.numpy(), rtol=0.0, atol=1.0e-5)


def _build_surface_belt(device, *, requires_grad=True):
    """A free box on a static mesh belt whose surface moves at 0.5 m/s along x."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, gap=0.0, restitution=0.0, density=500.0)
    belt = newton.Mesh.create_box(2.0, 2.0, 0.05, compute_inertia=False)
    belt.enable_surface_velocity = True
    builder.add_shape_mesh(-1, xform=wp.transform((0.0, 0.0, -0.05), wp.quat_identity()), mesh=belt, cfg=cfg)
    box = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.1, hy=0.1, hz=0.05, cfg=cfg)
    model = builder.finalize(device=device, requires_grad=requires_grad)
    belt.mesh.velocities.fill_(wp.vec3(0.5, 0.0, 0.0))
    return model


def test_surface_velocity_matches_default(test, device):
    """A moving mesh surface drives the friction rows and anchor history as in the default step.

    Mesh contacts come in thread order, so both steps use deterministic collision and row order. Anchor release
    amplifies rounding over many sliding steps, so each step is compared from the default's state.
    """
    for beta in (0.0, 0.2):
        options = {
            "friction_anchor_beta": beta,
            "iterations": 32,
            "articulation_constraint_max": 64,
            "deterministic": wp.DeterministicMode.RUN_TO_RUN,
        }
        model, twin = _build_surface_belt(device, requires_grad=False), _build_surface_belt(device)
        reference_solver = SolverSteel(model, **options)
        solver = SolverSteel(twin, differentiable=True, **options)
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        contacts = pipeline.contacts()
        states = [model.state() for _ in range(61)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        errors = []
        for k in range(60):
            pipeline.collide(states[k], contacts)
            state, output = twin.state(requires_grad=True), twin.state(requires_grad=True)
            state.joint_q.assign(states[k].joint_q)
            state.joint_qd.assign(states[k].joint_qd)
            newton.eval_fk(twin, state.joint_q, state.joint_qd, state)
            reference_solver.step(states[k], states[k + 1], None, contacts, 1.0 / 240.0)
            solver.step(state, output, None, contacts, 1.0 / 240.0)
            errors.append(float(np.abs(output.joint_qd.numpy() - states[k + 1].joint_qd.numpy()).max()))
        with test.subTest(friction_anchor_beta=beta):
            test.assertAlmostEqual(float(states[-1].joint_qd.numpy()[0]), 0.5, delta=5.0e-3)
            test.assertLess(max(errors), 2.0e-5)


def test_kinematic_velocity_gradient_matches_finite_difference(test, device):
    """Tape against central differences of the box's and the kinematic belt's initial velocities.

    The contacts are frozen: a turning belt also turns the contact normals, which are stop-gradient.
    """
    model = _build_kinematic_belt(device)
    solver = SolverSteel(model, differentiable=True, friction_anchor_beta=0.0, iterations=32)
    inputs = _kinematic_inputs(model)
    rng = np.random.default_rng(29)
    weights = rng.normal(size=model.joint_dof_count)

    _, contacts = _free_body_rollout(model, solver, inputs["joint_q"], inputs["joint_qd"], 5, 1.0 / 240.0)

    def loss_of(joint_qd, tape=None):
        states, _ = _free_body_rollout(
            model, solver, inputs["joint_q"], joint_qd, 5, 1.0 / 240.0, contacts=contacts, tape=tape
        )
        return float(weights @ states[-1].joint_qd.numpy()), states

    tape = wp.Tape()
    _, states = loss_of(inputs["joint_qd"], tape)
    tape.backward(grads={states[-1].joint_qd: wp.array(weights.astype(np.float32), dtype=float, device=device)})
    gradient = states[0].joint_qd.grad.numpy().astype(np.float64)
    # The belt's velocity reaches the box only through the friction rows' target.
    test.assertGreater(abs(float(gradient[0])), 0.1)
    eps = 1.0e-3
    for trial in range(3):
        direction = rng.normal(size=model.joint_dof_count)
        direction /= np.linalg.norm(direction)
        plus = loss_of((inputs["joint_qd"] + eps * direction).astype(np.float32))[0]
        minus = loss_of((inputs["joint_qd"] - eps * direction).astype(np.float32))[0]
        fd = (plus - minus) / (2.0 * eps)
        with test.subTest(trial=trial):
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=2.0e-3 * max(1.0, abs(fd)))


def test_deterministic_gradients_repeat(test, device):
    """With deterministic=RUN_TO_RUN, repeated rollouts from the same state give bitwise-identical gradients."""
    model = _build_gripper(device)
    gradients = []
    for _ in range(3):
        solver = _production_solver(model, _PRODUCTION_PROFILE, differentiable=True)
        pipeline = _production_pipeline(model)
        states = [model.state(requires_grad=True) for _ in range(21)]
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control()
        _gripper_targets(control, 0.0)
        tape = wp.Tape()
        for k in range(20):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, 1.0 / 240.0)
        tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
        gradients.append(
            np.concatenate(
                [states[0].joint_q.grad.numpy(), states[0].joint_qd.grad.numpy(), control.joint_target_q.grad.numpy()]
            )
        )
    test.assertTrue(np.all(np.isfinite(gradients[0])))
    test.assertGreater(float(np.abs(gradients[0]).max()), 0.0)
    for repeat in gradients[1:]:
        np.testing.assert_array_equal(repeat, gradients[0])


_OBSERVABLE_KINDS = {
    newton.solvers.SolverBase.ObservableKind.CONTACT_F,
    newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F,
}


def _observed_rollout(model, options, inputs, steps, *, differentiable, tape=None, dt=_DT):
    """Step a contact scene and return each step's state, CONTACT_F and BODY_PARENT_F observables."""
    solver = SolverSteel(model, differentiable=differentiable, **options)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(inputs["joint_q"])
    states[0].joint_qd.assign(inputs["joint_qd"])
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(inputs["joint_f"])
    records = []
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        # Fresh buffers per step so the tape seeds only the last step's observables.
        observables = solver.observables(_OBSERVABLE_KINDS, contacts=contacts)
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts, dt, observables=observables)
        records.append(
            (
                observables.contact_f.numpy().copy(),
                observables.body_parent_f.numpy().copy(),
            )
        )
    return states, control, observables, records


def test_observables_reuse_output_state(test, device):
    """Stepping into a used output state, also with no contacts and in a replayed graph, publishes this step's wrenches."""
    model = _build_box_chain_on_plane(device)
    values = _contact_inputs(model)
    solver = SolverSteel(model, differentiable=True, friction_anchor_beta=0.0, iterations=16)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    contacts = pipeline.contacts()
    state = model.state(requires_grad=True)
    state.joint_q.assign(values["joint_q"])
    state.joint_qd.assign(values["joint_qd"])
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    control.joint_f.assign(values["joint_f"])
    pipeline.collide(state, contacts)
    count = contacts.rigid_contact_count.numpy().copy()
    test.assertGreater(int(count[0]), 0)
    observables = solver.observables(_OBSERVABLE_KINDS, contacts=contacts)

    def published(output, touching):
        contacts.rigid_contact_count.assign(count if touching else np.zeros_like(count))
        solver.step(state, output, control, contacts, _DT, observables=observables)
        return observables.contact_f.numpy().copy(), observables.body_parent_f.numpy().copy()

    touching = published(model.state(requires_grad=True), True)
    apart = published(model.state(requires_grad=True), False)
    test.assertGreater(float(np.abs(touching[1] - apart[1]).max()), 1.0)
    reused = model.state(requires_grad=True)
    for expected, contact in ((touching, True), (touching, True), (apart, False)):
        for value, value_expected in zip(published(reused, contact), expected, strict=True):
            np.testing.assert_array_equal(value, value_expected)
    if wp.get_device(device).is_cuda:
        contacts.rigid_contact_count.assign(count)
        with wp.ScopedCapture(device) as capture:
            solver.step(state, reused, control, contacts, _DT, observables=observables)
        for _ in range(2):
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(observables.body_parent_f.numpy(), touching[1], rtol=1.0e-6, atol=1.0e-5)


def test_observables_match_default(test, device):
    """CONTACT_F and BODY_PARENT_F of the differentiable step follow the default step's."""
    scenes = [
        (
            "box_chain",
            lambda requires_grad: _build_box_chain_on_plane(device, requires_grad=requires_grad),
            {},
            _contact_inputs,
        )
    ]
    if wp.get_device(device).is_cuda:
        scenes.append(
            (
                "arm_on_boxes",
                lambda requires_grad: _build_arm_on_box_stack(device, requires_grad=requires_grad),
                {"articulation_constraint_max": 64, "contact_regularization": 0.01},
                _arm_on_box_inputs,
            )
        )
        # The rolling and spin rows' torques enter the free body's contact wrench.
        scenes.append(
            (
                "rolling_sphere",
                lambda requires_grad: _build_free_shape(device, "sphere", requires_grad=requires_grad),
                _free_rigid_angular_options(0.02, 0.01),
                lambda model: _rolling_inputs("sphere"),
            )
        )
    for name, build, extra, make_inputs in scenes:
        options = {"friction_anchor_beta": 0.0, "iterations": 16, **extra}
        model = build(False)
        inputs = make_inputs(model)
        _, _, _, reference = _observed_rollout(model, options, inputs, 6, differentiable=False)
        _, _, _, result = _observed_rollout(build(True), options, inputs, 6, differentiable=True)
        for k, (expected, actual) in enumerate(zip(reference, result, strict=True)):
            with test.subTest(scene=name, step=k):
                test.assertGreater(float(np.abs(expected[0]).max()), 0.0)
                for value, value_ref in zip(actual, expected, strict=True):
                    np.testing.assert_allclose(value, value_ref, rtol=1.0e-4, atol=1.0e-3)


def test_observables_gradient_matches_finite_difference(test, device):
    """Tape against central differences of a loss on CONTACT_F and BODY_PARENT_F."""
    model = _build_box_chain_on_plane(device)
    inputs = _contact_inputs(model)
    options = {"friction_anchor_beta": 0.0, "iterations": 16}
    rng = np.random.default_rng(31)
    contact_weights = rng.normal(size=(64, 6)).astype(np.float32)
    parent_weights = rng.normal(size=(model.body_count, 6)).astype(np.float32)

    def loss_of(joint_f, tape=None):
        values = {**inputs, "joint_f": joint_f}
        _, control, observables, records = _observed_rollout(model, options, values, 3, differentiable=True, tape=tape)
        contact, parent = records[-1]
        return float(np.sum(contact_weights * contact) + np.sum(parent_weights * parent)), control, observables

    tape = wp.Tape()
    _, control, observables = loss_of(inputs["joint_f"], tape)
    tape.backward(
        grads={
            observables.contact_f: wp.array(contact_weights, dtype=wp.spatial_vector, device=device),
            observables.body_parent_f: wp.array(parent_weights, dtype=wp.spatial_vector, device=device),
        }
    )
    gradient = control.joint_f.grad.numpy().astype(np.float64)
    test.assertGreater(float(np.abs(gradient).max()), 0.0)
    # Large step: the float32 loss is too noisy for central differences below this.
    eps = 1.0e-1
    for trial in range(3):
        direction = rng.normal(size=model.joint_dof_count)
        direction /= np.linalg.norm(direction)
        plus = loss_of((inputs["joint_f"] + eps * direction).astype(np.float32))[0]
        minus = loss_of((inputs["joint_f"] - eps * direction).astype(np.float32))[0]
        fd = (plus - minus) / (2.0 * eps)
        with test.subTest(trial=trial):
            test.assertAlmostEqual(float(gradient @ direction), fd, delta=5.0e-3 * max(1.0, abs(fd)))


def test_taped_kernels_keep_adjoints(test, device):
    """Every launch the step records has an adjoint, although the Steel kernel modules disable them."""
    for model in (_build_box_chain_on_plane(device), _build_free_shape(device, "box")):
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
        state, output = model.state(requires_grad=True), model.state(requires_grad=True)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        contacts = pipeline.contacts()
        pipeline.collide(state, contacts)
        test.assertGreater(int(contacts.rigid_contact_count.numpy()[0]), 0)
        solver = SolverSteel(model, differentiable=True, friction_anchor_beta=0.0)
        tape = wp.Tape()
        with tape:
            solver.step(state, output, None, contacts, _DT)
        kernels = [launch[0] for launch in tape.launches if not callable(launch)]
        test.assertGreater(len(kernels), 0)
        for kernel in kernels:
            enabled = kernel.options.get("enable_backward", kernel.module.options.get("enable_backward"))
            with test.subTest(kernel=kernel.key):
                test.assertTrue(enabled)


class TestSteelDifferentiable(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_rejects_unsupported_configs,
        test_rejects_free_body_rolling_with_articulations,
        test_rejects_response_provider,
        test_rejects_total_drive_saturation,
        test_rejects_patch_jacobi_without_its_sweeps,
        test_collide_inside_tape_matches_collide_outside,
        test_sleeping_option_warns,
        test_contact_torsion_refusal_names_the_cause,
        test_forward_matches_default,
        test_gradient_matches_finite_difference,
        test_gradient_matches_analytic_pendulum,
        test_model_parameter_gradients_match_finite_difference,
        test_linear_damping_matches_default_and_scales_adjoint,
        test_repeated_backward_is_stable,
        test_contact_forward_matches_default,
        test_articulated_depenetration_clamp_matches_default,
        test_drive_stiffness_theta_matches_default,
        test_non_root_free_joint_matches_default,
        test_contact_gradient_matches_finite_difference,
        test_friction_gradient_matches_finite_difference,
        test_substeps_gradient_matches_finite_difference,
        test_substeps_shared_contact_batch_requires_untaped_steps,
        test_gradient_view_keeps_pool_alive,
        test_sphere_multistep_gradient_flow,
        test_sphere_friction_matches_default_and_finite_difference,
        test_repeated_rollouts_reuse_buffers,
        test_restitution_bounce_matches_default_and_finite_difference,
        test_material_combine_matches_default,
        test_sliding_box_velocity_jacobian,
        test_frictional_impact_matches_default,
        test_contact_law_options,
        test_contact_hertz_bias_matches_default,
        test_frictionless_mode_matches_default,
        test_isotropic_friction_orientation_gradient,
        test_friction_pair_off_diagonal_gradient,
        test_friction_pair_gradient_scale_invariance,
        test_rank_one_friction_pose_gradient,
        test_friction_pair_shift_dominated_slide,
        test_patch_ellipsoid_adjoint_matches_finite_differences,
        test_free_body_rows_use_dense_capacity,
        test_taped_kernels_keep_adjoints,
        test_runtime_disabled_tree_joint_is_reported,
        test_unarticulated_body_contact_matches_default,
        test_joint_limits_match_default,
        test_joint_limits_gradient_matches_finite_difference,
        test_kinematic_bodies_match_default,
        test_kinematic_velocity_gradient_matches_finite_difference,
        test_observables_match_default,
        test_observables_gradient_matches_finite_difference,
        test_observables_reuse_output_state,
        test_deterministic_contacts_match_default,
    ):
        add_function_test(TestSteelDifferentiable, _test.__name__, _test, devices=[_device])
    if _device.is_cuda:
        # Contact torsion and free-body angular friction require CUDA; the other scenes here run on CUDA only
        # to bound CPU test time.
        for _test in (
            test_serial_contacts_match_default,
            test_contact_torsion_matches_default,
            test_contact_torsion_gradient_matches_finite_difference,
            test_contact_torsion_requires_eager_steps,
            test_mixed_world_contacts_match_default,
            test_deterministic_rollouts_repeat,
            test_mixed_world_gradient_matches_finite_difference,
            test_free_body_restitution_matches_default,
            test_free_rigid_angular_friction_matches_default,
            test_free_rigid_angular_friction_gradient_matches_finite_difference,
            test_sleeping_option_keeps_islands_awake,
            test_friction_patches_match_default,
            test_friction_patches_gradient_matches_finite_difference,
            test_friction_patches_backward_ignores_later_steps,
            test_friction_patch_ellipsoid_matches_default,
            test_friction_patch_ellipsoid_gradient_matches_finite_difference,
            test_friction_patch_ellipsoid_twist_axis_gradient,
            test_friction_patch_ellipsoid_forward_residual,
            test_friction_patch_ellipsoid_skipped_sweep_reads_no_stale_output,
            test_friction_patch_island_refinement_matches_compact,
            test_production_profile_matches_default,
            test_production_profile_gradient_matches_finite_difference,
            test_rigid_velocity_limits_match_default,
            test_rigid_velocity_limits_gradient_matches_finite_difference,
            test_rigid_velocity_limit_rows_report_overflow,
            test_deterministic_gradients_repeat,
            test_drive_rows_match_default,
            test_drive_rows_gradient_matches_finite_difference,
            test_surface_velocity_matches_default,
        ):
            add_function_test(TestSteelDifferentiable, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
