# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Loop-closing joints in the differentiable Steel step.

The closure rows are built on the tape. The tests compare them and the mirrored forward with the default step, and
the unrolled and implicit gradients with central differences of the forward.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel._testing import kernel_overrides
from newton.solvers import SolverSteel, steel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 240.0
_ADJOINTS = ("unrolled", "implicit")
# Largest relative error against central differences of the forward, per adjoint.
_TOLERANCE = {"unrolled": 1.0e-2, "implicit": 3.0e-2}
_HINGE = (0.0, 1.0, 0.0)


def _options(adjoint):
    return steel.DifferentiableOptions(forward="mirrored", pgs_adjoint=adjoint, implicit_regularization=1.0e-6)


def _relative_error(gradient, fd):
    return abs(gradient - fd) / max(abs(fd), 1.0e-3)


def _four_bar_builder(closure="ball", drive=True):
    """A planar four-bar: crank and rocker hang from the world, the coupler joins their tips by a loop joint.

    The geometry is that of the shared four-bar fixture. ``closure`` selects a BALL, REVOLUTE (hinge +y) or FIXED
    loop joint, or a ROD loop joint (``"rod"``), which the differentiable step refuses; ``drive`` gives the crank a
    position drive, else the crank takes a torque.
    """
    b = newton.ModelBuilder(up_axis=newton.Axis.Z)
    z0 = 0.6
    crank = b.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(crank, hx=0.02, hy=0.02, hz=0.1)
    joints = [
        b.add_joint_revolute(
            -1,
            crank,
            axis=_HINGE,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, z0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
        )
    ]
    coupler = b.add_link(xform=wp.transform(wp.vec3(0.2, 0.0, z0 - 0.2), wp.quat_identity()))
    b.add_shape_box(coupler, hx=0.2, hy=0.02, hz=0.02)
    joints.append(
        b.add_joint_revolute(
            crank,
            coupler,
            axis=_HINGE,
            parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
        )
    )
    rocker = b.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, z0 - 0.1), wp.quat_identity()))
    b.add_shape_box(rocker, hx=0.02, hy=0.02, hz=0.1)
    joints.append(
        b.add_joint_revolute(
            -1,
            rocker,
            axis=_HINGE,
            parent_xform=wp.transform(wp.vec3(0.4, 0.0, z0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()),
        )
    )
    b.add_articulation(joints)
    frames = {
        "parent_xform": wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
        "child_xform": wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
    }
    if closure == "ball":
        b.add_joint_ball(coupler, rocker, **frames)
    elif closure == "revolute":
        b.add_joint_revolute(coupler, rocker, axis=_HINGE, **frames)
    elif closure == "rod":
        b.add_joint_rod(coupler, rocker, bend_stiffness=2.0, twist_stiffness=1.0, **frames)
    else:
        b.add_joint_fixed(coupler, rocker, **frames)
    if drive:
        b.joint_target_ke[0] = 50.0
        b.joint_target_kd[0] = 5.0
        b.joint_target_mode[0] = int(newton.JointTargetMode.POSITION)
    return b


_LOOP_JOINT = 3
_COUPLER = 1


def _four_bar(device, *, requires_grad=True, closure="ball", drive=True, worlds=1):
    four_bar = _four_bar_builder(closure, drive)
    if worlds == 1:
        return four_bar.finalize(device=device, requires_grad=requires_grad)
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(four_bar, worlds)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _rollout(model, solver, controls, tape=None, pipeline=None):
    """Step once per control from the model's initial state; collide before each step when ``pipeline`` is given."""
    states = [model.state(requires_grad=model.requires_grad) for _ in range(len(controls) + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    contacts = pipeline.contacts() if pipeline is not None else None
    for k, control in enumerate(controls):
        if pipeline is not None:
            pipeline.collide(states[k], contacts)
        if tape is not None:
            tape.__enter__()
        try:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
        finally:
            if tape is not None:
                tape.__exit__(None, None, None)
    return states


@wp.kernel
def _point_loss(body_q: wp.array[wp.transform], body: int, point: wp.vec3, weights: wp.vec3, loss: wp.array[float]):
    loss[0] = wp.dot(weights, wp.transform_point(body_q[body], point))


def _taped_loss(states, body, point, weights, tape, device):
    """``weights . (body_q[body] point)`` of the last state, recorded on ``tape`` when given."""
    out = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    if tape is not None:
        tape.__enter__()
    try:
        wp.launch(_point_loss, dim=1, inputs=[states[-1].body_q, body, point, weights], outputs=[out], device=device)
    finally:
        if tape is not None:
            tape.__exit__(None, None, None)
    return out


def _check_gradients(test, adjoint, gradients, shifted):
    """Each named gradient against central differences ``(shifted(name, eps) - shifted(name, -eps)) / (2 eps)``."""
    for name, (gradient, eps) in gradients.items():
        fd = (shifted(name, eps) - shifted(name, -eps)) / (2.0 * eps)
        with test.subTest(adjoint=adjoint, input=name):
            test.assertTrue(np.isfinite(gradient))
            test.assertGreater(abs(fd), 1.0e-4, "the loss does not depend on this input")
            test.assertLess(_relative_error(gradient, fd), _TOLERANCE[adjoint], f"adjoint {gradient:.6e} fd {fd:.6e}")


def test_closure_rows_match_the_default(test, device):
    """The taped rows, errors and targets equal the default step's at an open pose, per joint type and row basis."""
    for closure in ("ball", "revolute", "fixed"):
        for basis in ("eig", "world"):
            rows = []
            for differentiable in (True, False):
                model = _four_bar(device, requires_grad=differentiable, closure=closure)
                kwargs = (
                    {"differentiable": True, "differentiable_options": _options("unrolled")} if differentiable else {}
                )
                solver = SolverSteel(model, iterations=16, closure_row_basis=basis, **kwargs)
                state_0, state_1 = model.state(), model.state()
                # Open the loop, so every row carries an error.
                q = state_0.joint_q.numpy()
                q[:3] = [0.3, -0.7, 0.2]
                state_0.joint_q.assign(q)
                newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
                solver.step(state_0, state_1, model.control(), None, _DT)
                slot = int(solver._connect_slot.numpy()[0])
                count = int(solver._connect_rows_np[0])
                size = int(solver._model_plan.response_dof_count[0])
                if differentiable:
                    c = state_1._steel_differentiable_buffers.contacts
                    arrays = (c.J[size], c.phi, c.target_velocity, c.row_type)
                else:
                    arrays = (solver._J_by_size[size], solver._phi, solver._target_velocity, solver._row_type)
                rows.append([array.numpy()[0, slot : slot + count] for array in arrays])
            taped, default = rows
            with test.subTest(closure=closure, basis=basis):
                test.assertGreater(float(np.abs(default[1]).max()), 1.0e-2, "the loop is not open")
                np.testing.assert_array_equal(taped[3], default[3])
                for name, a, b in zip(("J", "phi", "target"), taped[:3], default[:3], strict=True):
                    np.testing.assert_allclose(a, b, rtol=0.0, atol=1.0e-6, err_msg=name)


def test_four_bar_forward_matches_the_default(test, device):
    """The mirrored forward follows the default step through a driven four-bar, also with two replicated worlds."""
    for worlds in (1, 2):
        for basis in ("eig", "world"):
            finals = []
            for differentiable in (True, False):
                model = _four_bar(device, requires_grad=differentiable, worlds=worlds)
                kwargs = (
                    {"differentiable": True, "differentiable_options": _options("unrolled")} if differentiable else {}
                )
                solver = SolverSteel(model, iterations=16, baumgarte=0.1, closure_row_basis=basis, **kwargs)
                control = model.control()
                targets = control.joint_target_q.numpy().reshape(worlds, -1)
                targets[:, 0] = 0.6
                control.joint_target_q.assign(targets.reshape(-1))
                finals.append(_rollout(model, solver, [control] * 30)[-1].joint_q.numpy())
            with test.subTest(worlds=worlds, basis=basis):
                q = finals[0].reshape(worlds, -1)
                # The rocker follows the driven crank only through the closure.
                test.assertGreater(float(np.abs(q[:, 2]).min()), 0.1)
                np.testing.assert_allclose(finals[0], finals[1], rtol=0.0, atol=1.0e-5)


def test_four_bar_gradients(test, device):
    """Coupler point after 30 steps: gradients wrt the crank torque sequence, the link masses and both closure anchors."""
    steps = 30
    rng = np.random.default_rng(3)
    torques = (0.8 + 0.3 * rng.normal(size=steps)).astype(np.float32)
    point, weights = wp.vec3(0.1, 0.0, 0.0), wp.vec3(0.7, -0.4, 1.1)
    for adjoint in _ADJOINTS:
        model = _four_bar(device, drive=False)
        solver = SolverSteel(
            model, differentiable=True, differentiable_options=_options(adjoint), iterations=48, baumgarte=0.1
        )

        def controls_for(values, model=model):
            controls = []
            for tau in values:
                control = model.control()
                joint_f = np.zeros(model.joint_dof_count, np.float32)
                joint_f[0] = tau
                control.joint_f = wp.array(joint_f, dtype=float, device=device, requires_grad=True)
                controls.append(control)
            return controls

        def loss(values=torques, tape=None, model=model, solver=solver, controls_for=controls_for):
            controls = controls_for(values)
            states = _rollout(model, solver, controls, tape)
            return _taped_loss(states, _COUPLER, point, weights, tape, device), controls

        tape = wp.Tape()
        out, controls = loss(tape=tape)
        tape.backward(loss=out)
        torque_gradient = np.array([control.joint_f.grad.numpy()[0] for control in controls])
        # Central differences along the gradient check its norm, the largest directional derivative.
        direction = torque_gradient / np.linalg.norm(torque_gradient)
        gradients = {"torques": (float(torque_gradient @ direction), 1.0e-2)}
        mass0 = model.body_mass.numpy().copy()
        frames = {"parent": model.joint_X_p, "child": model.joint_X_c}
        original = {name: frame.numpy().copy() for name, frame in frames.items()}
        for body in range(3):
            gradients[f"mass{body}"] = (float(model.body_mass.grad.numpy()[body]), 1.0e-2 * float(mass0[body]))
        for side, frame in frames.items():
            gradient = frame.grad.numpy()[_LOOP_JOINT]
            for axis in (0, 2):
                gradients[f"{side}_{axis}"] = (float(gradient[axis]), 1.0e-3)

        def shifted(
            name, eps, mass0=mass0, frames=frames, original=original, model=model, loss=loss, direction=direction
        ):
            if name == "torques":
                return float(loss((torques + eps * direction).astype(np.float32))[0].numpy()[0])
            if name.startswith("mass"):
                masses = mass0.copy()
                masses[int(name[4:])] += eps
                model.body_mass.assign(masses)
            else:
                side, axis = name.split("_")
                anchors = original[side].copy()
                anchors[_LOOP_JOINT, int(axis)] += eps
                frames[side].assign(anchors)
            try:
                return float(loss()[0].numpy()[0])
            finally:
                model.body_mass.assign(mass0)
                for side, frame in frames.items():
                    frame.assign(original[side])

        _check_gradients(test, adjoint, gradients, shifted)


_GRIPPER_LINK = 0.15


def _parallel_gripper(device, requires_grad=True):
    """Two parallel-linkage fingers squeezing a box that slides down between their pads.

    Each finger is a parallelogram in the x-z plane: a driven crank and a passive follower hang from the world, and
    the pad hangs from the crank's tip. A REVOLUTE loop joint closes the follower's tip onto the pad, so the pad
    moves without turning. The pads' friction is too weak to hold the box, so its height after the rollout depends
    on how hard the fingers squeeze, set by the cranks' position targets.
    """
    b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.1, restitution=0.0)
    inertia = wp.mat33(np.eye(3) * 1.0e-4)
    length = _GRIPPER_LINK
    cranks = []
    for side in (1.0, -1.0):
        x0, x1 = side * 0.10, side * 0.16
        hang = wp.vec3(0.0, 0.0, -0.5 * length)
        crank = b.add_link(mass=0.05, inertia=inertia, com=hang)
        follower = b.add_link(mass=0.05, inertia=inertia, com=hang)
        pad = b.add_link(mass=0.1, inertia=inertia)
        b.add_shape_box(
            pad,
            xform=wp.transform(wp.vec3(side * (0.035 - 0.10), 0.0, -0.05), wp.quat_identity()),
            hx=0.005,
            hy=0.03,
            hz=0.10,
            cfg=cfg,
        )
        pivot = wp.transform(wp.vec3(x0, 0.0, 0.5), wp.quat_identity())
        j_crank = b.add_joint_revolute(-1, crank, axis=_HINGE, parent_xform=pivot, target_ke=20.0, target_kd=0.5)
        tip = wp.transform(wp.vec3(0.0, 0.0, -length), wp.quat_identity())
        j_pad = b.add_joint_revolute(crank, pad, axis=_HINGE, parent_xform=tip)
        j_follower = b.add_joint_revolute(
            -1, follower, axis=_HINGE, parent_xform=wp.transform(wp.vec3(x1, 0.0, 0.5), wp.quat_identity())
        )
        for joint in (j_crank, j_pad, j_follower):
            b.joint_armature[joint] = 1.0e-3
        b.add_articulation([j_crank, j_pad, j_follower])
        b.add_joint_revolute(
            pad,
            follower,
            axis=_HINGE,
            parent_xform=wp.transform(wp.vec3(x1 - x0, 0.0, 0.0), wp.quat_identity()),
            child_xform=tip,
        )
        cranks.append(j_crank)
    box = b.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.30), wp.quat_identity()))
    b.add_shape_box(box, hx=0.03, hy=0.03, hz=0.03, cfg=newton.ModelBuilder.ShapeConfig(mu=0.1, density=2000.0))
    model = b.finalize(device=device, requires_grad=requires_grad)
    return model, box, [int(model.joint_qd_start.numpy()[j]) for j in cranks]


def test_parallel_gripper_gradients(test, device):
    """Height of a box sliding between two parallel-linkage fingers: gradient wrt the fingers' drive targets."""
    steps = 30
    targets = np.array([0.06, -0.06])
    for adjoint in _ADJOINTS:
        model, box, crank_dofs = _parallel_gripper(device)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=_options(adjoint),
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            friction_anchor_beta=0.0,
            contact_friction_gap_max=None,
            enable_restitution=False,
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)

        def loss(
            values=targets, tape=None, model=model, solver=solver, pipeline=pipeline, crank_dofs=crank_dofs, box=box
        ):
            control = model.control()
            target_q = control.joint_target_q.numpy()
            target_q[crank_dofs] = values
            control.joint_target_q.assign(target_q)
            states = _rollout(model, solver, [control] * steps, tape, pipeline)
            out = _taped_loss(states, box, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), tape, device)
            return out, control

        tape = wp.Tape()
        out, control = loss(tape=tape)
        tape.backward(loss=out)
        drop = 0.30 - float(out.numpy()[0])
        with test.subTest(adjoint=adjoint, check="sliding"):
            # The box slides, slower than in free fall (0.077 m).
            test.assertGreater(drop, 0.01)
            test.assertLess(drop, 0.07)
        gradient = control.joint_target_q.grad.numpy()[crank_dofs]
        gradients = {f"target{i}": (float(gradient[i]), 1.0e-2) for i in range(2)}

        def shifted(name, eps, loss=loss):
            values = targets.copy()
            values[int(name[6:])] += eps
            return float(loss(values)[0].numpy()[0])

        _check_gradients(test, adjoint, gradients, shifted)


_BENT_CHAIN = ((0.0, 0.0, 0.3), (0.2, 0.0, -0.4), (0.0, 0.3, 0.5), (-0.3, 0.0, 0.2))


def _quat_from_rotation_vector(rotation):
    rotation = np.asarray(rotation, dtype=np.float64)
    angle = float(np.linalg.norm(rotation))
    if angle < 1.0e-12:
        return [0.0, 0.0, 0.0, 1.0]
    axis = rotation / angle
    return [*(np.sin(0.5 * angle) * axis).tolist(), float(np.cos(0.5 * angle))]


def _welded_chain(device, requires_grad=True):
    """Four links on BALL joints from the world, the last link's tip welded to the world by a FIXED loop joint.

    The chain starts bent, so the weld (a closure with a prescribed, world parent) holds a pose away from a
    singular one, and six of the chain's twelve DOFs stay free.
    """

    def chain(weld):
        b = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
        inertia = wp.mat33(np.diag([2.0e-3, 2.0e-3, 1.0e-3]))
        parent, joints = -1, []
        for i in range(4):
            link = b.add_link(mass=0.3 + 0.1 * i, inertia=inertia, com=wp.vec3(0.1, 0.0, 0.0))
            offset = wp.vec3(0.2, 0.0, 0.0) if parent >= 0 else wp.vec3(0.0, 0.0, 1.0)
            joints.append(b.add_joint_ball(parent, link, parent_xform=wp.transform(offset, wp.quat_identity())))
            b.joint_armature[3 * i : 3 * i + 3] = [1.0e-3] * 3
            parent = link
        b.add_articulation(joints)
        for j, rotation in enumerate(_BENT_CHAIN):
            b.joint_q[4 * j : 4 * j + 4] = _quat_from_rotation_vector(rotation)
        if weld is not None:
            tip = wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity())
            b.add_joint_fixed(-1, parent, parent_xform=weld, child_xform=tip)
        return b, parent

    builder, last = chain(None)
    model = builder.finalize(device=device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pose = state.body_q.numpy()[last]
    X = wp.transform(wp.vec3(*pose[:3]), wp.quat(*pose[3:]))
    weld = wp.transform(wp.transform_point(X, wp.vec3(0.2, 0.0, 0.0)), wp.quat(*pose[3:]))
    return chain(weld)[0].finalize(device=device, requires_grad=requires_grad)


def test_welded_chain_gradients(test, device):
    """A FIXED closure to the world: forward as the default step, gradients wrt joint forces and the weld anchor."""
    steps = 20
    rng = np.random.default_rng(2)
    joint_f = (0.5 * rng.normal(size=12)).astype(np.float32)
    weights = rng.normal(size=16)
    options = {"iterations": 64}
    reference_model = _welded_chain(device, requires_grad=False)
    reference_control = reference_model.control()
    reference_control.joint_f.assign(joint_f)
    reference = _rollout(reference_model, SolverSteel(reference_model, **options), [reference_control] * steps)
    weld = 4
    for adjoint in _ADJOINTS:
        model = _welded_chain(device)
        solver = SolverSteel(model, differentiable=True, differentiable_options=_options(adjoint), **options)

        def loss(values=joint_f, tape=None, model=model, solver=solver):
            control = model.control()
            control.joint_f.assign(values)
            states = _rollout(model, solver, [control] * steps, tape)
            return float(weights @ states[-1].joint_q.numpy()), states, control

        tape = wp.Tape()
        _, states, control = loss(tape=tape)
        tape.backward(grads={states[-1].joint_q: wp.array(weights.astype(np.float32), dtype=float, device=device)})
        with test.subTest(adjoint=adjoint, check="forward"):
            np.testing.assert_allclose(states[-1].joint_q.numpy(), reference[-1].joint_q.numpy(), rtol=0.0, atol=2.0e-5)
        force_gradient = control.joint_f.grad.numpy()
        direction = force_gradient / np.linalg.norm(force_gradient)
        gradients = {"joint_f": (float(force_gradient @ direction), 1.0e-2)}
        anchor0 = model.joint_X_p.numpy().copy()
        for axis in range(3):
            gradients[f"anchor{axis}"] = (float(model.joint_X_p.grad.numpy()[weld][axis]), 1.0e-3)

        def shifted(name, eps, anchor0=anchor0, model=model, loss=loss, direction=direction):
            if name == "joint_f":
                return loss((joint_f + eps * direction).astype(np.float32))[0]
            anchors = anchor0.copy()
            anchors[weld, int(name[6:])] += eps
            model.joint_X_p.assign(anchors)
            try:
                return loss()[0]
            finally:
                model.joint_X_p.assign(anchor0)

        _check_gradients(test, adjoint, gradients, shifted)


def test_refused_closure_configurations(test, device):
    """Closure configurations the taped rows do not reproduce raise a clear ValueError."""
    model = _four_bar(device)
    cases = (
        (
            {"closure_direct_factor": "sparse"},
            {},
            _options("unrolled"),
            "closure_direct_factor=None with loop-closing joints",
        ),
        (
            {},
            {"articulated_contact_response": "propagation"},
            steel.DifferentiableOptions(forward="production", pgs_adjoint="implicit"),
            'articulated_contact_response="immediate" with loop-closing joints',
        ),
        ({}, {"enable_bilateral_preelimination": True}, _options("unrolled"), "enable_bilateral_preelimination=False"),
    )
    for overrides, kwargs, options, message in cases:
        if overrides and not wp.get_device(device).is_cuda:
            # The sparse direct factor itself needs a CUDA device.
            continue
        with test.subTest(message=message), kernel_overrides(overrides), test.assertRaisesRegex(ValueError, message):
            SolverSteel(model, differentiable=True, differentiable_options=options, **kwargs)
    solver = SolverSteel(model, differentiable=True, differentiable_options=_options("unrolled"))
    observables = solver.observables((newton.solvers.SolverBase.ObservableKind.BODY_PARENT_F,))
    with test.assertRaisesRegex(ValueError, "BODY_PARENT_F only without loop-closing joints"):
        solver.step(model.state(), model.state(), model.control(), None, _DT, observables=observables)
    # A local D6 joint is solved locally and owns no closure rows.
    with test.assertRaisesRegex(ValueError, "BALL, REVOLUTE or FIXED closure rows"):
        SolverSteel(
            _four_bar(device, closure="revolute"),
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(forward="production", pgs_adjoint="implicit"),
            articulated_contact_response="propagation",
            local_d6="ordered",
        )
    # A loop-closing ROD joint is part of the immediate response's mass matrix; rod joints are refused first.
    with test.assertRaisesRegex(ValueError, "no rod joints"):
        SolverSteel(_four_bar(device, closure="rod"), differentiable=True, differentiable_options=_options("unrolled"))


class TestSteelDifferentiableClosures(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_closure_rows_match_the_default,
        test_four_bar_forward_matches_the_default,
        test_four_bar_gradients,
        test_parallel_gripper_gradients,
        test_welded_chain_gradients,
        test_refused_closure_configurations,
    ):
        add_function_test(TestSteelDifferentiableClosures, _test.__name__, _test, devices=[_device])


if __name__ == "__main__":
    unittest.main()
