# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""The optional PyTorch bridge gives the Warp tape gradient of a window of Steel steps."""

import os
import subprocess
import sys
import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel.test_differentiable_backward import _OPTIONS
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 240.0
_STEPS = 6
_ITERATIONS = 128


def _build_worlds(device, requires_grad=True, worlds=3):
    """``worlds`` hinged box pairs resting on a shared ground plane with friction (in contact from the start)."""
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    robot = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    base = robot.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.098), wp.quat_identity()))
    robot.add_shape_box(base, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
    link = robot.add_link(xform=wp.transform(wp.vec3(0.4, 0.0, 0.098), wp.quat_identity()))
    robot.add_shape_box(link, hx=0.2, hy=0.1, hz=0.1, cfg=cfg)
    joints = [
        robot.add_joint_free(parent=-1, child=base),
        robot.add_joint_revolute(
            base,
            link,
            parent_xform=wp.transform(wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform(wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()),
            axis=(0.0, 1.0, 0.0),
            target_ke=40.0,
            target_kd=2.0,
            armature=0.01,
        ),
    ]
    robot.add_articulation(joints)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(robot, worlds, spacing=(2.0, 0.0, 0.0))
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _differentiable_solver(model, options=None):
    if options is None:
        options = steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="mirrored")
    return SolverSteel(
        model, differentiable=True, differentiable_options=options, **{**_OPTIONS, "iterations": _ITERATIONS}
    )


def _default_solver(model):
    return SolverSteel(model, **{**_OPTIONS, "iterations": _ITERATIONS})


def _pipeline(model):
    return newton.CollisionPipeline(model, rigid_contact_max=128, deterministic=wp.DeterministicMode.RUN_TO_RUN)


def _hinges(model):
    """Coordinate and DOF indices of the hinge joints."""
    hinge = np.flatnonzero(model.joint_type.numpy() == newton.JointType.REVOLUTE)
    return model.joint_q_start.numpy()[hinge], model.joint_qd_start.numpy()[hinge]


def _inputs(model, steps=_STEPS):
    """Start state and per-step hinge targets; the free joints keep their model targets."""
    rng = np.random.default_rng(0)
    q0 = model.joint_q.numpy().astype(np.float32)
    qd0 = (0.3 * rng.normal(size=model.joint_dof_count)).astype(np.float32)
    targets = np.tile(model.joint_target_q.numpy(), (steps, 1)).astype(np.float32)
    coords, _ = _hinges(model)
    targets[:, coords] = rng.uniform(0.1, 0.5, size=(steps, len(coords))).astype(np.float32)
    return q0, qd0, targets


def _weights(model, steps=_STEPS, seed=1):
    """Fixed loss weights on the joint_q, joint_qd and body position trajectories."""
    rng = np.random.default_rng(seed)
    return (
        rng.normal(size=(steps, model.joint_coord_count)).astype(np.float32),
        rng.normal(size=(steps, model.joint_dof_count)).astype(np.float32),
        rng.normal(size=(steps, model.body_count, 7)).astype(np.float32),
    )


def _raw_tape(model, q0, qd0, targets, weights):
    """The same window written directly against the Warp tape; returns outputs and input gradients."""
    solver = _differentiable_solver(model)
    pipeline = _pipeline(model)
    contacts = pipeline.contacts()
    steps = targets.shape[0]
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    controls = [model.control(requires_grad=True) for _ in range(steps)]
    states[0].joint_q.assign(q0)
    states[0].joint_qd.assign(qd0)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    for k, control in enumerate(controls):
        control.joint_target_q.assign(targets[k])
    tape = wp.Tape()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], controls[k], contacts, _DT)
    grads = {}
    for k in range(steps):
        grads[states[k + 1].joint_q] = wp.array(weights[0][k], dtype=float, device=model.device)
        grads[states[k + 1].joint_qd] = wp.array(weights[1][k], dtype=float, device=model.device)
        grads[states[k + 1].body_q] = wp.array(weights[2][k], dtype=wp.transform, device=model.device)
    tape.backward(grads=grads)
    outputs = [np.stack([getattr(s, name).numpy() for s in states[1:]]) for name in ("joint_q", "joint_qd", "body_q")]
    gradients = [
        states[0].joint_q.grad.numpy(),
        states[0].joint_qd.grad.numpy(),
        np.stack([c.joint_target_q.grad.numpy() for c in controls]),
    ]
    return outputs, gradients


def _bridge_loss(rollout, q0, qd0, targets, weights):
    q, qd, body_q = rollout(q0, qd0, targets)
    w_q, w_qd, w_body = weights
    return (q * w_q).sum() + (qd * w_qd).sum() + (body_q * w_body).sum()


def _tensors(device, *arrays, requires_grad=False):
    import torch

    torch_device = wp.device_to_torch(device)
    return [torch.tensor(a, device=torch_device, requires_grad=requires_grad) for a in arrays]


def test_bridge_matches_warp_tape(test, device):
    """Outputs and gradients through the bridge equal the hand-written Warp tape bit for bit."""
    model = _build_worlds(device)
    q0, qd0, targets = _inputs(model)
    weights = _weights(model)
    expected_outputs, expected_gradients = _raw_tape(model, q0, qd0, targets, weights)

    model = _build_worlds(device)
    pipeline = _pipeline(model)
    rollout = steel.TorchRollout(model, _differentiable_solver(model), _STEPS, _DT, pipeline=pipeline)
    tq0, tqd0, ttargets = _tensors(device, q0, qd0, targets, requires_grad=True)
    tweights = _tensors(device, *weights)
    q, qd, body_q = rollout(tq0, tqd0, ttargets)
    for name, actual, expected in zip(
        ("joint_q", "joint_qd", "body_q"), (q, qd, body_q), expected_outputs, strict=True
    ):
        with test.subTest(output=name):
            np.testing.assert_array_equal(actual.detach().cpu().numpy(), expected)
    loss = (q * tweights[0]).sum() + (qd * tweights[1]).sum() + (body_q * tweights[2]).sum()
    loss.backward()
    for name, actual, expected in zip(
        ("joint_q", "joint_qd", "controls"), (tq0.grad, tqd0.grad, ttargets.grad), expected_gradients, strict=True
    ):
        with test.subTest(gradient=name):
            test.assertGreater(float(np.abs(expected).max()), 0.0)
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)
    # A second forward and backward through the same window gives the same gradients: no stale adjoints.
    tq0b, tqd0b, ttargetsb = _tensors(device, q0, qd0, targets, requires_grad=True)
    _bridge_loss(rollout, tq0b, tqd0b, ttargetsb, tweights).backward()
    for name, actual, expected in zip(
        ("joint_q", "joint_qd", "controls"), (tq0b.grad, tqd0b.grad, ttargetsb.grad), expected_gradients, strict=True
    ):
        with test.subTest(repeated_gradient=name):
            np.testing.assert_array_equal(actual.cpu().numpy(), expected)


def test_forward_matches_default_solver(test, device):
    """Without gradients the bridge runs the default solver; its trajectory equals the taped trajectory."""
    model = _build_worlds(device)
    q0, qd0, targets = _inputs(model)
    options = steel.DifferentiableOptions()
    taped = steel.TorchRollout(model, _differentiable_solver(model, options), _STEPS, _DT, pipeline=_pipeline(model))
    plain_model = _build_worlds(device, requires_grad=False)
    plain = steel.TorchRollout(plain_model, _default_solver(plain_model), _STEPS, _DT, pipeline=_pipeline(plain_model))
    taped_out = taped(*_tensors(device, q0, qd0, targets, requires_grad=True))
    plain_out = plain(*_tensors(device, q0, qd0, targets))
    for name, actual, expected in zip(("joint_q", "joint_qd", "body_q"), plain_out, taped_out, strict=True):
        with test.subTest(output=name):
            test.assertTrue(expected.requires_grad)
            test.assertFalse(actual.requires_grad)
            np.testing.assert_array_equal(actual.cpu().numpy(), expected.detach().cpu().numpy())


def _fd_directions(model, rng, count):
    """Random unit directions over the start joint speeds, the hinge start angles and the hinge targets."""
    coords, _ = _hinges(model)
    directions = []
    for _ in range(count):
        d_q = np.zeros(model.joint_coord_count)
        d_q[coords] = rng.normal(size=len(coords))
        d_qd = rng.normal(size=model.joint_dof_count)
        d_targets = np.zeros((_STEPS, model.joint_coord_count))
        d_targets[:, coords] = rng.normal(size=(_STEPS, len(coords)))
        norm = np.sqrt((d_q**2).sum() + (d_qd**2).sum() + (d_targets**2).sum())
        directions.append((d_q / norm, d_qd / norm, d_targets / norm))
    return directions


def test_gradient_matches_finite_differences(test, device):
    """With two implicit refinements, the bridge gradient agrees with differences of the default step.

    The boxes rest on the ground with friction; with the default ``implicit_refinement=0`` the backward damping
    biases this gradient by 9 % to 15 %.
    """
    import torch

    model = _build_worlds(device)
    q0, qd0, targets = _inputs(model)
    weights = _weights(model)
    options = steel.DifferentiableOptions(implicit_refinement=2)
    rollout = steel.TorchRollout(model, _differentiable_solver(model, options), _STEPS, _DT, pipeline=_pipeline(model))
    tq0, tqd0, ttargets = _tensors(device, q0, qd0, targets, requires_grad=True)
    _bridge_loss(rollout, tq0, tqd0, ttargets, _tensors(device, *weights)).backward()
    g_q, g_qd, g_targets = (t.grad.cpu().numpy().astype(np.float64) for t in (tq0, tqd0, ttargets))

    def loss(dq, dqd, dtargets):
        plain_model = _build_worlds(device, requires_grad=False)
        plain = steel.TorchRollout(
            plain_model, _default_solver(plain_model), _STEPS, _DT, pipeline=_pipeline(plain_model)
        )
        with torch.no_grad():
            outputs = plain(
                *_tensors(
                    device,
                    (q0 + dq).astype(np.float32),
                    (qd0 + dqd).astype(np.float32),
                    (targets + dtargets).astype(np.float32),
                )
            )
        return sum(float((o.cpu().numpy().astype(np.float64) * w).sum()) for o, w in zip(outputs, weights, strict=True))

    # The forward is not smooth at the scale of a 1e-3 step along every direction: small contact switches put
    # jumps of about 1e-4 in the loss (residual of a line fit over |t| <= 4e-3), so one central difference at 1e-3
    # was 0.5 % (CPU) and 1.2 % (CUDA) off on direction 1, and 3 % off at 3e-3. A least-squares slope through 16
    # symmetric points with |t| <= 2e-3 (line-fit residual about 1e-5, the float32 level) agreed with every adjoint
    # to 0.15 % on both devices.
    steps = 2.5e-4 * np.concatenate((np.arange(1, 9), -np.arange(1, 9)))
    for index, (d_q, d_qd, d_targets) in enumerate(_fd_directions(model, np.random.default_rng(2), 3)):
        losses = np.array([loss(t * d_q, t * d_qd, t * d_targets) for t in steps])
        fd = float(np.polyfit(steps, losses, 1)[0])
        ad = float((g_q * d_q).sum() + (g_qd * d_qd).sum() + (g_targets * d_targets).sum())
        with test.subTest(direction=index, ad=ad, fd=fd):
            test.assertLess(abs(ad - fd), 1.0e-2 * max(abs(fd), 1.0))


def _policy_rows(model, base_row, theta, q, qd):
    """Hinge target = 0.3 + theta[0] q_hinge + theta[1] qd_hinge for every world; other coordinates from ``base_row``."""
    import torch

    coords, dofs = _hinges(model)
    coords = torch.as_tensor(coords, device=q.device)
    dofs = torch.as_tensor(dofs, device=q.device)
    hinge = 0.3 + theta[0] * q[coords] + theta[1] * qd[dofs]
    return base_row.index_put((coords,), hinge).unsqueeze(0)


def _closed_loop(model, solver, theta, q0, qd0, base_row, weights):
    """A PyTorch policy between one-step windows that share one solver and one collision pipeline."""
    pipeline = _pipeline(model)
    contacts = pipeline.contacts()
    windows = [steel.TorchRollout(model, solver, 1, _DT, pipeline=pipeline, contacts=contacts) for _ in range(_STEPS)]
    q, qd = q0, qd0
    loss = 0.0
    for k, window in enumerate(windows):
        q_traj, qd_traj, body_q = window(q, qd, _policy_rows(model, base_row, theta, q, qd))
        q, qd = q_traj[0], qd_traj[0]
        loss = loss + (q * weights[0][k]).sum() + (qd * weights[1][k]).sum() + (body_q[0] * weights[2][k]).sum()
    return loss


def test_closed_loop_policy_matches_finite_differences(test, device):
    """A PyTorch policy in the loop gets the gradient of central differences through a chain of one-step windows."""
    import torch

    model = _build_worlds(device)
    q0, qd0, targets = _inputs(model)
    weights = _tensors(device, *_weights(model))
    base_row = _tensors(device, targets[0])[0]
    theta0 = np.array([0.4, -0.05], dtype=np.float64)
    theta = torch.tensor(theta0, dtype=torch.float32, device=base_row.device, requires_grad=True)
    tq0, tqd0 = _tensors(device, q0, qd0)
    solver = _differentiable_solver(model, steel.DifferentiableOptions())
    _closed_loop(model, solver, theta, tq0, tqd0, base_row, weights).backward()
    gradient = theta.grad.cpu().numpy().astype(np.float64)

    def loss(value):
        plain_model = _build_worlds(device, requires_grad=False)
        with torch.no_grad():
            t = torch.tensor(value, dtype=torch.float32, device=base_row.device)
            return float(_closed_loop(plain_model, _default_solver(plain_model), t, tq0, tqd0, base_row, weights))

    eps = 1.0e-3
    fd = np.zeros(2)
    for index in range(2):
        e = np.zeros(2)
        e[index] = eps
        fd[index] = (loss(theta0 + e) - loss(theta0 - e)) / (2 * eps)
    test.assertGreater(float(np.linalg.norm(fd)), 0.1)
    test.assertLess(float(np.linalg.norm(gradient - fd)), 1.0e-2 * float(np.linalg.norm(fd)), (gradient, fd))


def test_stale_backward_and_bad_inputs_raise(test, device):
    """A backward after a later forward of the same window, a second backward and invalid inputs raise."""
    import torch

    model = _build_worlds(device)
    q0, qd0, targets = _inputs(model)
    rollout = steel.TorchRollout(model, _differentiable_solver(model), _STEPS, _DT, pipeline=_pipeline(model))
    first = rollout(*_tensors(device, q0, qd0, targets, requires_grad=True))
    second = rollout(*_tensors(device, q0, qd0, targets, requires_grad=True))
    with test.assertRaisesRegex(RuntimeError, "latest forward"):
        first[0].sum().backward()
    second[0].sum().backward(retain_graph=True)
    with test.assertRaisesRegex(RuntimeError, "latest forward"):
        second[0].sum().backward()
    tq0, tqd0, ttargets = _tensors(device, q0, qd0, targets)
    with test.assertRaisesRegex(TypeError, "float32"):
        rollout(tq0.double(), tqd0, ttargets)
    with test.assertRaisesRegex(ValueError, "shape"):
        rollout(tq0, tqd0, ttargets[:-1])
    with test.assertRaisesRegex(ValueError, "no array named"):
        steel.TorchRollout(model, rollout.solver, 1, _DT, control_field="not_a_field")
    if wp.get_device(device).is_cuda:
        with test.assertRaisesRegex(ValueError, "model is on"):
            rollout(tq0.cpu(), tqd0, ttargets)
    del torch


def test_import_without_torch(test, device):
    """The steel namespace imports without PyTorch; only constructing the bridge needs it."""
    del device
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    script = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "from newton.solvers import steel\n"
        "assert 'TorchRollout' in steel.__all__\n"
        "try:\n"
        "    steel.TorchRollout(None, None, 1, 0.01)\n"
        "except ImportError as error:\n"
        "    assert 'requires PyTorch' in str(error), error\n"
        "else:\n"
        "    raise AssertionError('TorchRollout constructed without torch')\n"
        "print('ok')\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH"))))}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    test.assertEqual(result.returncode, 0, result.stderr[-2000:])
    test.assertIn("ok", result.stdout)


class TestSteelDifferentiableTorch(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_bridge_matches_warp_tape,
        test_forward_matches_default_solver,
        test_gradient_matches_finite_differences,
        test_closed_loop_policy_matches_finite_differences,
        test_stale_backward_and_bad_inputs_raise,
    ):
        add_function_test(TestSteelDifferentiableTorch, _test.__name__, _test, devices=[_device], requires=("torch",))

add_function_test(TestSteelDifferentiableTorch, "test_import_without_torch", test_import_without_torch, devices=None)


if __name__ == "__main__":
    unittest.main()
