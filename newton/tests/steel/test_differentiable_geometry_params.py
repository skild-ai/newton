# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Steel differentiable step: ``shape_scale`` and ``shape_transform`` gradients with contact geometry derivatives.

Each test compares the tape gradient of a short rollout with central differences of the same forward, which
collides again on the changed model. The scenes keep the contact set fixed and avoid redundant coplanar contacts,
where the implicit adjoint has a known bias of its own."""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel.differentiable import DifferentiableDiagnostics, DifferentiableOptions
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_CFG = {"mu": 0.5, "restitution": 0.0}


def _quat(axis, angle):
    return wp.quat_from_axis_angle(wp.vec3(*axis), angle)


def _sphere_plane(b):
    """Sliding sphere with a shape offset on a ground plane (round feature vs plane)."""
    s = b.add_body(xform=wp.transform((0.0, 0.0, 0.1185), _quat((1, 0, 0), 0.3)), mass=1.0)
    b.add_shape_sphere(
        s,
        xform=wp.transform((0.01, 0.0, -0.02), wp.quat_identity()),
        radius=0.1,
        cfg=newton.ModelBuilder.ShapeConfig(**_CFG),
    )
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [1.0, 0.3, 0.0, 0.0, 0.0, 0.0]


def _capsule_plane(b):
    """Tilted capsule resting on one end cap (capsule axis end vs plane)."""
    angle = 0.4
    z = 0.05 + 0.12 * np.sin(angle) - 0.0015
    s = b.add_body(xform=wp.transform((0.0, 0.0, z), _quat((0, 1, 0), 0.5 * np.pi - angle)), mass=1.0)
    b.add_shape_capsule(s, radius=0.05, half_height=0.12, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [0.8, 0.4, 0.0, 0.0, 0.0, 1.0]


def _box_plane(b):
    """Box rocking on one edge (box corners vs plane)."""
    angle = 0.3
    z = 0.15 * np.sin(angle) + 0.05 * np.cos(angle) - 0.0015
    s = b.add_body(xform=wp.transform((0.0, 0.0, z), _quat((0, 1, 0), angle)), mass=1.0)
    b.add_shape_box(s, hx=0.15, hy=0.1, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [0.6, 0.2, 0.0, 0.0, 0.0, 0.5]


def _box_stack(b):
    """Small box sliding on a larger box on the ground (box face vs box corners, box corners vs plane)."""
    s0 = b.add_body(xform=wp.transform((0.0, 0.0, 0.0985), wp.quat_identity()), mass=3.0)
    b.add_shape_box(s0, hx=0.3, hy=0.3, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    s1 = b.add_body(xform=wp.transform((0.02, 0.01, 0.2470), _quat((0, 0, 1), 0.2)), mass=1.0)
    b.add_shape_box(s1, hx=0.1, hy=0.08, hz=0.05, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [0.0] * 6 + [0.8, 0.3, 0.0, 0.0, 0.0, 0.5]


def _capsule_on_box(b):
    """Capsule lying on a box on the ground (capsule side on a box face)."""
    s0 = b.add_body(xform=wp.transform((0.0, 0.0, 0.0985), wp.quat_identity()), mass=3.0)
    b.add_shape_box(s0, hx=0.3, hy=0.3, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    s1 = b.add_body(xform=wp.transform((0.02, 0.01, 0.2470), _quat((0, 1, 0), 0.5 * np.pi)), mass=1.0)
    b.add_shape_capsule(s1, radius=0.05, half_height=0.12, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [0.0] * 6 + [0.8, 0.3, 0.0, 0.0, 0.0, 0.5]


def _sphere_on_capsule(b):
    """Sphere on the end cap of a static capsule (capsule vs sphere)."""
    b.add_shape_capsule(
        -1,
        xform=wp.transform((0.0, 0.0, 0.0), _quat((0, 1, 0), 0.5 * np.pi)),
        radius=0.08,
        half_height=0.2,
        cfg=newton.ModelBuilder.ShapeConfig(**_CFG),
    )
    d = 0.08 + 0.1 - 0.0015
    s = b.add_body(xform=wp.transform((0.2 + d * np.sin(0.5), 0.0, d * np.cos(0.5)), wp.quat_identity()), mass=1.0)
    b.add_shape_sphere(s, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [0.0, 0.5, 0.0, 0.0, 0.0, 0.0]


def _cylinder_plane(b):
    """A cylinder (no analytic geometry) and a sphere on a ground plane."""
    s = b.add_body(xform=wp.transform((0.0, 0.0, 0.0485), wp.quat_identity()), mass=1.0)
    b.add_shape_cylinder(s, radius=0.1, half_height=0.05, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    s = b.add_body(xform=wp.transform((0.5, 0.0, 0.0985), wp.quat_identity()), mass=1.0)
    b.add_shape_sphere(s, radius=0.1, cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    b.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(**_CFG))
    return [1.0, 0.3, 0.0, 0.0, 0.0, 0.5, 1.0, 0.3, 0.0, 0.0, 0.0, 0.0]


def _build(scene, device):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    qd = scene(builder)
    return builder.finalize(device=device, requires_grad=True), np.asarray(qd, np.float32)


def _solver(model, geometry=True, world_diagnostics=False):
    return SolverSteel(
        model,
        iterations=64,
        nesterov_momentum=False,
        contact_warmstart=False,
        friction_anchor_beta=0.0,
        enable_restitution=False,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
        differentiable=True,
        differentiable_options=DifferentiableOptions(
            pgs_adjoint="implicit",
            forward="production",
            implicit_regularization=0.0,
            contact_geometry_derivatives=geometry,
            world_diagnostics=world_diagnostics,
            parameter_check="off",
        ),
    )


def _rollout(scene, device, steps, edit=None, tape=None, geometry=True, world_diagnostics=False):
    model, qd = _build(scene, device)
    if edit is not None:
        edit(model)
    solver = _solver(model, geometry, world_diagnostics)
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    states = [model.state(requires_grad=tape is not None) for _ in range(steps + 1)]
    states[0].joint_qd.assign(qd)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        if tape is not None:
            with tape:
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        else:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    return model, solver, states


def _rotation_tangent(q, axis):
    """d q / d angle for q * exp(angle axis / 2), xyzw."""
    x1, y1, z1, w1 = q
    x2, y2, z2 = axis
    return 0.5 * np.array(
        [
            w1 * x2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2,
            -x1 * x2 - y1 * y2 - z1 * z2,
        ]
    )


def _direction(model, kind, shape, component):
    """(array name, direction over the array) for one scalar shape parameter."""
    if kind == "scale":
        d = np.zeros((model.shape_count, 3))
        d[shape, component] = 1.0
        return "shape_scale", d
    d = np.zeros((model.shape_count, 7))
    if kind == "pos":
        d[shape, component] = 1.0
    else:
        q = model.shape_transform.numpy()[shape, 3:].astype(np.float64)
        d[shape, 3:] = _rotation_tangent(q, np.eye(3)[component])
    return "shape_transform", d


def _check_fd(test, device, scene, params, steps=3, eps=3.0e-4, rtol=5.0e-3):
    """Assert the tape gradient matches central differences for each (kind, shape, component) in ``params``."""
    model0, _ = _build(scene, device)
    rng = np.random.default_rng(0)
    wq = rng.normal(size=model0.joint_coord_count)
    wqd = rng.normal(size=model0.joint_dof_count)

    def loss(states):
        return float(wq @ states[-1].joint_q.numpy() + wqd @ states[-1].joint_qd.numpy())

    tape = wp.Tape()
    model, _, states = _rollout(scene, device, steps, tape=tape)
    tape.backward(
        grads={
            states[-1].joint_q: wp.array(wq.astype(np.float32), dtype=float, device=device),
            states[-1].joint_qd: wp.array(wqd.astype(np.float32), dtype=float, device=device),
        }
    )
    grads = {"shape_scale": model.shape_scale.grad.numpy(), "shape_transform": model.shape_transform.grad.numpy()}
    for kind, shape, component in params:
        name, d = _direction(model0, kind, shape, component)
        ad = float(np.sum(grads[name] * d))

        def edit(m, sign, name=name, d=d):
            array = getattr(m, name)
            value = array.numpy().astype(np.float64) + sign * eps * d
            if name == "shape_transform":
                value[:, 3:] /= np.linalg.norm(value[:, 3:], axis=1, keepdims=True)
            array.assign(value.astype(np.float32))

        lp = loss(_rollout(scene, device, steps, edit=lambda m, e=edit: e(m, 1.0))[2])
        lm = loss(_rollout(scene, device, steps, edit=lambda m, e=edit: e(m, -1.0))[2])
        fd = (lp - lm) / (2.0 * eps)
        with test.subTest(kind=kind, shape=shape, component=component):
            test.assertGreater(abs(fd), 1.0e-2, f"{kind}[{shape}][{component}] has no sensitivity (fd {fd})")
            test.assertLess(abs(ad - fd), rtol * abs(fd), f"{kind}[{shape}][{component}]: AD {ad} vs FD {fd}")


def test_sphere_plane_geometry_fd(test, device):
    """Sphere radius, sphere offset and plane pose."""
    _check_fd(
        test,
        device,
        _sphere_plane,
        [("scale", 0, 0), ("pos", 0, 0), ("pos", 0, 1), ("pos", 0, 2), ("pos", 1, 2), ("rot", 1, 0), ("rot", 1, 1)],
    )


def test_capsule_plane_geometry_fd(test, device):
    """Capsule radius and half height (end cap on the plane), capsule offset and rotation."""
    _check_fd(
        test,
        device,
        _capsule_plane,
        [("scale", 0, 0), ("scale", 0, 1), ("pos", 0, 0), ("pos", 0, 2), ("rot", 0, 0), ("rot", 0, 1)],
    )


def test_box_plane_geometry_fd(test, device):
    """Box half extents, box offset and rotation, plane height and tilt for box corners on a plane."""
    _check_fd(
        test,
        device,
        _box_plane,
        [
            ("scale", 0, 0),
            ("scale", 0, 1),
            ("scale", 0, 2),
            ("pos", 0, 0),
            ("pos", 0, 2),
            ("rot", 0, 0),
            ("rot", 0, 1),
            ("pos", 1, 2),
            ("rot", 1, 0),
        ],
        rtol=2.0e-2,
    )


def test_box_stack_geometry_fd(test, device):
    """Box-box face contact and box-plane contact in one scene: heights, offsets and rotations.

    The two box faces are parallel, so they tie as reference face: the points follow the heights and offsets, and the
    normal is held. A rotation that tilts the lower face (its own, or the ground plane's) is not checked here.
    """
    _check_fd(
        test,
        device,
        _box_stack,
        [("scale", 0, 2), ("pos", 0, 2), ("scale", 1, 2), ("pos", 1, 2), ("rot", 1, 1)],
        rtol=1.0e-2,
    )


def test_capsule_on_box_geometry_fd(test, device):
    """A capsule side on a box face differentiates both shapes; before, it held its geometry constant."""
    _check_fd(
        test,
        device,
        _capsule_on_box,
        [("scale", 0, 2), ("pos", 0, 2), ("rot", 0, 0), ("scale", 1, 0), ("pos", 1, 0), ("pos", 1, 1), ("rot", 1, 1)],
    )


def test_sphere_capsule_geometry_fd(test, device):
    """Capsule half height and offset, and the sphere's radius and offset, for a sphere on a capsule end cap."""
    _check_fd(
        test,
        device,
        _sphere_on_capsule,
        [("scale", 0, 1), ("pos", 0, 1), ("rot", 0, 0), ("scale", 1, 0), ("pos", 1, 0), ("pos", 1, 1)],
    )


def test_geometry_held_flag_and_check(test, device):
    """A pair without analytic geometry sets CONTACT_GEOMETRY_HELD and is named by the parameter check."""
    flag = DifferentiableDiagnostics.CONTACT_GEOMETRY_HELD
    for scene, held in ((_cylinder_plane, True), (_sphere_plane, False), (_box_plane, False)):
        tape = wp.Tape()
        _, solver, states = _rollout(scene, device, 2, tape=tape, world_diagnostics=True)
        flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
        with test.subTest(scene=scene.__name__):
            test.assertEqual(bool(flags[0] & flag), held, flags)

    model, _ = _build(_cylinder_plane, device)
    options = DifferentiableOptions(contact_geometry_derivatives=True, checked_parameters=("shape_scale",))
    with test.assertRaisesRegex(
        ValueError, r"shape_scale \(contacts of cylinder shapes hold their geometry constant\)"
    ):
        SolverSteel(
            model,
            differentiable=True,
            differentiable_options=DifferentiableOptions(
                contact_geometry_derivatives=True, checked_parameters=("shape_scale",), parameter_check="raise"
            ),
        )
    model, _ = _build(_box_plane, device)
    solver = SolverSteel(model, differentiable=True, differentiable_options=options)
    test.assertIn("shape_scale", solver.differentiable_parameters())
    test.assertIn("shape_transform", solver.differentiable_parameters())
    test.assertEqual(solver._differentiable_step.unchecked_parameters, ())


def test_geometry_off_keeps_zero(test, device):
    """Without contact_geometry_derivatives the shape gradients stay zero (the option is opt-in)."""
    tape = wp.Tape()
    model, _, states = _rollout(_sphere_plane, device, 2, tape=tape, geometry=False)
    tape.backward(grads={states[-1].joint_qd: wp.ones(model.joint_dof_count, dtype=float, device=device)})
    test.assertEqual(float(np.abs(model.shape_scale.grad.numpy()).sum()), 0.0)
    test.assertEqual(float(np.abs(model.shape_transform.grad.numpy()).sum()), 0.0)


class TestSteelDifferentiableGeometryParams(unittest.TestCase):
    pass


devices = get_test_devices()
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        add_function_test(TestSteelDifferentiableGeometryParams, _name, _fn, devices=devices)

if __name__ == "__main__":
    unittest.main(verbosity=2)
