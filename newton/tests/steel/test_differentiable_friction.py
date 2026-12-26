# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Friction-coefficient gradients of the differentiable Steel step (``DifferentiableOptions.friction_gradients``)."""

import contextlib
import unittest
import warnings

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel, steel
from newton.tests.steel._fixtures import set_torsion_radius
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0


def _build_slider(device, requires_grad=True):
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


def _build_boxes(device, worlds, requires_grad=True):
    """One free box per world on a shared plane: four corner contacts, one patch region."""
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0)
    box = world.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()))
    world.add_shape_box(box, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world, worlds)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


@wp.kernel
def _slider_loss(q: wp.array[float], qd: wp.array[float], loss: wp.array[float]):
    loss[0] = q[0] + 0.3 * qd[0] - 0.2 * qd[1]


# Turning friction gradients off while shape_material_mu requires grad is reported at the first taped step.
_MU_UNCHECKED = r"requires_grad: shape_material_mu \(friction_gradients=False\)"


def _slider_rollout(device, mu, adjoint, push, *, combine="average", friction_gradients=True, tape=None, steps=6):
    model = _build_slider(device)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=friction_gradients)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        iterations=64,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
        contact_friction_gap_max=None,
        enable_restitution=False,
        friction_combine=combine,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=16)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_qd.assign(np.array([0.05, -0.02, 0.0], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.asarray(push, dtype=np.float32))
    contacts = pipeline.contacts()
    for k in range(steps):
        pipeline.collide(states[k], contacts)
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with tape if tape is not None else contextlib.nullcontext():
        wp.launch(_slider_loss, 1, inputs=[states[-1].joint_q, states[-1].joint_qd], outputs=[loss], device=device)
    return loss, model


def test_friction_coefficient_gradient_matches_finite_difference(test, device):
    """A sliding sphere's loss gradient in each shape's coefficient matches central differences, per combine mode.

    Without ``friction_gradients`` the tape leaves ``shape_material_mu.grad`` at zero, as it did before the option.
    """
    mu = [0.5, 0.7]
    eps = 1.0e-3
    for combine in ("average", "min", "max", "multiply"):
        for adjoint in ("unrolled", "truncated", "implicit"):
            for regime, push in (("slide", [60.0, 20.0, 0.0]), ("stick", [2.0, 0.8, 0.0])):
                tape = wp.Tape()
                loss, model = _slider_rollout(device, mu, adjoint, push, combine=combine, tape=tape)
                tape.backward(loss)
                gradient = model.shape_material_mu.grad.numpy()
                fd = np.zeros(2)
                for shape in range(2):
                    values = []
                    for sign in (1.0, -1.0):
                        shifted = list(mu)
                        shifted[shape] += sign * eps
                        values.append(_slider_rollout(device, shifted, adjoint, push, combine=combine)[0].numpy()[0])
                    fd[shape] = (values[0] - values[1]) / (2.0 * eps)
                with test.subTest(combine=combine, adjoint=adjoint, regime=regime):
                    np.testing.assert_allclose(gradient, fd, rtol=0.0, atol=2.0e-5 + 1.0e-3 * np.abs(fd).max())
                    if regime == "slide":
                        test.assertGreater(np.abs(gradient).max(), 0.04)
    tape = wp.Tape()
    with test.assertWarnsRegex(newton.NewtonWarning, _MU_UNCHECKED):
        loss, model = _slider_rollout(device, mu, "implicit", [60.0, 20.0, 0.0], friction_gradients=False, tape=tape)
    tape.backward(loss)
    np.testing.assert_array_equal(model.shape_material_mu.grad.numpy(), np.zeros(2, np.float32))


def test_default_options_differentiate_friction_coefficient(test, device):
    """Default options give the friction-coefficient gradient wherever it is supported; it matches central differences.

    The default leaves the forward and every other gradient bitwise as with ``friction_gradients=False``.
    """
    mu = [0.5, 0.7]
    eps = 1.0e-3
    push = [60.0, 20.0, 0.0]
    for adjoint in ("unrolled", "truncated", "implicit"):
        results = {}
        for setting in (None, False, True):
            tape = wp.Tape()
            warns = test.assertWarnsRegex(newton.NewtonWarning, _MU_UNCHECKED) if setting is False else None
            with warns or contextlib.nullcontext():
                loss, model = _slider_rollout(device, mu, adjoint, push, friction_gradients=setting, tape=tape)
            tape.backward(loss)
            results[setting] = (
                loss.numpy().copy(),
                model.shape_material_mu.grad.numpy().copy(),
                model.body_mass.grad.numpy().copy(),
            )
        fd = np.zeros(2)
        for shape in range(2):
            values = []
            for sign in (1.0, -1.0):
                shifted = list(mu)
                shifted[shape] += sign * eps
                values.append(_slider_rollout(device, shifted, adjoint, push, friction_gradients=None)[0].numpy()[0])
            fd[shape] = (values[0] - values[1]) / (2.0 * eps)
        with test.subTest(adjoint=adjoint):
            default_loss, default_mu, default_mass = results[None]
            np.testing.assert_allclose(default_mu, fd, rtol=0.0, atol=2.0e-5 + 1.0e-3 * np.abs(fd).max())
            test.assertGreater(np.abs(default_mu).max(), 0.04)
            np.testing.assert_array_equal(default_mu, results[True][1])
            np.testing.assert_array_equal(results[False][1], np.zeros(2, np.float32))
            np.testing.assert_array_equal(default_loss, results[False][0])
            np.testing.assert_array_equal(default_mass, results[False][2])
            test.assertGreater(np.abs(default_mass).max(), 0.0)


def test_default_friction_gradients_warns_where_unsupported(test, device):
    """Where friction coefficients are not differentiated, default options warn once that their gradient stays zero.

    ``friction_gradients=False`` silences the warning, and supported configurations do not warn.
    """
    message = r"shape_material_mu\.grad stays zero"

    def make(model, solver_options=None, **options):
        return SolverSteel(
            model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(**options),
            **(solver_options or {}),
        )

    with test.assertWarnsRegex(newton.NewtonWarning, message):
        solver = make(_build_slider(device), pgs_adjoint="barrier")
    test.assertFalse(solver._differentiable_step.friction_gradients)
    ellipsoid = {"friction_patch_limit_surface": "ellipsoid", "friction_anchor_beta": 0.2}
    with test.assertWarnsRegex(newton.NewtonWarning, message):
        solver = make(_build_boxes(device, 2), ellipsoid, pgs_adjoint="implicit")
    test.assertFalse(solver._differentiable_step.friction_gradients)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*shape_material_mu", category=newton.NewtonWarning)
        make(_build_slider(device), pgs_adjoint="barrier", friction_gradients=False)
        make(_build_boxes(device, 2), ellipsoid, pgs_adjoint="implicit", friction_gradients=False)
        for adjoint in ("unrolled", "truncated", "implicit"):
            solver = make(_build_slider(device), pgs_adjoint=adjoint)
            test.assertTrue(solver._differentiable_step.friction_gradients)
        # No shapes, or no gradient requested on the coefficients: nothing to differentiate, no warning.
        shapeless = newton.ModelBuilder()
        link = shapeless.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
        shapeless.add_articulation([shapeless.add_joint_revolute(-1, link, axis=(0.0, 1.0, 0.0))])
        for adjoint in ("implicit", "barrier"):
            solver = make(shapeless.finalize(device=device, requires_grad=True), pgs_adjoint=adjoint)
            test.assertFalse(solver._differentiable_step.friction_gradients)
        model = _build_slider(device)
        model.shape_material_mu.requires_grad = False
        solver = make(model, pgs_adjoint="barrier")
        test.assertFalse(solver._differentiable_step.friction_gradients)
    test.assertIsNone(steel.DifferentiableOptions().friction_gradients)


def _box_losses(device, mu, adjoint, *, tape=False):
    worlds = 4
    model = _build_boxes(device, worlds)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=True, implicit_regularization=1.0e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=options,
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            friction_anchor_beta=0.2,
            enable_restitution=False,
            articulation_constraint_max=64,
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * worlds)
    settle, steps = 20, 12
    states = [model.state(requires_grad=True) for _ in range(settle + steps + 1)]
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    joint_f = np.zeros((worlds, 6))
    velocity = np.zeros((worlds, 6))
    # Pushes below, near and above the Coulomb limit on kicked boxes: a patch that comes to rest, and three that slide.
    for world, base in enumerate((6.0, 14.0, 19.0, 30.0)):
        push = base * (1.0 + 0.05 * world)
        joint_f[world] = (push, 0.3 * push, 0.0, 0.0, 0.0, 0.05 * push)
        velocity[world, :2] = (0.01 * (world + 1), -0.005)
    settling, control = model.control(), model.control()
    control.joint_f.assign(joint_f.reshape(-1))
    recording = wp.Tape()
    for k in range(settle + steps):
        if k == settle:
            states[k].joint_qd.assign(states[k].joint_qd.numpy() + velocity.reshape(-1))
            newton.eval_fk(model, states[k].joint_q, states[k].joint_qd, states[k])
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        live = k >= settle
        with recording if (tape and live) else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control if live else settling, contacts, _DT)
    final = states[-1]
    rng = np.random.default_rng(42)
    weights_q = np.tile(rng.normal(size=7), worlds)
    weights_qd = 0.1 * np.tile(rng.normal(size=6), worlds)
    losses = (final.joint_q.numpy() * weights_q).reshape(worlds, -1).sum(1)
    losses += (final.joint_qd.numpy() * weights_qd).reshape(worlds, -1).sum(1)
    if not tape:
        return losses
    recording.backward(
        grads={
            final.joint_q: wp.array(weights_q.astype(np.float32), device=device),
            final.joint_qd: wp.array(weights_qd.astype(np.float32), device=device),
        }
    )
    return model.shape_material_mu.grad.numpy()


def test_patch_friction_coefficient_gradient_matches_finite_difference(test, device):
    """Friction patches scale each anchor's coefficient by its share; the gradient still reaches the shapes whole.

    Each world's box shape gets its own gradient; the shared ground's is the sum over worlds.
    """
    mu = np.full(5, 0.5)
    boxes, ground = [0, 1, 2, 3], [4]
    # Above 3e-4, one world's step from sliding to rest moves inside the difference.
    eps = 3.0e-4
    for adjoint in ("unrolled", "implicit"):
        gradient = _box_losses(device, mu, adjoint, tape=True)
        for group in (boxes, ground):
            plus, minus = mu.copy(), mu.copy()
            plus[group] += eps
            minus[group] -= eps
            fd = (_box_losses(device, plus, adjoint) - _box_losses(device, minus, adjoint)) / (2.0 * eps)
            tape_value = gradient[group] if group is boxes else gradient[ground].sum()
            expected = fd if group is boxes else fd.sum()
            with test.subTest(adjoint=adjoint, group="boxes" if group is boxes else "ground"):
                np.testing.assert_allclose(tape_value, expected, rtol=1.0e-2, atol=2.0e-4)


def _build_patch_box(device, mu, requires_grad=True):
    """One free box resting 0.5 mm deep on a plane: four corner contacts, one two-anchor patch region."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    cfg = newton.ModelBuilder.ShapeConfig(mu=mu, restitution=0.0, density=1000.0)
    box = builder.add_link(xform=wp.transform(wp.vec3(0.0, 0.0, 0.0495), wp.quat_identity()))
    builder.add_shape_box(box, hx=0.08, hy=0.05, hz=0.05, cfg=cfg)
    builder.add_articulation([builder.add_joint_free(parent=-1, child=box)])
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=requires_grad)


def _patch_box_loss(device, case, adjoint, q0=None, qd0=None, tape=None):
    """Loss of a kicked, pushed, spinning box after the case's steps; with ``tape``, also the initial-state adjoints."""
    mu, steps, contact_options = case
    model = _build_patch_box(device, mu)
    extra = {
        "implicit": {"implicit_regularization": 1.0e-6},
        # The barrier adjoint does not differentiate friction coefficients; the test reads no coefficient gradient.
        "barrier": {"barrier_energy": 1.0e-9, "parameter_check": "off"},
    }.get(adjoint, {})
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, **extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=options,
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            enable_restitution=False,
            **contact_options,
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    states[0].joint_q.assign(model.joint_q.numpy() if q0 is None else q0)
    states[0].joint_qd.assign(np.array([0.4, 0.15, 0.0, 0.0, 0.0, 2.0], np.float32) if qd0 is None else qd0)
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.array([3.0, 1.0, 0.0, 0.0, 0.0, 0.05], np.float32))
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    rng = np.random.default_rng(1)
    weights_q = rng.normal(size=7).astype(np.float32)
    weights_qd = (0.3 * rng.normal(size=6)).astype(np.float32)
    final = states[-1]
    loss = float(final.joint_q.numpy() @ weights_q + final.joint_qd.numpy() @ weights_qd)
    if tape is None:
        return loss
    tape.backward(
        grads={final.joint_q: wp.array(weights_q, device=device), final.joint_qd: wp.array(weights_qd, device=device)}
    )
    return states[0].joint_q.grad.numpy()[:3].astype(np.float64), states[0].joint_qd.grad.numpy().astype(np.float64)


def test_patch_contact_geometry_gradient_matches_finite_difference(test, device):
    """Initial-state gradients through patch friction against a static plane, against central differences.

    The patch build places each anchor at the midpoint of the two surface points, so the anchor follows the box along
    the plane but only half its motion along the normal; once the box tilts, the build also moves the anchors across
    onto the center of mass and splits the region's budget by the lever rule. Before the step differentiated those
    three placements, a sticking box was off by 8 % in d/dz after one step, and soft contacts by 1 % to 4 % after six.
    The barrier adjoint holds the shares constant, so it runs on the level box only, where they are equal.
    """
    cases = {
        "stick": (5.0, 1, {}),
        "regularized": (0.5, 6, {"contact_regularization": 0.5}),
        "hertz": (0.5, 6, {"contact_hertz": 10.0}),
    }
    q0 = _build_patch_box(device, 0.5, requires_grad=False).joint_q.numpy()
    qd0 = np.array([0.4, 0.15, 0.0, 0.0, 0.0, 2.0], np.float32)
    for name, case in cases.items():
        for adjoint in ("unrolled", "implicit", "barrier") if name == "stick" else ("unrolled", "implicit"):
            grad_q, grad_qd = _patch_box_loss(device, case, adjoint, tape=wp.Tape())
            fd_q = np.zeros(3)
            fd_qd = np.zeros(6)
            for index, eps in [(i, 3.0e-4) for i in range(3)]:
                values = []
                for sign in (1.0, -1.0):
                    shifted = q0.copy()
                    shifted[index] += sign * eps
                    values.append(_patch_box_loss(device, case, adjoint, q0=shifted))
                fd_q[index] = (values[0] - values[1]) / (2.0 * eps)
            for index in range(6):
                values = []
                for sign in (1.0, -1.0):
                    shifted = qd0.copy()
                    shifted[index] += sign * 1.0e-2
                    values.append(_patch_box_loss(device, case, adjoint, qd0=shifted))
                fd_qd[index] = (values[0] - values[1]) / 2.0e-2
            with test.subTest(case=name, adjoint=adjoint):
                test.assertLess(np.linalg.norm(grad_q - fd_q) / np.linalg.norm(fd_q), 2.0e-3, (grad_q, fd_q))
                test.assertLess(np.linalg.norm(grad_qd - fd_qd) / np.linalg.norm(fd_qd), 2.0e-3, (grad_qd, fd_qd))


def test_patch_jacobian_custom_adjoint_matches_native(test, device):
    """The Jacobian's custom adjoint matches Warp's adjoint of the kernel where the anchors follow the center of mass.

    After a few steps the soft box tilts, so its patch anchors sit on the center-of-mass line (_PRESSURE_ASIDE) and
    the friction points' derivative takes the across term.
    """
    from newton._src.solvers.steel import differentiable as steel_diff  # noqa: PLC0415

    model = _build_patch_box(device, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="implicit"),
            iterations=64,
            nesterov_momentum=False,
            velocity_limit_mode="stateless",
            enable_restitution=False,
            contact_hertz=10.0,
            deterministic=wp.DeterministicMode.NOT_GUARANTEED,
        )
    test.assertFalse(solver._ordered_rows)
    helper = solver._differentiable_step
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    states = [model.state(requires_grad=True) for _ in range(6)]
    states[0].joint_qd.assign(np.array([0.4, 0.15, 0.0, 0.0, 0.0, 2.0], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    control = model.control()
    control.joint_f.assign(np.array([3.0, 1.0, 0.0, 0.0, 0.0, 0.05], np.float32))
    tape = wp.Tape()
    for k in range(5):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], control, contacts, _DT)
    tape.zero()
    b = states[5]._steel_differentiable_buffers
    c = b.contacts
    route = c.forward_route
    flags = c.patch_pressure.flags.numpy()[: int(c.count.numpy()[0])]
    test.assertTrue(np.any(flags & int(steel_diff._PRESSURE_ASIDE)), flags)
    rng = np.random.default_rng(3)
    j_bars = {size: rng.normal(size=c.J[size].shape).astype(np.float32) for size in solver._size_groups}
    gradients = []
    for native in (True, False):
        b.body_q.grad.zero_()
        b.articulation_origin.grad.zero_()
        b.joint_S_s.grad.zero_()
        recording = wp.Tape()
        with recording:
            for size in solver._size_groups:
                if native:
                    wp.launch(
                        steel_diff._dense_contact_jacobian,
                        dim=(c.capacity, size),
                        inputs=[
                            c.count,
                            c.point0,
                            c.point1,
                            c.normal,
                            c.shape0,
                            c.shape1,
                            c.margin0,
                            c.margin1,
                            route.slot,
                            route.art_a,
                            route.art_b,
                            route.path,
                            route.slots_needed,
                            size,
                            solver._articulation_response_dof_count,
                            solver._art_group_idx,
                            solver._articulation_dof_start,
                            b.articulation_origin,
                            helper.body_dof_chain,
                            b.joint_S_s,
                            model.shape_body,
                            b.body_q,
                            int(solver._contact_shared_anchor),
                            steel_diff.free_rigid_friction_modes(solver),
                            solver._free_rigid_mu_torsional,
                            solver._free_rigid_mu_rolling,
                            int(solver._contact_friction_shared_anchor),
                            1,
                            c.patch_view.point_a,
                            c.patch_view.point_b,
                            c.patch_local_a,
                            c.patch_local_b,
                            c.patch_weight_a,
                            c.patch_location_map,
                            c.patch_q0,
                            c.patch_pressure,
                        ],
                        outputs=[c.J[size]],
                        device=device,
                    )
                else:
                    helper._record_dense_contact_jacobian_adjoint(b, c, route, c.point0, c.point1, c.normal, size, True)
        for size, j_bar in j_bars.items():
            c.J[size].grad.assign(j_bar)
        recording.backward()
        gradients.append(b.body_q.grad.numpy().copy())
        recording.zero()
    test.assertGreater(float(np.abs(gradients[0]).max()), 1.0e-2)
    np.testing.assert_allclose(gradients[1], gradients[0], rtol=0.0, atol=1.0e-4)


def _build_torsion_scene(device, shape):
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
    model = builder.finalize(device=device, requires_grad=True)
    set_torsion_radius(model, 0.05)
    return model


@wp.kernel
def _torsion_loss(q: wp.array[float], qd: wp.array[float], loss: wp.array[float]):
    loss[0] = q[0] - 0.5 * q[1] + 0.2 * qd[0] + 0.3 * qd[5]


def _torsion_loss_of(device, shape, spin, mu, adjoint, tape=None):
    model = _build_torsion_scene(device, shape)
    model.shape_material_mu.assign(np.asarray(mu, dtype=np.float32))
    options = steel.DifferentiableOptions(pgs_adjoint=adjoint, friction_gradients=True)
    solver = SolverSteel(
        model,
        differentiable=True,
        differentiable_options=options,
        iterations=32,
        nesterov_momentum=False,
        velocity_limit_mode="stateless",
        friction_anchor_beta=0.0,
    )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64)
    states = [model.state(requires_grad=True) for _ in range(5)]
    states[0].joint_qd.assign(np.array([0.2, 0.1, 0.0, 0.0, 0.0, spin, 0.5], np.float32))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    for k in range(4):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape if tape is not None else contextlib.nullcontext():
            solver.step(states[k], states[k + 1], None, contacts, _DT)
    loss = wp.zeros(1, dtype=float, device=device, requires_grad=True)
    with tape if tape is not None else contextlib.nullcontext():
        wp.launch(_torsion_loss, 1, inputs=[states[-1].joint_q, states[-1].joint_qd], outputs=[loss], device=device)
    return loss, model


def test_torsion_friction_coefficient_gradient_matches_finite_difference(test, device):
    """Contact torsion's spin budget ``r mu L`` moves with the coefficient: spin rows at their bound and inside it."""
    mu = [0.5, 0.7]
    eps = 1.0e-3
    for shape, spin in (("sphere", 20.0), ("sphere", 0.3), ("box", 20.0), ("box", 0.3)):
        for adjoint in ("unrolled", "implicit"):
            tape = wp.Tape()
            loss, model = _torsion_loss_of(device, shape, spin, mu, adjoint, tape)
            tape.backward(loss)
            gradient = model.shape_material_mu.grad.numpy()
            fd = np.zeros(2)
            for index in range(2):
                values = []
                for sign in (1.0, -1.0):
                    shifted = list(mu)
                    shifted[index] += sign * eps
                    values.append(_torsion_loss_of(device, shape, spin, shifted, adjoint)[0].numpy()[0])
                fd[index] = (values[0] - values[1]) / (2.0 * eps)
            with test.subTest(shape=shape, spin=spin, adjoint=adjoint):
                np.testing.assert_allclose(gradient, fd, rtol=2.0e-2, atol=1.0e-4)


def test_friction_gradients_rejects_unsupported(test, device):
    with test.assertRaisesRegex(ValueError, "friction_gradients requires pgs_adjoint other than 'barrier'"):
        steel.DifferentiableOptions(pgs_adjoint="barrier", friction_gradients=True)
    with test.assertRaisesRegex(ValueError, 'friction_patch_limit_surface="anchors" with friction_gradients=True'):
        SolverSteel(
            _build_slider(device),
            differentiable=True,
            differentiable_options=steel.DifferentiableOptions(pgs_adjoint="implicit", friction_gradients=True),
            friction_patch_limit_surface="ellipsoid",
            friction_anchor_beta=0.2,
            velocity_limit_mode="stateless",
        )


def _shared_ground_gradients(device, adjoint, world1_seed, *, options=None, solver_options=None):
    """Two sliding boxes on the shared ground, three taped steps, seeded on the output ``joint_qd``.

    World 1's seed is ``world1_seed``; returns ``shape_material_mu.grad`` (box 0, box 1, ground), the input
    ``joint_qd`` gradient per world and the last step's world flags.
    """
    worlds, steps = 2, 3
    model = _build_boxes(device, worlds)
    if options is None:
        options = {"world_diagnostics": True, "zero_nonfinite_adjoints": True}
    differentiable_options = steel.DifferentiableOptions(
        pgs_adjoint=adjoint, friction_gradients=True, implicit_regularization=1.0e-6, **options
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        solver = SolverSteel(
            model,
            differentiable=True,
            differentiable_options=differentiable_options,
            **{
                "iterations": 64,
                "nesterov_momentum": False,
                "velocity_limit_mode": "stateless",
                "friction_anchor_beta": 0.2,
                "enable_restitution": False,
                "articulation_constraint_max": 64,
                **(solver_options or {}),
            },
        )
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=64 * worlds)
    states = [model.state(requires_grad=True) for _ in range(steps + 1)]
    velocity = np.zeros((worlds, 6), np.float32)
    velocity[:, :2] = ((0.3, 0.1), (0.25, -0.1))
    states[0].joint_qd.assign(velocity.reshape(-1))
    newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
    tape = wp.Tape()
    for k in range(steps):
        contacts = pipeline.contacts()
        pipeline.collide(states[k], contacts)
        with tape:
            solver.step(states[k], states[k + 1], None, contacts, _DT)
    seed = np.ones((worlds, 6), np.float32)
    seed[1] = world1_seed
    tape.backward(grads={states[-1].joint_qd: wp.array(seed.reshape(-1), dtype=float, device=device)})
    flags = solver.differentiable_diagnostics(states[-1]).flags.numpy()
    return model.shape_material_mu.grad.numpy(), states[0].joint_qd.grad.numpy().reshape(worlds, 6), flags


def test_rejected_world_drops_friction_coefficient_gradient(test, device):
    """``zero_nonfinite_adjoints`` drops a diverged world's coefficient gradient, also from the shared ground.

    The accepted world's contributions stay: its box keeps its gradient and the ground keeps its share.
    """
    nonfinite = steel.DifferentiableDiagnostics.NONFINITE_ADJOINT
    for adjoint in ("unrolled", "implicit"):
        reference, reference_qd, _ = _shared_ground_gradients(device, adjoint, 1.0)
        alone, alone_qd, _ = _shared_ground_gradients(device, adjoint, 0.0)
        mu_grad, qd_grad, flags = _shared_ground_gradients(device, adjoint, np.nan)
        with test.subTest(adjoint=adjoint):
            # Both boxes slide: each world reaches its box and the ground.
            test.assertLess(reference[0], -1.0e-3)
            test.assertLess(reference[1], -1.0e-3)
            test.assertLess(alone[2], -1.0e-3)
            test.assertGreater(abs(reference[2] - alone[2]), 1.0e-3)
            test.assertEqual(alone[1], 0.0)
            test.assertFalse(flags[0] & nonfinite)
            test.assertTrue(flags[1] & nonfinite)
            test.assertTrue(np.isfinite(mu_grad).all(), mu_grad)
            test.assertEqual(mu_grad[1], 0.0)
            np.testing.assert_allclose(mu_grad, alone, rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_allclose(mu_grad[0], reference[0], rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_allclose(qd_grad[0], reference_qd[0], rtol=1.0e-6, atol=1.0e-9)
            np.testing.assert_array_equal(qd_grad[1], 0.0)
            np.testing.assert_allclose(alone_qd[0], reference_qd[0], rtol=1.0e-6, atol=1.0e-9)


def test_unconverged_world_drops_friction_coefficient_gradient(test, device):
    """``forward_residual_policy="zero"`` drops an unconverged world's coefficient gradient with its other adjoints."""
    unconverged = steel.DifferentiableDiagnostics.FORWARD_UNCONVERGED
    gradients = {}
    for policy in ("flag", "zero"):
        options = {
            "world_diagnostics": True,
            "forward": "production",
            "forward_residual_policy": policy,
            "forward_residual_tolerance": 0.0,
        }
        mu_grad, _, flags = _shared_ground_gradients(
            device, "implicit", 1.0, options=options, solver_options={"iterations": 2}
        )
        with test.subTest(policy=policy):
            test.assertTrue((flags & unconverged).all(), flags)
        gradients[policy] = mu_grad
    test.assertLess(gradients["flag"].max(), -1.0e-3)
    np.testing.assert_array_equal(gradients["zero"], 0.0)


class TestSteelDifferentiableFriction(unittest.TestCase):
    pass


for _device in get_test_devices():
    for _test in (
        test_friction_coefficient_gradient_matches_finite_difference,
        test_patch_friction_coefficient_gradient_matches_finite_difference,
        test_patch_contact_geometry_gradient_matches_finite_difference,
        test_patch_jacobian_custom_adjoint_matches_native,
        test_friction_gradients_rejects_unsupported,
        test_default_options_differentiate_friction_coefficient,
        test_default_friction_gradients_warns_where_unsupported,
        test_rejected_world_drops_friction_coefficient_gradient,
        test_unconverged_world_drops_friction_coefficient_gradient,
    ):
        add_function_test(TestSteelDifferentiableFriction, _test.__name__, _test, devices=[_device])
    # Contact torsion runs on CUDA only.
    if _device.is_cuda:
        add_function_test(
            TestSteelDifferentiableFriction,
            test_torsion_friction_coefficient_gradient_matches_finite_difference.__name__,
            test_torsion_friction_coefficient_gradient_matches_finite_difference,
            devices=[_device],
        )


if __name__ == "__main__":
    unittest.main()
