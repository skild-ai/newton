# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Example SDF RJ45 Plug-Socket Insertion

Use the translation gizmo to move the plug toward the socket.
Click an axis arrow to slide along one axis, or a plane square
for two-axis motion. The latch deflects on entry and locks
the plug once fully inserted. Right-drag the latch down and back
to unplug.

Success criteria:
- A cable-attached RJ45 plug and matching socket appear.
- Drag the translation gizmo along the insertion axis: the latch deflects and the plug seats in the
  socket.
- The seated latch prevents simply withdrawing the plug.
- Right-drag the latch down and pull back, with or without the gizmo: the plug releases without
  passing through the socket walls.

Runs:
- `python -m newton.examples contacts_rj45_plug`
"""

import dataclasses
import logging

import numpy as np
import warp as wp
from pxr import Usd, UsdGeom

import newton
import newton.examples
import newton.usd
from newton.examples.cable import solver as cable_solver
from newton.math import quat_between_vectors_robust

logger = logging.getLogger(__name__)

CONTACT_KE = 1.0e5
CONTACT_KD = 0.0

SHAPE_CFG = newton.ModelBuilder.ShapeConfig(
    mu=0.0,
    ke=CONTACT_KE,
    kd=CONTACT_KD,
    gap=0.002,
    density=1.0e6,
    mu_torsional=0.0,
    mu_rolling=0.0,
)

# Picking commands an acceleration, so its force on the latch scales with the latch's inertia. A
# denser latch gets a press strong enough to hold it down against its return spring while the plug
# is pulled out.
LATCH_SHAPE_CFG = dataclasses.replace(SHAPE_CFG, density=30.0 * SHAPE_CFG.density)

MESH_SDF_MAX_RESOLUTION = 128
MESH_SDF_NARROW_BAND_RANGE = (-2.0 * SHAPE_CFG.gap, 2.0 * SHAPE_CFG.gap)

PLUG_Y_OFFSET = -0.025

# --insert: (time [s], gizmo y offset from the start [m]) keyframes. -PLUG_Y_OFFSET is fully inserted, and the push
# aims past it so the gizmo spring seats the plug and snaps the latch; the last key pulls back against the latch.
INSERT_PUSH = -PLUG_Y_OFFSET + 0.015
INSERT_KEYS = ((0.3, 0.0), (1.8, INSERT_PUSH), (2.6, INSERT_PUSH), (3.4, 0.0))
INSERT_LATCHED_TOL = 0.002  # [m] the plug may back out this far against the latch

CABLE_RADIUS = 0.00325
CABLE_KINEMATIC_COUNT = 4  # first N rod bodies are inside the plug and follow it
SOCKET_OPACITY = 0.35

# Contact parameters for cable and ground plane (tuned for VBD).
CABLE_MU = 2.0

# Latch revolute-joint tuning.
LATCH_LIMIT_LOWER = -0.2  # max inward deflection [rad]
LATCH_LIMIT_UPPER = 0.3  # max outward deflection [rad]
LATCH_SPRING_KE = 0.15  # angular return-spring stiffness [N*m/rad]
LATCH_SPRING_KD = 0.03  # angular return-spring damping [N*m*s/rad]
LATCH_LIMIT_KD = 1.0e-4  # angular limit damping [N*m*s/rad]


@wp.kernel
def _apply_gizmo_force(
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    body_mass: wp.array[float],
    pick_target: wp.array[wp.vec3],
    stiffness: float,
    damping: float,
    pick_body: wp.array[int],
    plug_ids: wp.array[int],
    latch_ids: wp.array[int],
    gravity: wp.vec3,
):
    """Apply the gizmo spring to the plug and latch, and cancel their gravity.

    The spring pulls the plug toward ``pick_target[0]``, and gives the latch the same acceleration so
    it moves with the plug. The body the viewer picks, ``pick_body[0]``, gets no gizmo force: the pick
    drives it, while the gizmo keeps driving the other body. Gravity is canceled on both bodies, so
    only the cable sags. One thread per world.
    """
    plug_idx = plug_ids[wp.tid()]
    latch_idx = latch_ids[wp.tid()]
    # Cancel gravity for plug and latch unconditionally.
    anti_g0 = -gravity * body_mass[plug_idx]
    anti_g1 = -gravity * body_mass[latch_idx]
    wp.atomic_add(body_f, plug_idx, wp.spatial_vector(anti_g0, wp.vec3(0.0)))
    wp.atomic_add(body_f, latch_idx, wp.spatial_vector(anti_g1, wp.vec3(0.0)))

    target = pick_target[0]
    picked_body = pick_body[0]

    pos0 = wp.transform_get_translation(body_q[plug_idx])
    mass0 = body_mass[plug_idx]
    mult0 = 10.0 + mass0

    if picked_body != plug_idx:
        vel0 = wp.spatial_top(body_qd[plug_idx])
        f0 = mult0 * (stiffness * (target - pos0) - damping * vel0)
        wp.atomic_add(body_f, plug_idx, wp.spatial_vector(f0, wp.vec3(0.0)))

    if picked_body != latch_idx:
        vel1 = wp.spatial_top(body_qd[latch_idx])
        mass1 = body_mass[latch_idx]
        spring_accel = (target - pos0) * (mult0 * stiffness / mass0)
        f1 = spring_accel * mass1 - vel1 * ((10.0 + mass1) * damping)
        wp.atomic_add(body_f, latch_idx, wp.spatial_vector(f1, wp.vec3(0.0)))


@wp.kernel
def _sync_cable_anchors(
    source: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    plug_ids: wp.array[int],
    anchors_per_world: int,
    anchor_indices: wp.array[int],
    anchor_offsets: wp.array[wp.vec3],
    anchor_rotations: wp.array[wp.quat],
):
    """Copy each world's plug transform into its kinematic cable bodies."""
    tid = wp.tid()
    plug_tf = source[plug_ids[tid // anchors_per_world]]
    plug_pos = wp.transform_get_translation(plug_tf)
    plug_rot = wp.transform_get_rotation(plug_tf)
    idx = anchor_indices[tid]
    anchor_world = plug_pos + wp.quat_rotate(plug_rot, anchor_offsets[tid])
    cable_rot = wp.normalize(wp.mul(plug_rot, anchor_rotations[tid]))
    body_q[idx] = wp.transform(anchor_world, cable_rot)
    if body_qd:
        body_qd[idx] = wp.spatial_vector(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


@wp.kernel
def _align_cable_orientations(
    body_q: wp.array[wp.transform],
    cable_body_idx: wp.array[int],
    cable_next_idx: wp.array[int],
    cable_next_start_offsets: wp.array[wp.vec3],
):
    """Swing-correct each dynamic cable capsule to its deformed segment direction.

    Keeps the body origin (capsule midpoint/COM) fixed and only updates
    the rotation so +Z points toward the next capsule's start endpoint.
    """
    tid = wp.tid()
    bi = cable_body_idx[tid]
    bi_next = cable_next_idx[tid]

    tf = body_q[bi]
    pos = wp.transform_get_translation(tf)
    rot = wp.transform_get_rotation(tf)

    next_tf = body_q[bi_next]
    next_pos = wp.transform_get_translation(next_tf)
    next_rot = wp.transform_get_rotation(next_tf)
    seg = next_pos + wp.quat_rotate(next_rot, cable_next_start_offsets[tid]) - pos
    seg_len = wp.length(seg)
    if seg_len < 1.0e-10:
        return
    d = seg / seg_len

    z_current = wp.quat_rotate(rot, wp.vec3(0.0, 0.0, 1.0))
    q_swing = quat_between_vectors_robust(z_current, d)
    rot_new = wp.normalize(wp.mul(q_swing, rot))

    body_q[bi] = wp.transform(pos, rot_new)


def _load_mesh(stage, prim_path: str) -> tuple[newton.Mesh, wp.vec3]:
    """Load a mesh from USD, center at prim origin, and build SDF.

    Returns:
        Tuple of (mesh, prim_pos) where prim_pos is the prim world-space
        translation [m], usable as the body/shape position.
    """
    prim = stage.GetPrimAtPath(prim_path)
    usd_mesh = newton.usd.get_mesh(prim, load_normals=True)

    tf = newton.usd.get_transform(prim, local=False)
    prim_pos = wp.transform_get_translation(tf)

    vertices = np.array(usd_mesh.vertices, dtype=np.float32)
    indices = np.array(usd_mesh.indices, dtype=np.int32)
    normals = np.array(usd_mesh.normals, dtype=np.float32) if usd_mesh.normals is not None else None

    mesh = newton.Mesh(vertices, indices, normals=normals)
    mesh.build_sdf(
        max_resolution=MESH_SDF_MAX_RESOLUTION,
        narrow_band_range=MESH_SDF_NARROW_BAND_RANGE,
        margin=SHAPE_CFG.gap,
    )
    return mesh, prim_pos


def _load_cable_centerline(stage) -> tuple[wp.vec3, ...]:
    """Load cable centerline from the ``/World/CableCurve`` BasisCurves prim.

    Returns world-space positions with :data:`PLUG_Y_OFFSET` applied.
    """
    prim = stage.GetPrimAtPath("/World/CableCurve")
    all_points = UsdGeom.BasisCurves(prim).GetPointsAttr().Get()

    tf = newton.usd.get_transform(prim, local=False)
    prim_pos = wp.transform_get_translation(tf)

    return tuple(
        wp.vec3(
            float(p[0]) + float(prim_pos[0]),
            float(p[1]) + float(prim_pos[1]) + PLUG_Y_OFFSET,
            float(p[2]) + float(prim_pos[2]),
        )
        for p in all_points
    )


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_time = 0.0
        # Native Steel's propagation response holds the latch at 3 substeps of 8 sweeps as at 6 of 12 (the plug backs
        # out 0.34 mm against a 2 mm tolerance either way).
        self.sim_substeps, self.sim_iterations = cable_solver.budget(args, 6, 12, propagation=(3, 8))
        self.sim_dt = self.frame_dt / self.sim_substeps

        self.clamps = cable_solver.CableClamps(args)
        self.viewer = viewer
        # Script the gizmo: insert the plug, then pull it back against the latch.
        self.insert = bool(getattr(args, "insert", False))
        self._latch_deflection_min = 0.0
        self.pick_stiffness = 50.0
        self.pick_damping = 10.0

        usd_path = newton.examples.get_asset("rj45_plug.usd")
        stage = Usd.Stage.Open(usd_path)

        socket_mesh, sc = _load_mesh(stage, "/World/Socket")
        plug_mesh, pc = _load_mesh(stage, "/World/Plug")
        latch_mesh, lc = _load_mesh(stage, "/World/Latch")

        # One world's scene; it is replicated into ``--world-count`` worlds below.
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = 0.005

        # Socket (static body)
        socket_shape = builder.add_shape_mesh(
            -1,
            mesh=socket_mesh,
            xform=wp.transform(sc, wp.quat_identity()),
            cfg=SHAPE_CFG,
            opacity=SOCKET_OPACITY,
            label="socket",
        )

        # Plug (dynamic body, offset along -Y insertion axis)
        plug_pos = wp.vec3(pc[0], pc[1] + PLUG_Y_OFFSET, pc[2])
        self._plug_body = builder.add_link(
            xform=wp.transform(plug_pos, wp.quat_identity()),
            label="plug",
        )
        plug_shape = builder.add_shape_mesh(
            self._plug_body,
            mesh=plug_mesh,
            cfg=SHAPE_CFG,
        )

        # Latch (dynamic body, same Y offset as plug)
        latch_pos = wp.vec3(lc[0], lc[1] + PLUG_Y_OFFSET, lc[2])
        self._latch_body = builder.add_link(
            xform=wp.transform(latch_pos, wp.quat_identity()),
            label="latch",
        )
        latch_shape = builder.add_shape_mesh(
            self._latch_body,
            mesh=latch_mesh,
            cfg=LATCH_SHAPE_CFG,
        )
        connector_shapes = (socket_shape, plug_shape, latch_shape)

        # D6 joint: world -> plug (free translation, locked rotation)
        JointDof = newton.ModelBuilder.JointDofConfig
        d6_joint = builder.add_joint_d6(
            parent=-1,
            child=self._plug_body,
            linear_axes=(
                JointDof(axis=(1.0, 0.0, 0.0)),
                JointDof(axis=(0.0, 1.0, 0.0)),
                JointDof(axis=(0.0, 0.0, 1.0)),
            ),
            angular_axes=None,
            parent_xform=wp.transform(plug_pos, wp.quat_identity()),
            child_xform=wp.transform_identity(),
        )

        # Revolute joint: plug -> latch (hinge along -X axis)
        rev_joint = builder.add_joint_revolute(
            parent=self._plug_body,
            child=self._latch_body,
            axis=(-1.0, 0.0, 0.0),
            parent_xform=wp.transform(lc - pc, wp.quat_identity()),
            child_xform=wp.transform_identity(),
            target_ke=LATCH_SPRING_KE,
            target_kd=LATCH_SPRING_KD,
            limit_lower=LATCH_LIMIT_LOWER,
            limit_upper=LATCH_LIMIT_UPPER,
            limit_kd=LATCH_LIMIT_KD,
            collision_filter_parent=True,
        )

        builder.add_articulation([d6_joint, rev_joint])

        cable_points = _load_cable_centerline(stage)
        rod = newton.Rod(cable_points, radius=CABLE_RADIUS)
        cable_quats = [wp.quat(*(float(value) for value in frame)) for frame in rod.quaternions]
        bend_stiffness = 1.0e1

        rod_bodies, _ = builder.add_rod(
            rod=rod,
            cfg=dataclasses.replace(
                builder.default_shape_cfg,
                ke=CONTACT_KE,
                kd=CONTACT_KD,
                mu=CABLE_MU,
            ),
            bend_stiffness=bend_stiffness,
            bend_damping=1.0e0,
            label="cable",
        )

        # Collision-filter cable segments that overlap the plug at rest.
        for body_idx in rod_bodies[:CABLE_KINEMATIC_COUNT]:
            for cable_shape in builder.body_shapes[body_idx]:
                for conn_shape in connector_shapes:
                    builder.add_shape_collision_filter_pair(cable_shape, conn_shape)

        # Lock the kinematic prefix and the far cable end.
        for idx in (*rod_bodies[:CABLE_KINEMATIC_COUNT], rod_bodies[-1]):
            self.clamps.pin(builder, idx, moving=(idx != rod_bodies[-1]))

        anchor_body_ids = tuple(rod_bodies[:CABLE_KINEMATIC_COUNT])
        anchor_offsets = tuple(
            0.5 * (cable_points[i] + cable_points[i + 1]) - plug_pos for i in range(CABLE_KINEMATIC_COUNT)
        )
        anchor_rots = tuple(cable_quats[i] for i in range(CABLE_KINEMATIC_COUNT))

        self.clamps.finish(builder)
        template = builder
        self.world_count = max(1, int(getattr(args, "world_count", 1)))
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
        builder.rigid_gap = template.rigid_gap
        builder.add_ground_plane()
        builder.replicate(template, copy_count=self.world_count)
        stride = template.body_count
        self.clamps.replicate(self.world_count, stride, template.joint_count, template.articulation_count)

        def expand(ids):
            return [w * stride + i for w in range(self.world_count) for i in ids]

        if not self.clamps.steel:
            builder.color()
        self.model = builder.finalize()
        device = self.model.device

        # World 0's plug and latch, which the gizmo and the viewer follow, and every world's.
        self._plug_ids = wp.array(expand([self._plug_body]), dtype=int, device=device)
        self._latch_ids = wp.array(expand([self._latch_body]), dtype=int, device=device)
        self._cable_anchor_count = len(anchor_body_ids)
        self._cable_anchor_indices = wp.array(expand(anchor_body_ids), dtype=int, device=device)
        self._cable_anchor_offsets = wp.array(anchor_offsets * self.world_count, dtype=wp.vec3, device=device)
        self._cable_anchor_rotations = wp.array(anchor_rots * self.world_count, dtype=wp.quat, device=device)

        # Endpoint alignment: include the last kinematic body so it aims toward
        # the first dynamic body's start endpoint after deformation. The
        # kinematic prefix is reset by _sync_cable_anchors before each solve;
        # dynamic body rotations carry into the next collision pass.
        align_start = max(CABLE_KINEMATIC_COUNT - 1, 0)
        align_bodies = tuple(rod_bodies[align_start:-1])
        align_next = tuple(rod_bodies[align_start + 1 :])
        align_next_start_offsets = tuple(
            wp.vec3(0.0, 0.0, -0.5 * float(wp.length(cable_points[i + 2] - cable_points[i + 1])))
            for i in range(align_start, len(rod_bodies) - 1)
        )
        self._cable_align_indices = wp.array(expand(align_bodies), dtype=int, device=device)
        self._cable_align_next = wp.array(expand(align_next), dtype=int, device=device)
        self._cable_align_next_start_offsets = wp.array(
            align_next_start_offsets * self.world_count, dtype=wp.vec3, device=device
        )
        self._cable_align_count = len(align_bodies) * self.world_count

        self.viewer.set_model(self.model)
        self.viewer.picking_enabled = True

        self.viewer.set_camera(
            pos=wp.vec3(0.125, plug_pos[1] - 0.025, 0.03),
            pitch=-10.0,
            yaw=180.0,
        )
        self.viewer.camera_speed = 0.2

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # Contacts per world: the task's peak, 297 contacts while the plug is inserted, under Steel and VBD, with a quarter on top.
        self.contacts_per_world = cable_solver.contact_budget(self.model, 10)
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            rigid_contact_max=self.contacts_per_world * self.model.world_count,
            include_static_kinematic_pairs=True,
            **cable_solver.pipeline_options(args),
        )
        self.contacts = self.collision_pipeline.contacts()

        self._initial_body_q = self.state_0.body_q.numpy().copy()

        self.clamps.bind(self.model)
        self.solver = cable_solver.make_solver(
            self.model,
            args,
            enable_joint_limits=True,
            # Per world: three rows per budgeted contact, six per clamped body and one limit row per DOF.
            contacts=self.contacts_per_world,
            contact_rows=3 * self.contacts_per_world
            + 6 * len(self.clamps.bodies) // self.world_count
            + self.model.joint_dof_count // max(self.model.world_count, 1),
            iterations=self.sim_iterations,
            rigid_body_contact_buffer_size=256,
        )

        self._rest_pos = plug_pos
        self.gizmo_tf = wp.transform(plug_pos, wp.quat_identity())

        self._pick_body = wp.array([-1], dtype=int, device=self.model.device)
        self._pick_target = wp.zeros(1, dtype=wp.vec3, device=self.model.device)
        self._gravity = wp.vec3(*self.model.gravity.numpy()[-1])

        self.capture()

    def capture(self):
        with wp.ScopedCapture() as capture:
            self.simulate()
        self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            wp.launch(
                kernel=_apply_gizmo_force,
                dim=self.world_count,
                inputs=(
                    self.state_0.body_q,
                    self.state_0.body_qd,
                    self.state_0.body_f,
                    self.model.body_mass,
                    self._pick_target,
                    self.pick_stiffness,
                    self.pick_damping,
                    self._pick_body,
                    self._plug_ids,
                    self._latch_ids,
                    self._gravity,
                ),
                device=self.model.device,
            )
            self.viewer.apply_forces(self.state_0)

            # Teleport kinematic cable bodies to follow the plug before the
            # solver runs, so joint constraints at the boundary see the
            # correct anchor positions and rest-relative rotations.
            wp.launch(
                kernel=_sync_cable_anchors,
                dim=CABLE_KINEMATIC_COUNT * self.world_count,
                inputs=(
                    self.state_0.body_q,
                    self.clamps.targets if self.clamps.steel else self.state_0.body_q,
                    None if self.clamps.steel else self.state_0.body_qd,
                    self._plug_ids,
                    self._cable_anchor_count,
                    self._cable_anchor_indices,
                    self._cable_anchor_offsets,
                    self._cable_anchor_rotations,
                ),
                device=self.model.device,
            )
            self.clamps.update(self.state_0, self.sim_dt)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

            # Snap each capsule's +Z to the next capsule's start endpoint so
            # collision/render geometry follows the deformed centerline.
            if not self.clamps.steel:
                wp.launch(
                    kernel=_align_cable_orientations,
                    dim=self._cable_align_count,
                    inputs=(
                        self.state_0.body_q,
                        self._cable_align_indices,
                        self._cable_align_next,
                        self._cable_align_next_start_offsets,
                    ),
                    device=self.model.device,
                )

    def step(self):
        if self.insert:
            dy = float(np.interp(self.sim_time, *zip(*INSERT_KEYS, strict=True)))
            self.gizmo_tf = wp.transform(
                wp.vec3(self._rest_pos[0], self._rest_pos[1] + dy, self._rest_pos[2]), wp.quat_identity()
            )
        gp = wp.transform_get_translation(self.gizmo_tf)

        picking = getattr(self.viewer, "picking", None)
        picked_body = picking.pick_body if picking is not None else -1

        self._pick_body.assign([picked_body])
        self._pick_target.assign([gp])

        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()

        self.sim_time += self.frame_dt

        if not self.clamps.steel:
            counts = self.solver.body_body_contact_counts.numpy()
            buf = self.solver.body_body_contact_buffer_pre_alloc
            overflow = np.where(counts > buf)[0]
            if len(overflow):
                for i in overflow:
                    label = self.model.body_label[i] if hasattr(self.model, "body_label") else i
                    logger.warning(
                        "Contact overflow on body %s (idx=%d): %d contacts (buffer=%d)", label, i, counts[i], buf
                    )

        if self.insert:
            # Hinge angle about -X from the body poses; the plug cannot rotate.
            body_q = self.state_0.body_q.numpy()
            plug = body_q[self._plug_ids.numpy()]
            latch = body_q[self._latch_ids.numpy()]
            plug_qx, plug_qw = plug[:, 3], plug[:, 6]
            latch_qx, latch_qw = latch[:, 3], latch[:, 6]
            latch_angle = -2.0 * np.arctan2(
                latch_qx * plug_qw - latch_qw * plug_qx, latch_qw * plug_qw + latch_qx * plug_qx
            )
            self._latch_deflection_min = np.minimum(self._latch_deflection_min, latch_angle)
            return

        # Snap gizmo to the plug when the user isn't dragging it.
        gizmo_active = bool(getattr(self.viewer, "gizmo_is_using", False))
        if not gizmo_active:
            plug_tf = self.state_0.body_q.numpy()[self._plug_body]
            if picked_body >= 0:
                snap = wp.vec3(*plug_tf[:3])
            else:
                snap = wp.vec3(self._rest_pos[0], plug_tf[1], self._rest_pos[2])
            self.gizmo_tf[:] = wp.transform(snap, wp.quat_identity())

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_gizmo("plug", self.gizmo_tf, rotate=())
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def test_final(self):
        cable_solver.check_capacity(self.solver)
        body_q = self.state_0.body_q.numpy()
        initial_q = self._initial_body_q
        for i in range(len(body_q)):
            assert np.all(np.isfinite(body_q[i])), f"Body {i} has non-finite transform"
            drift = np.linalg.norm(body_q[i] - initial_q[i])
            assert drift < 1.0, f"Body {i} drifted {drift:.4f} from initial transform"
        if self.insert and self.sim_time >= INSERT_KEYS[-1][0]:
            backed_out = -PLUG_Y_OFFSET - (body_q[self._plug_ids.numpy(), 1] - self._rest_pos[1])
            world = int(np.argmax(backed_out))
            assert backed_out[world] < INSERT_LATCHED_TOL, (
                f"world {world}: plug backed out {backed_out[world] * 1e3:.1f} mm: the latch did not hold"
            )
            deflection = np.broadcast_to(self._latch_deflection_min, (self.world_count,))
            world = int(np.argmax(deflection))
            assert deflection[world] < -0.05, f"world {world}: latch never deflected (min {deflection[world]:.3f} rad)"

    @staticmethod
    def create_parser():
        parser = cable_solver.create_parser(solve_mode="colored")
        newton.examples.add_world_count_arg(parser)
        parser.add_argument(
            "--insert",
            action="store_true",
            help="Script the gizmo: insert the plug, then pull it back against the latch.",
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
