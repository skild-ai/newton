# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Experimental rolling and spin friction rows for free-body contacts.

A contact gets a row when either of its shapes' :attr:`~newton.Model.shape_material_friction_mode` enables its
component: torsional friction adds a spin row about the contact normal bounded by
:attr:`~newton.Model.shape_material_mu_torsional` [m], rolling friction a rolling pair about the contact tangents
bounded by :attr:`~newton.Model.shape_material_mu_rolling` [m]. Each coefficient is the larger of the
two shapes' values, times the solver's ``contact_friction_scale``. The rows follow the contact's sliding pair,
``[normal, t1, t2, roll1, roll2, spin]``, and are bounded by their coefficient times the pooled normal load
of the contact's patch: the rolling pair on a disk, the spin row on a box. Only contacts on the free-body
route (free bodies against free bodies or static and kinematic geometry) receive them. Articulated contacts
(cable or robot links) take a rolling pair only with ``articulated_rolling_friction=True``, from the shapes'
friction modes and rolling coefficients; their spin is contact torsion's.
"""

import numpy as np
import warp as wp

from ...geometry.flags import ShapeFlags
from ...sim import ShapeFrictionMode
from ...sim.enums import FRICTION_ROLLING_BIT, FRICTION_TORSIONAL_BIT, JointType
from ...sim.shape_contact_pairs import (
    _shape_contact_pair_override,
    _shape_contact_pair_topology,
)
from .contact_torsion import _SUPPORTED_TYPES
from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    MF_META_ROW_TYPE_BITS,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    AngularFrictionStatus,
    accumulate_free_rigid_angular_wrenches_from_impulses,
    add_free_rigid_angular_torques_to_contact_f,
    build_mf_angular_friction_rows,
    build_propagation_free_rigid_angular_rows,
    clamp_free_rigid_angular_coefficients,
    override_free_rigid_angular_coefficients,
)

# Angular rows follow rigid contacts, so a shape takes part only while it collides with shapes.
_COLLIDE_FLAGS = int(ShapeFlags.COLLIDE_SHAPES)


def configure_free_rigid_angular_friction(solver, model) -> None:
    """Decide from the shapes' friction modes and the solver-wide overrides whether free-body contacts get angular rows.

    Needs the free-body classification. Raises :class:`ValueError` for an invalid mode, override or coefficient the rows
    read, and :class:`NotImplementedError` for an override under options the rows do not support; without an override
    such options leave the rows off.
    """
    torsional, rolling = solver._free_rigid_torsional_friction, solver._free_rigid_rolling_friction
    overridden = torsional is not None or rolling is not None
    solver._free_rigid_angular_rows = False
    solver._free_rigid_route_body = None
    solver._angular_status = AngularFrictionStatus()
    solver._free_rigid_override_modes = None
    # Explicit overrides are checked whatever the model holds. Scaled in float32, as the kernels scale the shapes'
    # coefficients; -1 keeps the shape data.
    scale = np.float32(solver._contact_friction_scale)
    solver._free_rigid_override_values = [-1.0, -1.0]
    for index, (name, value) in enumerate(
        (("free_rigid_torsional_friction", torsional), ("free_rigid_rolling_friction", rolling))
    ):
        if value is not None:
            with np.errstate(over="ignore"):
                scaled = np.float32(value) * scale
            if not np.isfinite(scaled):
                raise ValueError(f"{name} * contact_friction_scale must be finite in float32")
            solver._free_rigid_override_values[index] = float(scaled)
    if overridden and not free_rigid_angular_rows_supported(solver):
        raise NotImplementedError(
            "free_rigid_*_friction overrides require CUDA, row_schedule='interleaved', "
            "friction_mode='fixed_normal' and no contact compliance"
        )
    modes = model.shape_material_friction_mode
    if not model.shape_count or not solver._has_free_rigid_bodies:
        return
    values = modes.numpy() if modes is not None else np.full(model.shape_count, int(ShapeFrictionMode.SLIDING))
    _check_mode_values(values)
    route_body = _free_rigid_route_body_mask(solver, model)
    shape_body = model.shape_body.numpy()
    route_shape = (shape_body < 0) | (route_body[np.maximum(shape_body, 0)] != 0)
    if not overridden and not np.any(route_shape & ((values & (FRICTION_TORSIONAL_BIT | FRICTION_ROLLING_BIT)) != 0)):
        return
    if not free_rigid_angular_rows_supported(solver):
        return
    solver._free_rigid_angular_rows = True
    solver._free_rigid_route_body = wp.array(route_body, dtype=wp.int32, device=model.device)
    solver._free_rigid_excluded_pairs = wp.array(
        model.shape_collision_filter_pairs_array(), dtype=wp.vec2i, device=model.device
    )
    if overridden:
        solver._free_rigid_override_modes = wp.zeros(model.shape_count, dtype=wp.int32, device=model.device)


def validate_free_rigid_angular_overrides(solver, torsional: float | None, rolling: float | None) -> None:
    """Store the solver-wide torsional and rolling overrides [m]; raises :class:`ValueError` unless finite and >= 0."""
    for name, value in (("free_rigid_torsional_friction", torsional), ("free_rigid_rolling_friction", rolling)):
        if value is not None and (not np.isfinite(float(value)) or float(value) < 0.0):
            raise ValueError(f"{name} must be finite and non-negative [m], or None")
    solver._free_rigid_torsional_friction = None if torsional is None else float(torsional)
    solver._free_rigid_rolling_friction = None if rolling is None else float(rolling)


def free_rigid_friction_modes(solver) -> wp.array | None:
    """Return the per-shape friction modes the free-body angular rows read: the overrides' copy, else the model's."""
    if solver._free_rigid_override_modes is not None:
        return solver._free_rigid_override_modes
    return solver.model.shape_material_friction_mode


def free_rigid_angular_rows_supported(solver) -> bool:
    """Return whether the solver's device and options support the free-body angular rows."""
    return (
        solver.model.device.is_cuda
        and solver._row_schedule == "interleaved"
        and solver._friction_mode == "fixed_normal"
        and not solver._contact_compliance
    )


def unsupplied_angular_friction(solver, modes: np.ndarray, torsion_radius: np.ndarray) -> tuple[bool, bool, bool, bool]:
    """Return whether a candidate contact pair requests rolling, or torsional, friction that no row supplies.

    A pair whose bodies both take the free-body route gets the rows its modes enable, and nothing without the
    free-body angular rows; off that route torsional friction comes from a positive ``torsion_radius`` [m] on either
    shape when contact torsion supports both geometries. A body-variant row that the current selection leaves empty
    has no pairs. Returns the unsupplied rolling requests on free-body pairs and off them, then the same for torsion.
    """
    model = solver.model
    present = _present_shapes(model) if model._has_variant_rows else None
    shape_body = model.shape_body.numpy()
    route = np.zeros(max(model.body_count, 1), dtype=np.int32)
    if solver._has_free_rigid_bodies:
        route = _free_rigid_route_body_mask(solver, model)
    on_route = (shape_body < 0) | (route[np.maximum(shape_body, 0)] != 0)
    rows = solver._free_rigid_angular_rows
    none = np.zeros_like(on_route)
    # Patch torsion, host and device, builds a row only when both shapes have supported geometry, or when both are
    # hydroelastic: their hydroelastic contacts measure the patch.
    geometry = np.isin(model.shape_type.numpy(), _SUPPORTED_TYPES)
    hydroelastic = (model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)) != 0
    unsupplied = []
    for bit, radius, supported, hydro in (
        (FRICTION_ROLLING_BIT, none, none, none),
        (FRICTION_TORSIONAL_BIT, torsion_radius > 0.0, geometry, hydroelastic),
    ):
        requested = modes & bit != 0
        # Free-body pairs count only without rows; with rows assumed, only the pairs off the route remain.
        unsupplied.append(
            _has_unsupplied_pair(model, requested, on_route, radius, supported, rows, present, True, hydro)
        )
        unsupplied.append(
            _has_unsupplied_pair(model, requested, on_route, radius, supported, True, present, False, hydro)
        )
    return tuple(unsupplied)


@wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)
def articulated_rolling_coefficients(
    modes: wp.array[wp.int32],
    mu_rolling: wp.array[float],
    scale: float,
    # outputs
    articulated_mu_rolling: wp.array[float],
):
    """Each shape's rolling coefficient for articulated contacts [m]: zero unless its friction mode enables rolling."""
    shape = wp.tid()
    value = float(0.0)
    if (modes[shape] & FRICTION_ROLLING_BIT) != 0:
        value = wp.max(mu_rolling[shape] * scale, 0.0)
    articulated_mu_rolling[shape] = value


def articulated_rolling_shapes(solver, model, enabled: bool) -> bool:
    """Decide at construction whether articulated contacts (cable links, robot links) take rolling rows.

    With ``enabled``, they do when a shape on a body of an articulation that is not a single free body has a friction
    mode with rolling and a positive :attr:`~newton.Model.shape_material_mu_rolling`. The decision fixes the dense
    sweep's row metadata width; later edits change the coefficients but cannot enable the rows. Raises
    :class:`NotImplementedError` when the rows are requested under options they do not support.
    """
    if not enabled or not model.shape_count or not model.articulation_count:
        return False
    if not free_rigid_angular_rows_supported(solver):
        raise NotImplementedError(
            "articulated_rolling_friction requires CUDA, row_schedule='interleaved', friction_mode='fixed_normal' "
            "and no contact compliance"
        )
    modes = model.shape_material_friction_mode
    if modes is None:
        return False
    rolling = ((modes.numpy() & FRICTION_ROLLING_BIT) != 0) & (model.shape_material_mu_rolling.numpy() > 0.0)
    if not np.any(rolling):
        return False
    starts = model.articulation_start.numpy()
    joint_types = model.joint_type.numpy()
    joint_child = model.joint_child.numpy()
    articulated = np.zeros(max(model.body_count, 1), dtype=bool)
    for art in range(model.articulation_count):
        joints = np.arange(starts[art], starts[art + 1])
        free_body = joints.size == 1 and joint_types[joints[0]] == int(JointType.FREE)
        if not free_body:
            articulated[joint_child[joints]] = True
    bodies = model.shape_body.numpy()
    return bool(np.any(rolling & (bodies >= 0) & articulated[np.maximum(bodies, 0)]))


def enable_articulated_rolling_rows(solver, model) -> None:
    """After the free-body angular rows are configured: articulated rolling shares their row machinery, so it turns
    it on (free-body pairs keep only what their own friction modes enable)."""
    if not solver._articulated_rolling or solver._free_rigid_angular_rows:
        return
    solver._free_rigid_angular_rows = True
    solver._free_rigid_route_body = wp.array(
        _free_rigid_route_body_mask(solver, model), dtype=wp.int32, device=model.device
    )
    solver._free_rigid_excluded_pairs = wp.array(
        model.shape_collision_filter_pairs_array(), dtype=wp.vec2i, device=model.device
    )


def refresh_free_rigid_angular_friction(solver) -> None:
    """Write each shape's scaled torsional and rolling coefficients [m] to the rows' device buffers; capturable."""
    if not solver._free_rigid_angular_rows:
        return
    model = solver.model
    modes = model.shape_material_friction_mode
    torsional_override, rolling_override = solver._free_rigid_override_values
    wp.launch(
        clamp_free_rigid_angular_coefficients,
        dim=model.shape_count,
        inputs=[
            model.shape_material_mu_torsional,
            model.shape_material_mu_rolling,
            solver._contact_friction_scale,
            int(torsional_override >= 0.0),
            int(rolling_override >= 0.0),
            modes,
            solver._free_rigid_route_body,
            solver._body_has_response_dofs,
            model.body_world,
            model.body_flags,
            model.shape_flags,
            model.shape_body,
            model.shape_collision_group,
            model.shape_world_start,
            solver._free_rigid_excluded_pairs,
            solver._angular_status,
        ],
        outputs=[solver._free_rigid_mu_torsional, solver._free_rigid_mu_rolling],
        device=model.device,
    )
    if solver._articulated_rolling:
        wp.launch(
            articulated_rolling_coefficients,
            dim=model.shape_count,
            inputs=[modes, model.shape_material_mu_rolling, solver._contact_friction_scale],
            outputs=[solver._articulated_mu_rolling],
            device=model.device,
        )
    if solver._free_rigid_override_modes is None:
        return
    modes = model.shape_material_friction_mode
    torsional, rolling = solver._free_rigid_override_values
    wp.launch(
        override_free_rigid_angular_coefficients,
        dim=model.shape_count,
        inputs=[
            modes if modes is not None else solver._free_rigid_override_modes,
            int(modes is not None),
            torsional,
            rolling,
        ],
        outputs=[solver._free_rigid_mu_torsional, solver._free_rigid_mu_rolling, solver._free_rigid_override_modes],
        device=model.device,
    )


def validate_free_rigid_angular_friction(solver) -> None:
    """Reject an edited mode outside :class:`~newton.ShapeFrictionMode` on an eager notification."""
    if solver._free_rigid_angular_rows and solver.model.shape_material_friction_mode is not None:
        model = solver.model
        values = model.shape_material_friction_mode.numpy()
        _check_mode_values(values)


def _step_contact_count(solver, contacts):
    fn = getattr(solver, "_vmm_step_contact_count", None)
    return fn(contacts) if fn is not None else contacts.rigid_contact_count


def launch_free_rigid_angular_friction_rows(solver, state_aug, contacts, threads: int) -> None:
    """Write the rolling and spin rows that follow each free-body contact's sliding pair."""
    wp.launch(
        build_mf_angular_friction_rows,
        dim=threads,
        inputs=[
            _step_contact_count(solver, contacts),
            threads,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._articulation_response_dof_count,
            solver.model.shape_body,
            state_aug._body_v_s,
            solver._prescribed_articulation,
            int(solver._has_prescribed_response),
            free_rigid_friction_modes(solver),
            solver._free_rigid_mu_torsional,
            solver._free_rigid_mu_rolling,
        ],
        outputs=[
            solver._mf_body_a,
            solver._mf_body_b,
            solver._mf_J_a,
            solver._mf_J_b,
            solver._mf_row_type,
            solver._mf_row_parent,
            solver._mf_row_mu,
            solver._mf_phi,
            solver._mf_target_velocity,
            solver._mf_row_rebound_velocity,
        ],
        device=solver.model.device,
    )


def launch_propagation_free_rigid_angular_friction_rows(solver, state_aug, contacts, threads: int) -> None:
    """Write the rolling and spin rows that follow each free-body propagation contact's sliding pair."""
    wp.launch(
        build_propagation_free_rigid_angular_rows,
        dim=threads,
        inputs=[
            _step_contact_count(solver, contacts),
            threads,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            solver._contact_art_a,
            solver._contact_art_b,
            solver._articulation_response_dof_count,
            solver._is_free_rigid,
            solver.model.shape_body,
            state_aug._body_v_s,
            solver._prescribed_articulation,
            free_rigid_friction_modes(solver),
            solver._free_rigid_mu_torsional,
            solver._free_rigid_mu_rolling,
            solver._articulated_mu_rolling,
        ],
        outputs=[
            solver._propagation_body_a,
            solver._propagation_body_b,
            solver._propagation_J_a,
            solver._propagation_J_b,
            solver._propagation_row_type,
            solver._propagation_row_parent,
            solver._propagation_row_mu,
            solver._propagation_phi,
            solver._propagation_target_velocity,
            solver._propagation_row_rebound_velocity,
        ],
        device=solver.model.device,
    )


def accumulate_free_rigid_angular_wrenches(
    solver, contacts, rigid_contact_max: int, inv_dt: float, wrench, side_wrench=None
) -> None:
    """Add the solved rolling and spin torques of free-body contacts to the ``BODY_PARENT_F`` contact wrenches."""
    wp.launch(
        accumulate_free_rigid_angular_wrenches_from_impulses,
        dim=rigid_contact_max,
        inputs=[
            _step_contact_count(solver, contacts),
            rigid_contact_max,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver.model.shape_body,
            solver._mf_constraint_count,
            solver._mf_row_type,
            solver._mf_impulses,
            solver._propagation_constraint_count,
            # Contacts take path 2 only under an active propagation response, which allocates its row types.
            solver._propagation_row_type if solver._propagation_active else solver._mf_row_type,
            solver._propagation_impulses,
            solver._constraint_count,
            solver._row_type,
            solver._impulses,
            inv_dt,
        ],
        outputs=[wrench, side_wrench],
        device=solver.model.device,
    )


def report_free_rigid_angular_contact_torques(solver, contacts, inv_dt: float, contact_f) -> None:
    """Write the solved rolling and spin torques of free-body contacts into the torque part of ``CONTACT_F``."""
    wp.launch(
        add_free_rigid_angular_torques_to_contact_f,
        dim=contact_f.shape[0],
        inputs=[
            _step_contact_count(solver, contacts),
            contacts.rigid_contact_max,
            solver._contact_world,
            solver._contact_slot,
            solver._contact_path,
            solver._contact_slots_needed,
            contacts.rigid_contact_normal,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            solver.model.shape_body,
            solver._mf_constraint_count,
            solver._mf_row_type,
            solver._mf_impulses,
            solver._propagation_constraint_count,
            # Contacts take path 2 only under an active propagation response, which allocates its row types.
            solver._propagation_row_type if solver._propagation_active else solver._mf_row_type,
            solver._propagation_impulses,
            solver._constraint_count,
            solver._row_type,
            solver._impulses,
            inv_dt,
        ],
        outputs=[contact_f],
        device=solver.model.device,
    )


def free_rigid_angular_friction_gs_sources() -> tuple[str, str, str]:
    """Return the fused GS sweep's angular-row skip, bound and projection sources.

    The rolling pair is solved as one disk block at its first row, as the sliding pair is; the spin row is a box.
    Both take their bound from the coefficient times the pooled normal load at each visit.
    """
    rolling = int(PGS_CONSTRAINT_TYPE_CONTACT_ROLLING)
    spin = int(PGS_CONSTRAINT_TYPE_CONTACT_SPIN)
    angular = f"(mf_rt == {rolling} || mf_rt == {spin})"
    skip = f"""
            if ({angular} && global_iter < friction_start_iteration) {{
                s_lam_mf[i] = 0.0f;
                __syncwarp();
                continue;
            }}
            // The rolling pair is solved at its first row, three after the normal.
            if (mf_rt == {rolling} && i != mf_par + 3) continue;"""
    radius = f"""
            float angular_radius = 0.0f;
            if ({angular}) {{
                // The contact's sliding pair, visited just before in this sweep, pooled the same normals.
                float lambda_n = angular_load;
                if (mf_par != angular_load_parent) {{
                    lambda_n = s_lam_mf[mf_par];
                    for (int patch_row = (mf_meta.data[off_meta + mf_par * 4 + 3] >> {MF_META_ROW_TYPE_BITS});
                         patch_row >= 0 && patch_row != mf_par;
                         patch_row = (mf_meta.data[off_meta + patch_row * 4 + 3] >> {MF_META_ROW_TYPE_BITS}))
                        lambda_n += s_lam_mf[patch_row];
                }}
                angular_radius = fmaxf(mf_row_mu.data[off_mf + i] * lambda_n, 0.0f);
                // A zero bound with no carried impulse cannot change the velocity.
                if (angular_radius == 0.0f && s_lam_mf[i] == 0.0f && (mf_rt != {rolling} || s_lam_mf[i + 1] == 0.0f))
                    continue;
            }}"""
    update = f""" else if (mf_rt == {spin}) {{
                new_impulse = fminf(fmaxf(new_impulse, -angular_radius), angular_radius);
            }} else if (mf_rt == {rolling}) {{
                int sib = i + 1;
                long long sib_mf6 = mf6_base + (long long)sib * mf6_row_stride;
                float2 pair = make_float2(0.0f, 0.0f);
                if (angular_radius > 0.0f) {{
                    float sibling_residual = 0.0f;
                    float cross = 0.0f;
                    if (lane < 6 && dof_a >= 0) {{
                        sibling_residual = mf_J_a.data[sib_mf6 + lane] * s_v[dof_a + lane];
                        cross = cur_Ja * mf_MiJt_a.data[sib_mf6 + lane];
                    }}
                    if (lane >= 6 && lane < 12 && dof_b >= 0) {{
                        sibling_residual = mf_J_b.data[sib_mf6 + lane - 6] * s_v[dof_b + lane - 6];
                        cross = cur_Jb * mf_MiJt_b.data[sib_mf6 + lane - 6];
                    }}
                    sibling_residual = warp_sum(sibling_residual) + __int_as_float(mf_meta.data[off_meta + sib * 4 + 2]);
                    cross = warp_sum(cross);
                    float inv_sib = __int_as_float(mf_meta.data[off_meta + sib * 4 + 1]);
                    pair = friction_pair_candidate(mf_diag > 0.0f ? 1.0f / mf_diag : 0.0f, cross,
                        inv_sib > 0.0f ? 1.0f / inv_sib : 0.0f, residual, sibling_residual, old_impulse,
                        s_lam_mf[sib], angular_radius, omega);
                }}
                float mag = sqrtf(pair.x * pair.x + pair.y * pair.y);
                float scale = mag > angular_radius ? angular_radius / mag : 1.0f;
                new_impulse = pair.x * scale;
                float sib_delta = pair.y * scale - s_lam_mf[sib];
                __syncwarp();
                s_lam_mf[sib] = pair.y * scale;
                if (sib_delta != 0.0f) {{
                    iteration_changed = 1;
                    if (lane < 6 && dof_a >= 0) s_v[dof_a + lane] += mf_MiJt_a.data[sib_mf6 + lane] * sib_delta;
                    if (lane >= 6 && lane < 12 && dof_b >= 0)
                        s_v[dof_b + lane - 6] += mf_MiJt_b.data[sib_mf6 + lane - 6] * sib_delta;
                }}
            }}"""
    return skip, radius, update


def _free_rigid_route_body_mask(solver, model) -> np.ndarray:
    """Return a per-body flag of the bodies whose contacts can take the free-body route, as the allocator decides.

    A contact takes that route when each side is a free rigid body or has no response DOFs.
    """
    route = np.zeros(max(model.body_count, 1), dtype=np.int32)
    if model.body_count:
        body_art = solver._body_to_articulation.numpy()[: model.body_count]
        response = solver._articulation_response_dof_count.numpy()
        free = solver._is_free_rigid.numpy()
        safe = np.maximum(body_art, 0)
        route[: model.body_count] = (body_art < 0) | (response[safe] == 0) | (free[safe] != 0)
    return route


def _present_shapes(model) -> np.ndarray:
    """Return a per-shape flag of the shapes that can collide with shapes: an empty body-variant row cannot."""
    if not model._has_variant_rows:
        return np.ones(model.shape_count, dtype=bool)
    return (model.shape_flags.numpy() & _COLLIDE_FLAGS != 0) | ~model._shape_variant_row.numpy()


def _check_mode_values(values: np.ndarray) -> None:
    """Reject a friction mode outside :class:`~newton.ShapeFrictionMode`."""
    invalid = np.setdiff1d(values, [int(mode) for mode in ShapeFrictionMode])
    if invalid.size:
        raise ValueError(f"shape_material_friction_mode must be a ShapeFrictionMode value, got {int(invalid[0])}")


def _has_unsupplied_pair(
    model,
    requested: np.ndarray,
    on_route: np.ndarray,
    radius: np.ndarray,
    geometry: np.ndarray,
    rows_enabled: bool,
    present: np.ndarray | None,
    routed_only: bool = False,
    hydroelastic: np.ndarray | None = None,
) -> bool:
    """Whether a candidate pair has a request that neither the free-body rows nor a torsion radius supply.

    A radius supplies a pair off the free-body route whose shapes both have supported torsion ``geometry``, or are
    both ``hydroelastic``. Only ``present`` shapes count (all for ``None``); ``routed_only`` counts only pairs on the
    free-body route.
    """
    if hydroelastic is None:
        hydroelastic = np.zeros_like(requested)
    if present is not None:
        requested = requested & present
    if not np.any(requested):
        return False
    # Category bits per shape: requested, on route, has a torsion radius, supported torsion geometry, hydroelastic.
    categories = (requested * 1 + on_route * 2 + radius * 4 + geometry * 8 + hydroelastic * 16).astype(np.int32)
    a, b = np.divmod(np.arange(1024), 32)
    patch = (((a | b) & 4) != 0) & (((a & b) & 24) != 0)
    # Patch torsion skips free-body pairs, which only the rows supply, so a radius supplies the others.
    routed = ((a & b) & 2) != 0
    unsupplied = (((a | b) & 1) != 0) & np.where(routed, not rows_enabled, ~patch & (not routed_only))
    if not np.any(unsupplied):
        return False
    weights = unsupplied.astype(np.int64).reshape(32, 32)
    authored, pairs = _shape_contact_pair_override(model)
    if not authored:
        topology = _shape_contact_pair_topology(model)
        return bool(topology.count_pairs(present, categories=categories, weights=weights).any())
    if pairs is None:
        return False
    pairs = pairs.numpy().reshape((-1, 2))
    if present is not None:
        pairs = pairs[present[pairs[:, 0]] & present[pairs[:, 1]]]
    return bool(np.any(weights[categories[pairs[:, 0]], categories[pairs[:, 1]]]))
