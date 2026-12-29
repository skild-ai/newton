# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Loop-closure (connect) rows of the differentiable step, built on the tape.

The default step builds a closure's rows with ancestor walks (:func:`populate_connect_J_for_size`) and then turns
each row group into the eigenbasis of its Gram matrix in place (:func:`rebasis_connect_rows_for_size`). Warp cannot
differentiate these kernels as written: a ``while`` walk replays no iteration in the adjoint, locals carried through a
dynamic loop and element writes into local matrices get wrong adjoints, and the rebasis overwrites its own inputs.
This module builds the same rows from four launches with none of these patterns:

1. :func:`closure_geometry` (taped): per closure, the anchors' lever arms, the raw position errors and target
   velocities, and the rotation rows' directions.
2. :func:`closure_raw_jacobian` (taped): one thread per (closure, row, DOF) entry of the raw rows, from the
   body-to-DOF chain table in place of the ancestor walk.
3. :func:`closure_row_basis` (off the tape): each row group's rotation ``E`` and which rows are live, with the same
   arithmetic as :func:`rebasis_connect_rows_for_size` (``closure_row_basis="eig"``) or the identity
   (``closure_row_basis="world"``).
4. :func:`closure_rows_for_size` (taped): the rows ``E x`` normalized by their norms, the errors and targets turned
   and normalized the same way, and each closure's errors saturated at ``CONNECT_PHI_MAX``.

The rotation ``E`` and the live set are constant in the derivative (stop-gradient), as contact normals are. A
rotation inside a row group does not change the constraint set, so the converged solve does not depend on it; the
normalization, the errors and the saturation are differentiated.

Positions come from the step's world poses relative to the articulation's root COM. The default takes them from
root-relative poses (:func:`eval_body_relative_poses`), so far from the world origin the two round differently.
"""

from __future__ import annotations

import warp as wp

from ...sim.enums import JointType
from .kernels import (
    CONNECT_PHI_MAX,
    PGS_CONSTRAINT_TYPE_CONNECT,
    WARP_DETERMINISM_OFF,
    _closure_dof_point_velocity,
    _connect_rotation_rows,
    _sym3_eig_rows,
)

wp.set_module_options({"max_unroll": 32, **WARP_DETERMINISM_OFF})


@wp.func
def _chain_has_free_dof(
    body: int,
    dof_start: int,
    n_dofs: int,
    body_dof_chain: wp.array2d[int],
    kinematic_dof_mask: wp.array[int],
) -> int:
    """Return 1 when a DOF of the body's tree chain is not kinematic (``_walk_has_free_dof`` without the walk)."""
    found = int(0)
    if body >= 0:
        for d in range(n_dofs):
            if body_dof_chain[body, d] != 0 and kinematic_dof_mask[dof_start + d] == 0:
                found = 1
    return found


@wp.kernel
def closure_geometry(
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_joint: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_rows: wp.array[int],
    connect_parent_prescribed: wp.array[int],
    closure_dof_start: wp.array[int],
    closure_dofs: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    body_dof_chain: wp.array2d[int],
    kinematic_dof_mask: wp.array[int],
    # outputs
    at_midpoint: wp.array[int],
    lever: wp.array2d[wp.vec3],
    phi_raw: wp.array2d[float],
    target_raw: wp.array2d[float],
    dir_raw: wp.array2d[wp.vec3],
):
    """Per closure: lever arms, raw errors and targets, and row directions, as :func:`populate_connect_J_for_size`.

    The point rows run along the world axes with ``phi = p_A - p_B``; the rotation rows (two for REVOLUTE, three for
    FIXED) take their directions and errors from :func:`_connect_rotation_rows`. Both arms are measured from the
    articulation's root COM (``articulation_origin``). When both bodies' chains have a DOF that is not kinematic,
    both arms take the anchors' midpoint. A prescribed parent's anchor velocity enters the targets.
    """
    k = wp.tid()
    if connect_slot[k] < 0:
        return
    art = connect_art[k]
    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    prescribed = connect_parent_prescribed[k] != 0
    joint = connect_joint[k]
    anchor_p = wp.transform_get_translation(joint_X_p[joint])
    point_a = anchor_p
    if body_p >= 0:
        point_a = wp.transform_point(body_q[body_p], anchor_p)
    point_b = wp.transform_point(body_q[body_c], wp.transform_get_translation(joint_X_c[joint]))
    origin = articulation_origin[art]
    rel_a = point_a - origin
    rel_b = point_b - origin
    delta = point_a - point_b
    dof_start = closure_dof_start[k]
    n_dofs = closure_dofs[k]
    mid = int(0)
    if not prescribed:
        free_p = _chain_has_free_dof(body_p, dof_start, n_dofs, body_dof_chain, kinematic_dof_mask)
        free_c = _chain_has_free_dof(body_c, dof_start, n_dofs, body_dof_chain, kinematic_dof_mask)
        if free_p != 0 and free_c != 0:
            mid = 1
    if mid != 0:
        rel_a = rel_a - 0.5 * delta
        rel_b = rel_a
    v_a = wp.vec3(0.0)
    omega_a = wp.vec3(0.0)
    if prescribed and body_p >= 0:
        twist = body_qd[body_p]
        arm = wp.quat_rotate(wp.transform_get_rotation(body_q[body_p]), anchor_p - body_com[body_p])
        v_a = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), arm)
        omega_a = wp.spatial_bottom(twist)
    at_midpoint[k] = mid
    lever[k, 0] = rel_a
    lever[k, 1] = rel_b
    phi_raw[k, 0] = delta[0]
    phi_raw[k, 1] = delta[1]
    phi_raw[k, 2] = delta[2]
    target_raw[k, 0] = wp.where(prescribed, -v_a[0], 0.0)
    target_raw[k, 1] = wp.where(prescribed, -v_a[1], 0.0)
    target_raw[k, 2] = wp.where(prescribed, -v_a[2], 0.0)
    dir_raw[k, 0] = wp.vec3(1.0, 0.0, 0.0)
    dir_raw[k, 1] = wp.vec3(0.0, 1.0, 0.0)
    dir_raw[k, 2] = wp.vec3(0.0, 0.0, 1.0)
    if connect_rows[k] > 3:
        dirs, phis = _connect_rotation_rows(
            connect_rows[k], body_p, body_c, joint, joint_axis, joint_qd_start, joint_X_p, joint_X_c, body_q
        )
        for i in range(3):
            e = dirs[i]
            dir_raw[k, 3 + i] = e
            phi_raw[k, 3 + i] = phis[i]
            target_raw[k, 3 + i] = wp.where(prescribed, -wp.dot(e, omega_a), 0.0)


@wp.kernel
def closure_raw_jacobian(
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_body_p: wp.array[int],
    connect_body_c: wp.array[int],
    connect_rows: wp.array[int],
    connect_parent_prescribed: wp.array[int],
    closure_dof_start: wp.array[int],
    closure_dofs: wp.array[int],
    dof_joint: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    articulation_origin: wp.array[wp.vec3],
    body_dof_chain: wp.array2d[int],
    lever: wp.array2d[wp.vec3],
    dir_raw: wp.array2d[wp.vec3],
    # outputs
    J_raw: wp.array3d[float],
):
    """One raw row entry: the parent chain's DOF term minus the child chain's, as the default's two walks add them.

    A point row takes ``e . v`` with ``v`` the velocity of the body's arm point from the DOF (about the joint's
    pivot for a rotation DOF), a rotation row ``e . omega``. A prescribed parent contributes no DOFs.
    """
    k, r, d = wp.tid()
    if connect_slot[k] < 0 or r >= connect_rows[k] or d >= closure_dofs[k]:
        return
    body_p = connect_body_p[k]
    body_c = connect_body_c[k]
    on_p = int(0)
    if connect_parent_prescribed[k] == 0 and body_p >= 0:
        on_p = body_dof_chain[body_p, d]
    on_c = body_dof_chain[body_c, d]
    value = float(0.0)
    if on_p != 0 or on_c != 0:
        dof = closure_dof_start[k] + d
        joint = dof_joint[dof]
        S = joint_S_s[dof]
        if r < 3:
            e = wp.vec3(wp.where(r == 0, 1.0, 0.0), wp.where(r == 1, 1.0, 0.0), wp.where(r == 2, 1.0, 0.0))
            jtype = joint_type[joint]
            child = joint_child[joint]
            origin = articulation_origin[connect_art[k]]
            # The point a rotation DOF turns about: the joint frame after the joint's own translation, or the
            # child COM for FREE and DISTANCE joints (``_closure_dof_pivot``).
            pivot = wp.transform_get_translation(body_q[child] * joint_X_c[joint]) - origin
            if jtype == JointType.FREE or jtype == JointType.DISTANCE:
                pivot = wp.transform_point(body_q[child], body_com[child]) - origin
            if on_p != 0:
                value = value + wp.dot(e, _closure_dof_point_velocity(S, jtype, pivot, lever[k, 0]))
            if on_c != 0:
                value = value - wp.dot(e, _closure_dof_point_velocity(S, jtype, pivot, lever[k, 1]))
        else:
            e = dir_raw[k, r]
            ang = wp.vec3(S[3], S[4], S[5])
            if on_p != 0:
                value = value + wp.dot(e, ang)
            if on_c != 0:
                value = value - wp.dot(e, ang)
    J_raw[k, r, d] = value


@wp.kernel(enable_backward=False)
def closure_row_basis(
    connect_slot: wp.array[int],
    connect_rows: wp.array[int],
    closure_dof_start: wp.array[int],
    closure_dofs: wp.array[int],
    kinematic_dof_mask: wp.array[int],
    J_raw: wp.array3d[float],
    eig: int,
    rel_tol: float,
    # outputs
    basis: wp.array2d[wp.mat33],
    live: wp.array2d[int],
):
    """Each row group's rotation and live rows, with the arithmetic of :func:`rebasis_connect_rows_for_size`.

    ``basis[k, 0]`` turns the three point rows, ``basis[k, 1]`` a FIXED closure's three rotation rows or a REVOLUTE
    closure's two hinge rows (its third row zero). Without ``eig`` both are the identity and a row is live when its
    squared norm exceeds ``1e-8`` (``_finish_connect_row``). The raw rows are zero off the closure's support and on
    the DOFs both walks share at the midpoint, so sums over every DOF equal the default's sums over the support.
    """
    k = wp.tid()
    if connect_slot[k] < 0:
        return
    rows = connect_rows[k]
    n_dofs = closure_dofs[k]
    dof_start = closure_dof_start[k]
    if eig == 0:
        basis[k, 0] = wp.identity(n=3, dtype=float)
        basis[k, 1] = wp.identity(n=3, dtype=float)
        for i in range(6):
            row_sq = float(0.0)
            for d in range(n_dofs):
                row_sq += J_raw[k, i, d] * J_raw[k, i, d]
            live[k, i] = int(i < rows and row_sq > 1.0e-8)
        return
    n_groups = 1
    if rows == 6:
        n_groups = 2
    for grp in range(n_groups):
        b0 = 3 * grp
        G = wp.mat33(0.0)
        for d in range(n_dofs):
            if kinematic_dof_mask[dof_start + d] == 0:
                x = wp.vec3(J_raw[k, b0, d], J_raw[k, b0 + 1, d], J_raw[k, b0 + 2, d])
                G += wp.outer(x, x)
        E = _sym3_eig_rows(G)
        e0 = wp.vec3(E[0, 0], E[0, 1], E[0, 2])
        e1 = wp.vec3(E[1, 0], E[1, 1], E[1, 2])
        e2 = wp.vec3(E[2, 0], E[2, 1], E[2, 2])
        a_free = wp.vec3(0.0)
        for d in range(n_dofs):
            if kinematic_dof_mask[dof_start + d] == 0:
                x = wp.vec3(J_raw[k, b0, d], J_raw[k, b0 + 1, d], J_raw[k, b0 + 2, d])
                y1 = wp.dot(e1, x)
                y2 = wp.dot(e2, x)
                a_free += wp.vec3(y1 * y1, y2 * y2, y1 * y2)
        th2 = 0.5 * wp.atan2(2.0 * a_free[2], a_free[0] - a_free[1])
        c2 = wp.cos(th2)
        s2 = wp.sin(th2)
        E = wp.matrix_from_rows(e0, c2 * e1 + s2 * e2, -s2 * e1 + c2 * e2)
        nsq = wp.vec3(0.0)
        nsq_free = wp.vec3(0.0)
        for d in range(n_dofs):
            x = E * wp.vec3(J_raw[k, b0, d], J_raw[k, b0 + 1, d], J_raw[k, b0 + 2, d])
            sq = wp.cw_mul(x, x)
            nsq += sq
            if kinematic_dof_mask[dof_start + d] == 0:
                nsq_free += sq
        floor_free = rel_tol * rel_tol * wp.max(nsq_free[0], wp.max(nsq_free[1], nsq_free[2]))
        for i in range(3):
            live[k, b0 + i] = int(nsq[i] > 1.0e-8 and nsq_free[i] > floor_free)
        basis[k, grp] = E
    if rows == 3:
        basis[k, 1] = wp.mat33(0.0)
        for i in range(3, 6):
            live[k, i] = 0
    if rows == 5:
        g00 = float(0.0)
        g11 = float(0.0)
        g01 = float(0.0)
        for d in range(n_dofs):
            if kinematic_dof_mask[dof_start + d] == 0:
                r3 = J_raw[k, 3, d]
                r4 = J_raw[k, 4, d]
                g00 += r3 * r3
                g11 += r4 * r4
                g01 += r3 * r4
        th1 = 0.5 * wp.atan2(2.0 * g01, g00 - g11)
        c1 = wp.cos(th1)
        s1 = wp.sin(th1)
        h_free = wp.vec3(0.0)
        for d in range(n_dofs):
            if kinematic_dof_mask[dof_start + d] == 0:
                r3 = J_raw[k, 3, d]
                r4 = J_raw[k, 4, d]
                x3 = c1 * r3 + s1 * r4
                x4 = -s1 * r3 + c1 * r4
                h_free += wp.vec3(x3 * x3, x4 * x4, x3 * x4)
        th2 = 0.5 * wp.atan2(2.0 * h_free[2], h_free[0] - h_free[1])
        th = th1 + th2
        c = wp.cos(th)
        sn = wp.sin(th)
        msq = wp.vec2(0.0)
        msq_free = wp.vec2(0.0)
        for d in range(n_dofs):
            r3 = J_raw[k, 3, d]
            r4 = J_raw[k, 4, d]
            y3 = c * r3 + sn * r4
            y4 = -sn * r3 + c * r4
            hsq = wp.vec2(y3 * y3, y4 * y4)
            msq += hsq
            if kinematic_dof_mask[dof_start + d] == 0:
                msq_free += hsq
        floor_free = rel_tol * rel_tol * wp.max(msq_free[0], msq_free[1])
        basis[k, 1] = wp.mat33(c, sn, 0.0, -sn, c, 0.0, 0.0, 0.0, 0.0)
        live[k, 3] = int(msq[0] > 1.0e-8 and msq_free[0] > floor_free)
        live[k, 4] = int(msq[1] > 1.0e-8 and msq_free[1] > floor_free)
        live[k, 5] = 0


@wp.func
def _turned(E: wp.mat33, i: int, v: wp.vec3) -> float:
    """Row ``i`` of ``E v``, where a zero weight drops its component of ``v`` (``_rotate_rows``)."""
    w = wp.vec3(E[i, 0], E[i, 1], E[i, 2])
    x = wp.vec3(wp.where(w[0] != 0.0, v[0], 0.0), wp.where(w[1] != 0.0, v[1], 0.0), wp.where(w[2] != 0.0, v[2], 0.0))
    return wp.dot(w, x)


@wp.kernel
def closure_rows_for_size(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    art_group_idx: wp.array[int],
    n_dofs: int,
    connect_slot: wp.array[int],
    connect_art: wp.array[int],
    connect_rows: wp.array[int],
    J_raw: wp.array3d[float],
    phi_raw: wp.array2d[float],
    target_raw: wp.array2d[float],
    basis: wp.array2d[wp.mat33],
    live: wp.array2d[int],
    # scratch, zeroed before the launch
    norm_sq: wp.array2d[float],
    # outputs
    inv_norm: wp.array2d[float],
    phi_scaled: wp.array2d[float],
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
):
    """Write one size group's closure rows: ``E x`` over its norm, the turned errors and targets over the same norm.

    The errors of a closure are then scaled together so the largest finite one is at most ``CONNECT_PHI_MAX``
    (:func:`saturate_connect_phi`). Inert rows get zero rows, errors and targets. The norms and normalized errors
    are kept in arrays so each sum's adjoint reaches every term.
    """
    k = wp.tid()
    art = connect_art[k]
    group_idx = art_group_idx[art]
    if group_idx < 0 or group_idx >= group_to_art.shape[0]:
        return
    if group_to_art[group_idx] != art:
        return
    base_slot = connect_slot[k]
    if base_slot < 0:
        return
    world = art_to_world[art]
    rows = connect_rows[k]
    E0 = basis[k, 0]
    E1 = basis[k, 1]
    for d in range(n_dofs):
        y0 = E0 * wp.vec3(J_raw[k, 0, d], J_raw[k, 1, d], J_raw[k, 2, d])
        y1 = E1 * wp.vec3(J_raw[k, 3, d], J_raw[k, 4, d], J_raw[k, 5, d])
        for i in range(3):
            norm_sq[k, i] += y0[i] * y0[i]
            norm_sq[k, 3 + i] += y1[i] * y1[i]
    p0 = wp.vec3(phi_raw[k, 0], phi_raw[k, 1], phi_raw[k, 2])
    p1 = wp.vec3(phi_raw[k, 3], phi_raw[k, 4], phi_raw[k, 5])
    t0 = wp.vec3(target_raw[k, 0], target_raw[k, 1], target_raw[k, 2])
    t1 = wp.vec3(target_raw[k, 3], target_raw[k, 4], target_raw[k, 5])
    peak = float(0.0)
    for i in range(6):
        inv = float(0.0)
        if i < rows and live[k, i] != 0:
            inv = 1.0 / wp.sqrt(norm_sq[k, i])
        inv_norm[k, i] = inv
        p = float(0.0)
        t = float(0.0)
        if inv > 0.0:
            if i < 3:
                p = _turned(E0, i, p0) * inv
                t = _turned(E0, i, t0) * inv
            else:
                p = _turned(E1, i - 3, p1) * inv
                t = _turned(E1, i - 3, t1) * inv
        phi_scaled[k, i] = p
        if i < rows:
            a = wp.abs(p)
            if wp.isfinite(a) and a > peak:
                peak = a
            slot = base_slot + i
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_CONNECT
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_target_velocity[world, slot] = t
    for i in range(6):
        if i < rows:
            p = phi_scaled[k, i]
            if peak > CONNECT_PHI_MAX and wp.isfinite(p):
                p = p * (CONNECT_PHI_MAX / peak)
            world_phi[world, base_slot + i] = p
    # Names fresh to this loop: a name assigned before a dynamic loop and again inside it gets a wrong adjoint.
    for d in range(n_dofs):
        z0 = E0 * wp.vec3(J_raw[k, 0, d], J_raw[k, 1, d], J_raw[k, 2, d])
        z1 = E1 * wp.vec3(J_raw[k, 3, d], J_raw[k, 4, d], J_raw[k, 5, d])
        for i in range(3):
            if i < rows:
                w0 = inv_norm[k, i]
                J_group[group_idx, base_slot + i, d] = wp.where(w0 > 0.0, z0[i] * w0, 0.0)
            if 3 + i < rows:
                w1 = inv_norm[k, 3 + i]
                J_group[group_idx, base_slot + 3 + i, d] = wp.where(w1 > 0.0, z1[i] * w1, 0.0)
