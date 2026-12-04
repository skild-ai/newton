# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Atomic-free adjoints of the differentiable step's dense row kernels.

Each adjoint element is written by one thread that sums its terms in a fixed order, so the backward is
deterministic without Warp's recorded reductions, whose CUDA graph capture sizes its scratch for every thread's
record bound (articulations x rows^2 x DOFs for the Delassus build).
"""

from __future__ import annotations

import warp as wp

from .kernels import WARP_DETERMINISM_OFF

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def delassus_adjoint_jy(
    J: wp.array3d[float],
    Y: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    C_bar: wp.array3d[float],
    diag_bar: wp.array2d[float],
    # outputs, accumulated
    J_bar: wp.array3d[float],
    Y_bar: wp.array3d[float],
):
    """C = C_in + sum_g J_g Y_g^T, diag = diag_in + diag(J_g Y_g^T): the adjoint into one (group, row, DOF)."""
    g, i, k = wp.tid()
    if k >= n_dofs:
        return
    world = art_to_world[group_to_art[g]]
    m = row_count[world]
    if i >= m:
        return
    j_sum = diag_bar[world, i] * Y[g, i, k]
    y_sum = diag_bar[world, i] * J[g, i, k]
    for j in range(m):
        j_sum += C_bar[world, i, j] * Y[g, j, k]
        y_sum += C_bar[world, j, i] * J[g, j, k]
    J_bar[g, i, k] = J_bar[g, i, k] + j_sum
    Y_bar[g, i, k] = Y_bar[g, i, k] + y_sum


@wp.kernel
def chain_adjoint(
    row_count: wp.array[int],
    C_bar: wp.array3d[float],
    diag_bar: wp.array2d[float],
    # outputs, accumulated
    C_in_bar: wp.array3d[float],
    diag_in_bar: wp.array2d[float],
):
    """The previous size group's sums pass through unchanged."""
    world, i, j = wp.tid()
    m = row_count[world]
    if i >= m or j >= m:
        return
    C_in_bar[world, i, j] = C_in_bar[world, i, j] + C_bar[world, i, j]
    if i == j:
        diag_in_bar[world, i] = diag_in_bar[world, i] + diag_bar[world, i]


@wp.kernel
def rhs_adjoint_j(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_dof_start: wp.array[int],
    row_count: wp.array[int],
    v_hat: wp.array[float],
    n_dofs: int,
    rhs_bar: wp.array2d[float],
    # outputs, accumulated
    J_bar: wp.array3d[float],
):
    """rhs = rhs_in + J v_hat: the adjoint into one (group, row, DOF) of J."""
    g, c, d = wp.tid()
    if d >= n_dofs:
        return
    art = group_to_art[g]
    world = art_to_world[art]
    if c >= row_count[world]:
        return
    J_bar[g, c, d] = J_bar[g, c, d] + rhs_bar[world, c] * v_hat[art_dof_start[art] + d]


@wp.kernel
def rhs_adjoint_v(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_dof_start: wp.array[int],
    row_count: wp.array[int],
    J: wp.array3d[float],
    rhs_bar: wp.array2d[float],
    # outputs, accumulated
    v_hat_bar: wp.array[float],
):
    """rhs = rhs_in + J v_hat: the adjoint into one DOF of v_hat."""
    g, d = wp.tid()
    art = group_to_art[g]
    world = art_to_world[art]
    total = float(0.0)
    for c in range(row_count[world]):
        total += rhs_bar[world, c] * J[g, c, d]
    dof = art_dof_start[art] + d
    v_hat_bar[dof] = v_hat_bar[dof] + total


@wp.kernel
def pass_through_adjoint(row_count: wp.array[int], out_bar: wp.array2d[float], in_bar: wp.array2d[float]):
    world, c = wp.tid()
    if c < row_count[world]:
        in_bar[world, c] = in_bar[world, c] + out_bar[world, c]


@wp.kernel
def apply_impulses_adjoint_dof(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_dof_start: wp.array[int],
    row_count: wp.array[int],
    impulses: wp.array2d[float],
    v_out_bar: wp.array[float],
    n_dofs: int,
    # outputs, accumulated
    Y_bar: wp.array3d[float],
    v_hat_bar: wp.array[float],
):
    """v_out = v_hat + Y impulses: the adjoint into one DOF's v_hat and its column of Y."""
    g, d = wp.tid()
    art = group_to_art[g]
    world = art_to_world[art]
    dof = art_dof_start[art] + d
    bar = v_out_bar[dof]
    v_hat_bar[dof] = v_hat_bar[dof] + bar
    for c in range(row_count[world]):
        Y_bar[g, c, d] = Y_bar[g, c, d] + bar * impulses[world, c]


@wp.kernel
def apply_impulses_adjoint_rows(
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    group_to_art: wp.array[int],
    art_dof_start: wp.array[int],
    row_count: wp.array[int],
    Y: wp.array3d[float],
    v_out_bar: wp.array[float],
    n_dofs: int,
    # outputs, accumulated
    impulses_bar: wp.array2d[float],
):
    """v_out = v_hat + Y impulses: the adjoint into one row's impulse, the world's groups summed in order."""
    world, c = wp.tid()
    if c >= row_count[world]:
        return
    total = float(0.0)
    for e in range(world_group_start[world], world_group_start[world + 1]):
        g = world_groups[e]
        dof_start = art_dof_start[group_to_art[g]]
        for d in range(n_dofs):
            total += Y[g, c, d] * v_out_bar[dof_start + d]
    impulses_bar[world, c] = impulses_bar[world, c] + total


@wp.kernel
def hinv_jt_adjoint_rows(
    L: wp.array3d[float],
    Y: wp.array3d[float],
    Y_bar: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    n: int,
    # outputs
    U: wp.array3d[float],
    Wt: wp.array3d[float],
    Z: wp.array3d[float],
    J_bar: wp.array3d[float],
):
    """Y = L^-T L^-1 J per row: w = L^-1 Y_bar, u = L^-T w (= J_bar), z = L^T Y (the forward's middle iterate)."""
    g, row = wp.tid()
    if row >= row_count[art_to_world[group_to_art[g]]]:
        return
    for i in range(n):
        value = Y_bar[g, row, i]
        for k in range(i):
            value -= L[g, i, k] * Wt[g, row, k]
        diag = L[g, i, i]
        w = float(0.0)
        if diag != 0.0:
            w = value / diag
        Wt[g, row, i] = w
    for i_rev in range(n):
        i = n - 1 - i_rev
        value = Wt[g, row, i]
        for k in range(i + 1, n):
            value -= L[g, k, i] * U[g, row, k]
        diag = L[g, i, i]
        u = float(0.0)
        if diag != 0.0:
            u = value / diag
        U[g, row, i] = u
        J_bar[g, row, i] = J_bar[g, row, i] + u
    for i in range(n):
        z = float(0.0)
        for k in range(i, n):
            z += L[g, k, i] * Y[g, row, k]
        Z[g, row, i] = z


@wp.kernel
def hinv_jt_adjoint_factor(
    Y: wp.array3d[float],
    U: wp.array3d[float],
    Wt: wp.array3d[float],
    Z: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    # outputs, accumulated
    L_bar: wp.array3d[float],
):
    """L_bar = -sum_rows (u z^T + y w^T) on the lower triangle the solves read."""
    g, a, b = wp.tid()
    if b > a:
        return
    m = row_count[art_to_world[group_to_art[g]]]
    total = float(0.0)
    for r in range(m):
        total += U[g, r, a] * Z[g, r, b] + Y[g, r, a] * Wt[g, r, b]
    L_bar[g, a, b] = L_bar[g, a, b] - total
