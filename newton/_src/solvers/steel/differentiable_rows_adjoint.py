# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Atomic-free adjoints of the differentiable step's articulated and dense row kernels.

Each adjoint element is written by one thread that sums its terms in a fixed order, so the backward is
deterministic without Warp's recorded reductions, whose CUDA graph capture sizes its scratch for every thread's
record bound (articulations x rows^2 x DOFs for the Delassus build).
"""

from __future__ import annotations

import functools

import warp as wp

from ...sim.enums import JointType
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


def solve_capacity(n: int) -> int:
    """The local substitution vector's length for ``n`` DOFs: a power of two of at least 16."""
    return max(16, 1 << (n - 1).bit_length())


@functools.cache
def hinv_jt_kernel(capacity: int) -> wp.Kernel:
    """Y = H^-1 J^T per (articulation, row), for articulations of up to ``capacity`` DOFs.

    Each thread substitutes in a local vector, in the serial loop order of the articulation's own solve.
    """
    vec = wp.types.vector(capacity, wp.float32)

    def hinv_jt(
        L: wp.array3d[float],
        J: wp.array3d[float],
        group_to_art: wp.array[int],
        art_to_world: wp.array[int],
        row_count: wp.array[int],
        n: int,
        # outputs
        Y: wp.array3d[float],
    ):
        g, row = wp.tid()
        if row >= row_count[art_to_world[group_to_art[g]]]:
            return
        x = vec()
        for i in range(n):
            value = J[g, row, i]
            for k in range(i):
                value -= L[g, i, k] * x[k]
            diag = L[g, i, i]
            if diag != 0.0:
                x[i] = value / diag
            else:
                x[i] = 0.0
        for i_rev in range(n):
            i = n - 1 - i_rev
            value = x[i]
            for k in range(i + 1, n):
                value -= L[g, k, i] * x[k]
            diag = L[g, i, i]
            if diag != 0.0:
                x[i] = value / diag
            else:
                x[i] = 0.0
        for i in range(n):
            Y[g, row, i] = x[i]

    hinv_jt.__name__ = hinv_jt.__qualname__ = f"hinv_jt_{capacity}"
    return wp.kernel(enable_backward=False, module="unique", module_options=WARP_DETERMINISM_OFF)(hinv_jt)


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
    any_nz = int(0)
    for i in range(n):
        if Y_bar[g, row, i] != 0.0:
            any_nz = 1
    if any_nz == 0:
        for i in range(n):
            Wt[g, row, i] = 0.0
            U[g, row, i] = 0.0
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
        u_a = U[g, r, a]
        if u_a != 0.0:
            total += u_a * Z[g, r, b]
        w_b = Wt[g, r, b]
        if w_b != 0.0:
            total += Y[g, r, a] * w_b
    L_bar[g, a, b] = L_bar[g, a, b] - total


@wp.kernel
def project_tau_adjoint_dof(
    dof_joint: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_spring_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    body_fnet_s: wp.array[wp.spatial_vector],
    tau_bar: wp.array[float],
    # outputs, accumulated
    joint_f_bar: wp.array[float],
    joint_q_bar: wp.array[float],
    joint_qd_bar: wp.array[float],
    stiffness_bar: wp.array[float],
    rest_q_bar: wp.array[float],
    damping_bar: wp.array[float],
    joint_S_s_bar: wp.array[wp.spatial_vector],
):
    """tau = -S . f_net(child) + joint_f + passive terms: the adjoint into everything one DOF owns."""
    dof = wp.tid()
    t = tau_bar[dof]
    joint = dof_joint[dof]
    kind = joint_type[joint]
    joint_S_s_bar[dof] = joint_S_s_bar[dof] - t * body_fnet_s[joint_child[joint]]
    if joint_f_bar:
        joint_f_bar[dof] = joint_f_bar[dof] + t
    if kind == JointType.BALL:
        if joint_qd_bar:
            joint_qd_bar[dof] = joint_qd_bar[dof] - t * joint_damping[dof]
        if damping_bar:
            damping_bar[dof] = damping_bar[dof] - t * joint_qd[dof]
    elif kind == JointType.PRISMATIC or kind == JointType.REVOLUTE or kind == JointType.D6:
        coord = joint_q_start[joint] + dof - joint_qd_start[joint]
        k = joint_spring_stiffness[dof]
        if joint_q_bar:
            joint_q_bar[coord] = joint_q_bar[coord] - t * k
        if rest_q_bar:
            rest_q_bar[coord] = rest_q_bar[coord] + t * k
        if stiffness_bar:
            stiffness_bar[dof] = stiffness_bar[dof] + t * (joint_rest_q[coord] - joint_q[coord])
        if damping_bar:
            damping_bar[dof] = damping_bar[dof] - t * joint_qd[dof]
        if joint_qd_bar:
            joint_qd_bar[dof] = joint_qd_bar[dof] - t * joint_damping[dof]


@wp.kernel
def project_tau_adjoint_joint(
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    tau_bar: wp.array[float],
    # outputs, accumulated
    body_fnet_s_bar: wp.array[wp.spatial_vector],
):
    """The child's net wrench collects every DOF of its joint, in DOF order."""
    joint = wp.tid()
    start = joint_qd_start[joint]
    end = joint_qd_start[joint + 1]
    if end == start:
        return
    total = wp.spatial_vector()
    for dof in range(start, end):
        total -= tau_bar[dof] * joint_S_s[dof]
    child = joint_child[joint]
    body_fnet_s_bar[child] = body_fnet_s_bar[child] + total


@wp.kernel
def crba_adjoint_dof(
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    dof_start: wp.array[int],
    dof_entries: wp.array[int],
    crba_body: wp.array3d[int],
    crba_dofs: wp.array3d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    drive_K: wp.array[float],
    size: int,
    H_bar: wp.array3d[float],
    # outputs, accumulated
    joint_S_s_bar: wp.array[wp.spatial_vector],
    drive_K_bar: wp.array[float],
):
    """H_rc = S_a . I_c S_d (+ K on the diagonal): the adjoint into one DOF's motion subspace and drive stiffness,
    over the entries naming the DOF in order."""
    group, local = wp.tid()
    dof = articulation_dof_start[group_to_art[group]] + local
    key = group * size + local
    total = wp.spatial_vector()
    for e in range(dof_start[key], dof_start[key + 1]):
        flat = dof_entries[e]
        row = (flat // size) % size
        col = flat % size
        h = H_bar[group, row, col]
        if h == 0.0:
            continue
        a = crba_dofs[group, row, 2 * col]
        d = crba_dofs[group, row, 2 * col + 1]
        inertia = body_I_c[crba_body[group, row, col]]
        if a == dof:
            total += h * (inertia * joint_S_s[d])
        if d == dof:
            total += h * (wp.transpose(inertia) * joint_S_s[a])
    joint_S_s_bar[dof] = joint_S_s_bar[dof] + total
    # A zero diagonal (drive gains and damping at zero) takes the adjoint too: its derivative toward positive values.
    if drive_K_bar and drive_K[dof] >= 0.0:
        drive_K_bar[dof] = drive_K_bar[dof] + H_bar[group, local, local]


@wp.kernel
def crba_adjoint_body(
    body_start: wp.array[int],
    body_entries: wp.array[int],
    crba_dofs: wp.array3d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    size: int,
    H_bar: wp.array3d[float],
    # outputs, accumulated
    body_I_c_bar: wp.array[wp.spatial_matrix],
):
    """H_rc = S_a . I_c S_d: the adjoint into one body's composite inertia, over its entries in order."""
    body = wp.tid()
    start = body_start[body]
    end = body_start[body + 1]
    if end == start:
        return
    total = wp.spatial_matrix()
    for e in range(start, end):
        flat = body_entries[e]
        group = flat // (size * size)
        row = (flat // size) % size
        col = flat % size
        h = H_bar[group, row, col]
        if h != 0.0:
            total += h * wp.outer(
                joint_S_s[crba_dofs[group, row, 2 * col]], joint_S_s[crba_dofs[group, row, 2 * col + 1]]
            )
    body_I_c_bar[body] = body_I_c_bar[body] + total


@wp.kernel
def dense_solve_adjoint_rows(
    L: wp.array3d[float],
    tau: wp.array[float],
    qdd_bar: wp.array[float],
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n: int,
    # outputs
    Z: wp.array2d[float],
    X: wp.array2d[float],
    Wt: wp.array2d[float],
    U: wp.array2d[float],
    tau_bar: wp.array[float],
):
    """qdd = L^-T L^-1 tau per articulation: z = L^-1 tau, x = L^-T z, w = L^-1 qdd_bar, u = L^-T w (= tau_bar)."""
    g = wp.tid()
    start = articulation_dof_start[group_to_art[g]]
    for i in range(n):
        value = tau[start + i]
        bar = qdd_bar[start + i]
        for k in range(i):
            value -= L[g, i, k] * Z[g, k]
            bar -= L[g, i, k] * Wt[g, k]
        diag = L[g, i, i]
        z = float(0.0)
        w = float(0.0)
        if diag != 0.0:
            z = value / diag
            w = bar / diag
        Z[g, i] = z
        Wt[g, i] = w
    for i_rev in range(n):
        i = n - 1 - i_rev
        value = Z[g, i]
        bar = Wt[g, i]
        for k in range(i + 1, n):
            value -= L[g, k, i] * X[g, k]
            bar -= L[g, k, i] * U[g, k]
        diag = L[g, i, i]
        x = float(0.0)
        u = float(0.0)
        if diag != 0.0:
            x = value / diag
            u = bar / diag
        X[g, i] = x
        U[g, i] = u
        tau_bar[start + i] = tau_bar[start + i] + u


@wp.kernel
def dense_solve_adjoint_factor(
    Z: wp.array2d[float],
    X: wp.array2d[float],
    Wt: wp.array2d[float],
    U: wp.array2d[float],
    # outputs, accumulated
    L_bar: wp.array3d[float],
):
    """L_bar = -(u z^T + x w^T) on the lower triangle the solves read."""
    g, a, b = wp.tid()
    if b > a:
        return
    L_bar[g, a, b] = L_bar[g, a, b] - (U[g, a] * Z[g, b] + X[g, a] * Wt[g, b])


@wp.kernel
def composite_inertia(
    subtree_start: wp.array[int],
    subtree: wp.array[int],
    body_I_s: wp.array[wp.spatial_matrix],
    # outputs
    body_I_c: wp.array[wp.spatial_matrix],
):
    """compute_composite_inertia one body per thread: the sum of its subtree's spatial inertias."""
    body = wp.tid()
    start = subtree_start[body]
    end = subtree_start[body + 1]
    if end == start:
        return
    total = wp.spatial_matrix()
    for e in range(start, end):
        total += body_I_s[subtree[e]]
    body_I_c[body] = total


@wp.kernel
def composite_inertia_adjoint(
    ancestor_start: wp.array[int],
    ancestors: wp.array[int],
    body_I_c_bar: wp.array[wp.spatial_matrix],
    # outputs, accumulated
    body_I_s_bar: wp.array[wp.spatial_matrix],
):
    """Each body's spatial inertia enters its own and every ancestor's composite."""
    body = wp.tid()
    start = ancestor_start[body]
    end = ancestor_start[body + 1]
    if end == start:
        return
    total = wp.spatial_matrix()
    for e in range(start, end):
        total += body_I_c_bar[ancestors[e]]
    body_I_s_bar[body] = body_I_s_bar[body] + total


# A single 32-thread block stages one small system. Its two RHS columns
# are independent. Keep each dot product in exactly the serial kernel order.
@wp.func_native("""
#if defined(__CUDA_ARCH__)
    const int g = tid / 32;
    const int lane = tid % 32;
    const int start = starts.data[groups.data[g]];
    __shared__ float factor[48 * 48];
    __shared__ float lo[2][48], hi[2][48];
    for (int i = lane; i < n*n; i += 32)
        factor[i] = L.data[g*n*n + i];
    const int count = (grad.data != nullptr) ? 2 : 1;
    for (int i = lane; i < n; i += 32) {
        lo[0][i] = rhs.data[start+i];
        if (count == 2) lo[1][i] = grad.data[start+i];
    }
    __syncwarp();
    if (lane < count) {
        for (int i = 0; i < n; ++i) {
            float v = lo[lane][i];
            #pragma unroll 4
            for (int k = 0; k < i; ++k)
                v -= factor[i*n+k] * lo[lane][k];
            float d = factor[i*n+i];
            lo[lane][i] = d != 0.0f ? v / d : 0.0f;
        }
        for (int i = n-1; i >= 0; --i) {
            float v = lo[lane][i];
            #pragma unroll 4
            for (int k = i+1; k < n; ++k)
                v -= factor[k*n+i] * hi[lane][k];
            float d = factor[i*n+i];
            hi[lane][i] = d != 0.0f ? v / d : 0.0f;
        }
    }
    __syncwarp();
    for (int i = lane; i < n; i += 32) {
        if (count == 1) {
            out.data[start+i] = hi[0][i];
        } else {
            z.data[g*n+i] = lo[0][i];
            x.data[g*n+i] = hi[0][i];
            w.data[g*n+i] = lo[1][i];
            u.data[g*n+i] = hi[1][i];
            out.data[start+i] += hi[1][i];
        }
    }
#endif
""")
def _solve_small_native(
    tid: int,
    L: wp.array3d[float],
    groups: wp.array[int],
    starts: wp.array[int],
    n: int,
    rhs: wp.array[float],
    grad: wp.array[float],
    z: wp.array2d[float],
    x: wp.array2d[float],
    w: wp.array2d[float],
    u: wp.array2d[float],
    out: wp.array[float],
): ...


@wp.kernel
def solve_small(
    L: wp.array3d[float],
    rhs: wp.array[float],
    grad: wp.array[float],
    groups: wp.array[int],
    starts: wp.array[int],
    n: int,
    z: wp.array2d[float],
    x: wp.array2d[float],
    w: wp.array2d[float],
    u: wp.array2d[float],
    out: wp.array[float],
):
    _solve_small_native(wp.tid(), L, groups, starts, n, rhs, grad, z, x, w, u, out)
