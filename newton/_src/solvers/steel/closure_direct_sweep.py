# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regular row sweep for the sparse direct closure solve (experimental, ``closure_direct_contacts="sweep"``).

The direct solve factors the loop closures into ``K = H + J_c^T W J_c``. In this mode every other row (contacts,
joint limits, mimic, drive, friction and velocity-limit rows, on any articulation or free body of the world) is built
by Steel's regular row builders into the regular per-world ``J`` / ``Y`` buffers and swept by Steel's regular
matrix-free Gauss-Seidel kernel. Only the mechanism's block of each row's response changes: the solve kernel writes
``Y = K^-1 J^T`` there (and adds ``J Y`` to the diagonal) right after the factor; the other blocks keep their regular
responses (``H^-1 J^T`` of other articulations, the closed-form free-body rows).

Order within a step (see ``SolverSteel._launch_pgs_solve``):

1. Before the rows are built, :func:`launch_clear_rows` zeroes the mechanism rows the previous step wrote (``J`` and,
   when the world buffers alias the mechanism group, ``Y``), so the closure rows' slots are never touched.
2. The regular ``H^-1 J^T`` skips the mechanism group; with several articulations per world :func:`launch_stage_rows`
   copies the mechanism's ``J`` into the world rows and zeroes its ``Y`` block. Diagonals and the contact warm start
   then see only the other sides.
3. The direct solve: closures, then the mechanism responses (``closure_direct_sparse`` / ``closure_direct_dense``,
   ``CMODE`` 2); the factored rows get a zero diagonal.
4. The velocity after the closure solve is kept (``v_closure``); with contact warm start the mechanism side of the
   seeded impulses is applied through the new responses (:func:`launch_warmstart`). This equals applying them through
   ``H^-1`` before the closure solve, as the serial path does: ``K^-1 J^T = H^-1 J^T - K^-1 J_c^T W J_c H^-1 J^T``.
5. The regular sweep, which skips the factored rows.
6. :func:`launch_closure_reaction`: each closure row's impulse gains ``-W J_c (v - v_closure)``, so the impulses
   satisfy ``H (v - v_hat) = J^T lambda`` over all rows, as after the compact sweep. With refined responses
   (``closure_direct_contact_refinements``, as for ``"elim"``) a row's response ``y_n`` satisfies
   ``H y_n = J_r^T - J_c^T W J_c Z_r`` with ``Z_r`` the sum of its iterates, so the closures' share is
   ``-W J_c sum_r Z_r lambda_r`` instead (:func:`ds_sweep_response_sums` forms ``sum_r Z_r lambda_r``).

Row offset (kernel override ``closure_sweep_row_offset=True``): the factored rows are each world's leading ``R0``
rows, and the regular J / Y buffers do not store them (:func:`allocate_row_offset_rows`): world ``w``'s row ``r``
lives at row ``w (M - R0) + r`` of a buffer of ``W (M - R0) + R0`` rows, so its unused leading rows alias the
previous world's last rows. With several articulations per world the world J / Y and every size group's J / Y get
the same layout (a world's leading slots are factored rows in every group), and the mechanism's group J is the world
J's block when the mechanism has the same DOF offset in every world. Nothing writes a row below ``R0``: the row
builders write only their slots, the native ones through the array strides, the groups' H^-1 J^T kernels and the
diagonal and warm-start readers start at ``SolverSteel._jy_row0``, host contact torsion goes through
:func:`rows_numpy` / :func:`rows_assign`. A closure disabled in ``Model.joint_enabled`` or a factored mimic row
disabled in its equality's enabled flag reserves no slot, so the rows reserved after it would move into its slots,
under the offset below ``R0`` into another world's rows: :func:`launch_pad_factored_rows` keeps every world's ``R0``
factored slots reserved in both layouts, typing the slots left free as closure rows with a zero impulse, which every
reader of the regular rows skips. :func:`launch_check_row_offset` counts the worlds with a live factored row past
``R0`` (status[3]). Every row then has the same slot with and without the offset, and the results are bit for bit
those without it.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from .friction_patches import WARP_DETERMINISM_OFF
from .kernels import (
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_JOINT_TARGET,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
)

wp.set_module_options({"enable_backward": False, **WARP_DETERMINISM_OFF})


@wp.kernel
def ds_sweep_clear_rows(
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    max_constraints: int,
    size: int,
    clear_y: int,
    mimic_factored: int,
    row0: int,
    J: wp.array3d[float],
    Y: wp.array3d[float],
):
    """Zero the mechanism rows (group index = world) the previous step wrote, factored rows excepted.

    Rows below ``row0`` (the row offset's unstored leading rows) are never touched."""
    tid = wp.tid()
    world = tid // max_constraints
    r = tid - world * max_constraints
    if r < row0 or r >= wp.min(constraint_count[world], max_constraints):
        return
    t = row_type[world, r]
    if t == PGS_CONSTRAINT_TYPE_CONNECT or (mimic_factored != 0 and t == PGS_CONSTRAINT_TYPE_MIMIC):
        return
    for d in range(size):
        J[world, r, d] = 0.0
        if clear_y != 0:
            Y[world, r, d] = 0.0


@wp.kernel
def ds_sweep_stage_rows(
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    max_constraints: int,
    size: int,
    art_off: wp.array[int],
    row0: int,
    copy_j: int,
    J_group: wp.array3d[float],
    J_world: wp.array3d[float],
    Y_world: wp.array3d[float],
):
    """Copy the mechanism's rows into the world rows and zero their mechanism response block (several articulations).

    Rows below ``row0`` (the row offset's unstored leading rows, all factored) are never touched; ``copy_j`` 0: the
    group J is the world J's block (the row offset's layout), only the response block is zeroed."""
    tid = wp.tid()
    world = tid // max_constraints
    r = tid - world * max_constraints
    if r < row0 or r >= wp.min(constraint_count[world], max_constraints):
        return
    if row_type[world, r] == PGS_CONSTRAINT_TYPE_CONNECT:
        return
    off = art_off[world]
    for d in range(size):
        if copy_j != 0:
            J_world[world, r, off + d] = J_group[world, r, d]
        Y_world[world, r, off + d] = 0.0


@wp.kernel
def ds_sweep_warmstart(
    constraint_count: wp.array[int],
    max_constraints: int,
    size: int,
    art_off: wp.array[int],
    dofi: wp.array2d[int],
    Y_world: wp.array3d[float],
    impulses: wp.array2d[float],
    row_type: wp.array2d[int],
    mimic_factored: int,
    v_out: wp.array[float],
):
    """Apply the mechanism side of the seeded impulses through the factor responses (contact warm start)."""
    tid = wp.tid()
    world = tid // size
    d = tid - world * size
    gd = dofi[world, d]
    if gd < 0:
        return
    off = art_off[world]
    count = wp.min(constraint_count[world], max_constraints)
    acc = float(0.0)
    for r in range(count):
        lam = impulses[world, r]
        t = row_type[world, r]
        if t == PGS_CONSTRAINT_TYPE_CONNECT or (mimic_factored != 0 and t == PGS_CONSTRAINT_TYPE_MIMIC):
            continue
        if lam != 0.0:
            acc += Y_world[world, r, off + d] * lam
    v_out[gd] = v_out[gd] + acc


@wp.kernel
def ds_sweep_response_sums(
    constraint_count: wp.array[int],
    max_constraints: int,
    size: int,
    row0: int,
    dofi: wp.array2d[int],
    Z: wp.array3d[float],
    impulses: wp.array2d[float],
    impulses_before: wp.array2d[float],
    since: int,
    row_type: wp.array2d[int],
    mimic_factored: int,
    z_sum: wp.array[float],
):
    """``sum_r Z_r lambda_r`` over the swept rows (refined responses), per mechanism DOF; ``Z`` starts at row ``row0``.

    ``since``: over the impulse changes since ``impulses_before`` (the velocity pass, whose closure solve and sweep
    add to the position solve's impulses)."""
    tid = wp.tid()
    world = tid // size
    d = tid - world * size
    gd = dofi[world, d]
    if gd < 0:
        return
    count = wp.min(constraint_count[world], max_constraints)
    acc = float(0.0)
    for r in range(row0, count):
        lam = impulses[world, r]
        if since != 0:
            lam = lam - impulses_before[world, r]
        t = row_type[world, r]
        if t == PGS_CONSTRAINT_TYPE_CONNECT or (mimic_factored != 0 and t == PGS_CONSTRAINT_TYPE_MIMIC):
            continue
        if lam != 0.0:
            acc += Z[world, r - row0, d] * lam
    z_sum[gd] = acc


@wp.kernel
def ds_sweep_closure_reaction(
    world_closure_start: wp.array[int],
    connect_slot: wp.array[int],
    geom_closure: wp.array2d[float],
    rows_local: wp.array[int],
    sup_count: wp.array[int],
    sup_dof: wp.array[int],
    closure_J: wp.array2d[float],
    closure_sw: wp.array2d[float],
    dofi: wp.array2d[int],
    v_closure: wp.array[float],
    v_out: wp.array[float],
    refined: int,
    KL: int,
    MAXR: int,
    KJ: int,
    CF: int,
    max_constraints: int,
    impulses: wp.array2d[float],
):
    """``lambda_c -= W J_c (v - v_closure)`` per closure row, with the solve's ``sqrt(W) J_c`` and ``sqrt(W)``.

    ``refined``: ``v_out`` holds ``sum_r Z_r lambda_r`` instead of the difference (:func:`ds_sweep_response_sums`)."""
    tid = wp.tid()
    per_world = KL * MAXR
    world = tid // per_world
    i = tid - world * per_world
    kl = i // MAXR
    r = i - kl * MAXR
    k = world_closure_start[world] + kl
    slot = connect_slot[k]
    if r >= rows_local[kl] or slot < 0:
        return
    if geom_closure[k, CF - 1] == 0.0:
        return
    ns = sup_count[kl]
    dot = float(0.0)
    for a in range(ns):
        d = sup_dof[kl * KJ + a]
        gd = dofi[world, d]
        if gd >= 0:
            dv = v_out[gd]
            if refined == 0:
                dv = dv - v_closure[gd]
            dot += closure_J[world, i * KJ + a] * dv
    impulses[world, slot + r] = impulses[world, slot + r] - closure_sw[world, i] * dot


def launch_clear_rows(solver) -> None:
    """Step 1: zero the mechanism rows of the previous step (before any row builder writes)."""
    buf = solver._closure_direct_sparse
    size = buf.size
    aliased = solver._jy_world_aliased
    wp.launch(
        ds_sweep_clear_rows,
        dim=buf.W * buf.M_D,
        inputs=[
            solver._constraint_count,
            solver._row_type,
            buf.M_D,
            size,
            int(aliased),
            int(buf.mimic_factor),
            solver._jy_row0,
        ],
        outputs=[solver._J_by_size[size], solver._Y_by_size[size] if aliased else solver._J_by_size[size]],
        device=solver.model.device,
    )


def launch_stage_rows(solver) -> None:
    """Step 2 with several articulations per world: the mechanism's J into the world rows, a zero Y block."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_stage_rows,
        dim=buf.W * buf.M_D,
        inputs=[
            solver._constraint_count,
            solver._row_type,
            buf.M_D,
            buf.size,
            buf.art_off,
            solver._jy_row0,
            int(not solver._ds_mech_j_in_world),
            solver._J_by_size[buf.size],
        ],
        outputs=[solver._J_world, solver._Y_world],
        device=solver.model.device,
    )


def launch_warmstart(solver, impulses: wp.array | None = None) -> None:
    """Step 4: the mechanism side of the warm-start impulses (``impulses``, default the solver's; with adhesion the net
    impulses, less each adhesive row's pull, as the regular warm start installs them)."""
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_warmstart,
        dim=buf.W * buf.D,
        inputs=[
            solver._constraint_count,
            buf.M_D,
            buf.D,
            buf.art_off,
            buf.dofi,
            solver._Y_world,
            solver._impulses if impulses is None else impulses,
            solver._row_type,
            int(buf.mimic_factor),
        ],
        outputs=[solver._v_out],
        device=solver.model.device,
    )


def launch_closure_reaction(solver, v_closure: wp.array, impulses_before: wp.array | None = None) -> None:
    """Step 6: the closures' share of the swept impulses (since ``impulses_before``, with refined responses)."""
    from .closure_direct_sparse import CLOSURE_FLOATS  # noqa: PLC0415

    buf = solver._closure_direct_sparse
    dv = solver._v_out
    if buf.refine:
        impulses = solver._impulses
        if solver._adhesion_enabled and impulses_before is None:
            # An adhesive row's impulse carries its pull A dt, which moved no velocity (seeded, or taken off the
            # warm start); the pull cancels in the velocity pass's changes.
            from .contact_adhesion import net_row_impulses  # noqa: PLC0415

            impulses = net_row_impulses(solver, 0, impulses)
        # sum_r Z_r lambda_r into v_closure, which the reaction no longer needs.
        wp.launch(
            ds_sweep_response_sums,
            dim=buf.W * buf.D,
            inputs=[
                solver._constraint_count,
                buf.M_D,
                buf.D,
                buf.row_offset,
                buf.dofi,
                buf.cZ,
                impulses,
                impulses if impulses_before is None else impulses_before,
                int(impulses_before is not None),
                solver._row_type,
                int(buf.mimic_factor),
            ],
            outputs=[v_closure],
            device=solver.model.device,
        )
        dv = v_closure
    wp.launch(
        ds_sweep_closure_reaction,
        dim=buf.W * buf.KL * buf.MAXR,
        inputs=[
            *buf.closure_tables(solver),
            buf.rows_local,
            buf.sup_count,
            buf.sup_dof,
            buf.Jw,
            buf.swrow,
            buf.dofi,
            v_closure,
            dv,
            int(buf.refine > 0),
            buf.KL,
            buf.MAXR,
            buf.KJ,
            CLOSURE_FLOATS,
            buf.M_D,
        ],
        outputs=[solver._impulses],
        device=solver.model.device,
    )


@wp.kernel
def ds_sweep_count_velocity_limit_violations(
    constraint_count: wp.array[int],
    row_type: wp.array2d[int],
    max_constraints: int,
    row0: int,
    dofi: wp.array2d[int],
    J_world: wp.array3d[float],
    rhs: wp.array2d[float],
    fused: int,
    drive_vel_limit: wp.array2d[float],
    v_out: wp.array[float],
    tol: float,
    status: wp.array[int],
):
    """Count the worlds whose joint velocity limits still fail after the sweep (``status[7]``).

    A velocity-limit row fails when ``J v + rhs < -tol rhs`` (``rhs`` is its bound), a fused drive clamp when
    ``|J v| > (1 + tol) qdot_max``. The limits are stateless projections; with the closures already solved they act
    only along the mechanism's free motion, so they cannot hold where the closures' own correction needs a faster
    joint rate (a large closure gap): the projections then undo each other.
    """
    world = wp.tid()
    count = wp.min(constraint_count[world], max_constraints)
    dofs = J_world.shape[2]
    for r in range(row0, count):
        t = row_type[world, r]
        if t != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT and (fused == 0 or t != PGS_CONSTRAINT_TYPE_JOINT_TARGET):
            continue
        jv = float(0.0)
        for d in range(dofs):
            gd = dofi[world, d]
            if gd >= 0:
                jv += J_world[world, r, d] * v_out[gd]
        failed = False
        if t == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            bound = rhs[world, r]
            failed = jv + bound < -tol * wp.abs(bound)
        else:
            limit = drive_vel_limit[world, r]
            failed = wp.abs(jv) > (1.0 + tol) * limit
        if failed:
            wp.atomic_add(status, 7, 1)
            return


def launch_count_velocity_limit_violations(solver, tol: float = 1.0e-3) -> None:
    """Count the worlds whose velocity limits still fail after the sweep (``status[7]``)."""
    fused = solver._velocity_limits_fused and solver._has_drive_rows
    wp.launch(
        ds_sweep_count_velocity_limit_violations,
        dim=solver._world_count,
        inputs=[
            solver._constraint_count,
            solver._row_type,
            solver._articulation_constraint_max,
            solver._jy_row0,
            solver._world_dof_indices,
            solver._J_world,
            solver._rhs,
            int(fused),
            solver._drive_vel_limit if fused else solver._rhs,
            solver._v_out,
            float(tol),
        ],
        outputs=[solver._closure_direct_sparse.status],
        device=solver.model.device,
    )


@wp.kernel
def ds_sweep_check_row_offset(
    world_closure_start: wp.array[int],
    connect_slot: wp.array[int],
    rows_local: wp.array[int],
    KL: int,
    R0: int,
    status: wp.array[int],
):
    """Count the worlds with a live factored row past the leading ``R0`` slots.

    A disabled closure or factored mimic row (``slot < 0``) is not counted: :func:`launch_pad_factored_rows` keeps the
    world's other rows at ``R0`` and past it regardless.
    """
    world = wp.tid()
    for kl in range(KL):
        slot = connect_slot[world_closure_start[world] + kl]
        if slot >= 0 and slot + rows_local[kl] > R0:
            wp.atomic_add(status, 3, 1)
            return


@wp.kernel
def ds_sweep_pad_factored_rows(
    R0: int,
    max_constraints: int,
    factored_row_start: wp.array[int],
    world_slot_counter: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    phi: wp.array2d[float],
    target_velocity: wp.array2d[float],
    impulses: wp.array2d[float],
):
    """Keep a world's ``R0`` factored slots reserved also when a closure or factored mimic row is disabled.

    The factored rows are reserved together from ``factored_row_start``, so a world with a disabled one has reserved
    fewer than ``R0`` slots there. The slots left free are typed as closure rows with a zero impulse: the regular
    sweep, the diagonals, the responses, the warm start and the closure reaction skip closure rows (the direct solve
    owns them through its slot table, which does not list these), so their J / Y (under the row offset aliased with
    the previous world's last rows) are never read or written.
    """
    world = wp.tid()
    end = factored_row_start[world] + R0
    count = world_slot_counter[world]
    if count >= end:
        return
    for slot in range(count, wp.min(end, max_constraints)):
        row_type[world, slot] = PGS_CONSTRAINT_TYPE_CONNECT
        row_parent[world, slot] = -1
        row_mu[world, slot] = 0.0
        phi[world, slot] = 0.0
        target_velocity[world, slot] = 0.0
        impulses[world, slot] = 0.0
    world_slot_counter[world] = end


def launch_mark_factored_row_start(solver) -> None:
    """Before the factored rows are reserved: record each world's first factored slot."""
    wp.copy(solver._closure_direct_sparse.factored_row_start, solver._slot_counter)


def launch_pad_factored_rows(solver) -> None:
    """Right after the factored rows are reserved: keep every world's ``R0`` factored slots reserved, in both layouts.

    A disabled closure or factored mimic row frees its slots, and the rows reserved after it would move into them:
    under the row offset below ``R0``, which the offset buffers do not store, so their J / Y would alias the previous
    world's last rows and their iterate sums would land before their world's ``cZ`` rows. Padding the full layout too
    keeps every row on the slot it has under the offset (and as with every factored row enabled), so the two layouts
    match bit for bit. A closure dropped by the row budget frees no slot: a rejected reservation still advances the
    world's slot counter, so the rows after it are rejected as well.
    """
    buf = solver._closure_direct_sparse
    wp.launch(
        ds_sweep_pad_factored_rows,
        dim=buf.W,
        inputs=[buf.R0, solver._articulation_constraint_max, buf.factored_row_start],
        outputs=[
            solver._slot_counter,
            solver._row_type,
            solver._row_parent,
            solver._row_mu,
            solver._phi,
            solver._target_velocity,
            solver._impulses,
        ],
        device=solver.model.device,
    )


def _offset_rows(solver, blocks: int, cols: int) -> wp.array:
    """A ``(blocks, M, cols)`` view that stores no block's leading ``R0`` rows.

    Block ``b``'s row ``r`` lives at row ``b (M - R0) + r`` of a ``(blocks (M - R0) + R0, cols)`` buffer, so rows
    ``[R0, M)`` of the blocks tile the buffer past its first ``R0`` rows and a block's rows ``[0, R0)`` alias the
    previous block's last rows: nothing may write them. The buffer is 2-D, so no dimension passes the int32 limit
    (16,384 flower worlds hold 2.3e9 floats); the view keeps it (``_row_offset_storage``) and ``R0``
    (``_row_offset_r0``).
    """
    buf = solver._closure_direct_sparse
    M, R0 = buf.M_D, buf.R0
    device = solver.model.device
    storage = wp.zeros((blocks * (M - R0) + R0, cols), dtype=wp.float32, device=device)
    view = wp.array(
        ptr=storage.ptr,
        dtype=wp.float32,
        shape=(blocks, M, cols),
        strides=((M - R0) * cols * 4, cols * 4, 4),
        device=device,
    )
    view._row_offset_storage = storage
    view._row_offset_r0 = R0
    solver._ds_row_offset_storage.append(storage)
    return view


def zero_rows(array: wp.array) -> None:
    """Zero a row buffer; a row-offset view through its storage (one memset, no aliased element twice)."""
    getattr(array, "_row_offset_storage", array).zero_()


def rows_numpy(array: wp.array):
    """Host copy of a ``(blocks, M, cols)`` row buffer; a row-offset view's unstored rows read as zero."""
    R0 = getattr(array, "_row_offset_r0", 0)
    if not R0:
        return array.numpy()
    storage = getattr(array, "_row_offset_storage", None)
    blocks, M, cols = array.shape
    if storage is None:
        out = array.numpy()  # a block view of another buffer (the world J): a contiguous copy
    else:
        out = np.empty((blocks, M, cols), dtype=np.float32)
        out[:, R0:, :] = storage.numpy()[R0:].reshape(blocks, M - R0, cols)
    out[:, :R0, :] = 0.0
    return out


def rows_assign(array: wp.array, values) -> None:
    """Write a host ``(blocks, M, cols)`` row buffer back; a row-offset view takes only its stored rows."""
    R0 = getattr(array, "_row_offset_r0", 0)
    if not R0:
        array.assign(values)
        return
    storage = getattr(array, "_row_offset_storage", None)
    blocks, M, cols = array.shape
    if storage is None:
        array[:, R0:, :].assign(values[:, R0:, :])
    else:
        storage[R0:].assign(values[:, R0:, :].reshape(blocks * (M - R0), cols))


def allocate_row_offset_rows(solver) -> None:
    """Allocate the regular J / Y buffers without each world's leading factored rows.

    The world buffers (aliased with the mechanism group's with one articulation per world) and every size group's
    buffers: a world's leading ``R0`` row slots belong to its factored rows in every group, so no group writes them.
    The groups' H^-1 J^T kernels start at row ``R0`` (``solver._jy_row0``).
    """
    buf = solver._closure_direct_sparse
    size, M, R0 = buf.size, buf.M_D, buf.R0
    if solver._has_drive_rows:
        # Rows are laid out [drives][mimic][connect]...: the drive rows come first, so the factored rows are not the
        # world's leading rows.
        raise NotImplementedError("closure_sweep_row_offset does not support drive_mode='rows'")
    if R0 >= M:
        raise ValueError(
            f"closure_sweep_row_offset: {R0} factored rows leave no row of articulation_constraint_max={M}"
        )
    solver._ds_row_offset_storage = []
    solver._jy_row0 = R0
    buf.row_offset = R0
    if solver._jy_world_aliased:
        J, Y = _offset_rows(solver, buf.W, size), _offset_rows(solver, buf.W, size)
        solver._J_by_size[size], solver._Y_by_size[size] = J, Y
        solver._J_world, solver._Y_world = J, Y
        return
    solver._J_world = _offset_rows(solver, buf.W, buf.DW)
    solver._Y_world = _offset_rows(solver, buf.W, buf.DW)
    for group_size in solver._size_groups:
        n_arts = solver._n_arts_by_size[group_size]
        if group_size != size:
            solver._J_by_size[group_size] = _offset_rows(solver, n_arts, group_size)
            # The mechanism's responses live in the world Y only.
            solver._Y_by_size[group_size] = _offset_rows(solver, n_arts, group_size)
    off = buf.art_off.numpy()
    if np.all(off == off[0]):
        # The mechanism sits at the same DOF offset in every world: its group J is that block of the world J, so
        # the builders write the world rows directly and ds_sweep_stage_rows copies nothing.
        J_world = solver._J_world
        view = wp.array(
            ptr=J_world.ptr + int(off[0]) * 4,
            dtype=wp.float32,
            shape=(buf.W, buf.M_D, size),
            strides=J_world.strides,
            device=solver.model.device,
        )
        view._row_offset_r0 = R0
        view._row_offset_base = J_world  # keeps the world buffer alive with the view
        solver._J_by_size[size] = view
        solver._ds_mech_j_in_world = True
    else:
        solver._J_by_size[size] = _offset_rows(solver, buf.W, size)


def launch_check_row_offset(solver) -> None:
    buf = solver._closure_direct_sparse
    start, slot, _geom = buf.closure_tables(solver)
    wp.launch(
        ds_sweep_check_row_offset,
        dim=buf.W,
        inputs=[start, slot, buf.rows_local, buf.KL, buf.R0],
        outputs=[buf.status],
        device=solver.model.device,
    )
