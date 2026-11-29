# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test reference for the pinch blocks' closed-form responses: a unit-wrench probe of the tree pass.

:func:`attach` makes a solver's :class:`PropagationBlock` probe the real tree pass once per block body and wrench
component after building its closed form T, and record the largest relative difference in ``probe_error``.
"""

from __future__ import annotations

import warp as wp

from newton._src.solvers.steel.propagation_block import NBODY


@wp.kernel(enable_backward=False)
def _probe_set(blk_body: wp.array2d[int], blk_nb: wp.array[int], j: int, c: int, body_impulses: wp.array2d[float]):
    world = wp.tid()
    if j < blk_nb[world]:
        body_impulses[blk_body[world, j], c] = 1.0


@wp.kernel(enable_backward=False)
def _probe_read(
    blk_body: wp.array2d[int],
    blk_nb: wp.array[int],
    j: int,
    c: int,
    body_qd: wp.array2d[float],
    body_qd0: wp.array2d[float],
    T: wp.array(dtype=float, ndim=4),
):
    # T[world, j * 6 + c, jb, k]: twist component k of block body jb from a unit wrench component c on block body j
    world, jb = wp.tid()
    nb = blk_nb[world]
    if j >= nb or jb >= nb:
        return
    b = blk_body[world, jb]
    for k in range(6):
        T[world, j * 6 + c, jb, k] = body_qd[b, k] - body_qd0[b, k]


@wp.kernel(enable_backward=False)
def _compare(
    blk_nb: wp.array[int],
    blk_body: wp.array2d[int],
    body_to_art: wp.array[int],
    is_free: wp.array[int],
    T_fast: wp.array(dtype=float, ndim=4),
    T_probe: wp.array(dtype=float, ndim=4),
    error: wp.array[float],
):
    world, row = wp.tid()
    nb = blk_nb[world]
    if row >= nb * 6:
        return
    # A free body never enters the tree pass, so the probe cannot measure it; its closed form is its own response.
    art = body_to_art[blk_body[world, row // 6]]
    if is_free.shape[0] > 1 and is_free[art] != 0:
        return
    scale = wp.max(wp.abs(T_probe[world, row, row // 6, row % 6]), 1.0e-12)
    for jb in range(nb):
        for k in range(6):
            wp.atomic_max(error, 0, wp.abs(T_fast[world, row, jb, k] - T_probe[world, row, jb, k]) / scale)


def _probe(block, T) -> None:
    """Fill ``T`` by applying each unit wrench to each block body and running the solver's tree pass."""
    s = block.solver
    dev = s.model.device
    qd = s._propagation_body_qd
    # A tree pass also leaves per-body state the next pass reads (body deltas, the walk's u): restore it too.
    saved = [
        (a, wp.clone(a))
        for a in (
            qd,
            s._v_out,
            s._propagation_body_impulses,
            getattr(s, "_propagation_tree_body_delta", None),
            getattr(s, "_propagation_tree_u", None),
        )
        if isinstance(a, wp.array) and a.size > 1
    ]
    qd0 = saved[0][1]
    T.zero_()
    for j in range(block.nb_max):
        for c in range(6):
            s._propagation_body_impulses.zero_()
            # Cached arm worlds write snapshot + B p: the snapshot must be the twists the probe starts from.
            s._snapshot_propagation_cache_twists()
            wp.launch(_probe_set, dim=s._world_count, inputs=[block.blk_body, block.blk_nb, j, c],
                      outputs=[s._propagation_body_impulses], device=dev)  # fmt: skip
            s._propagation_propagate_impulses()
            wp.launch(_probe_read, dim=(s._world_count, block.nb_max),
                      inputs=[block.blk_body, block.blk_nb, j, c, qd, qd0], outputs=[T], device=dev)  # fmt: skip
            for a, b in saved[:2]:
                wp.copy(a, b)
    for a, b in saved:
        wp.copy(a, b)


def attach(block) -> None:
    """Check every closed form ``block`` builds against the probe; the largest relative error is ``block.probe_error``."""
    s = block.solver
    block.probe_error = wp.zeros(1, dtype=float, device=s.model.device)
    T_probe = wp.zeros_like(block.T)
    fast_T = block._fast_T

    def checked(T):
        fast_T(T)
        _probe(block, T_probe)
        wp.launch(_compare, dim=(s._world_count, NBODY * 6),
                  inputs=[block.blk_nb, block.blk_body, s._body_to_articulation, block.is_free, T, T_probe],
                  outputs=[block.probe_error], device=s.model.device)  # fmt: skip

    block._fast_T = checked
