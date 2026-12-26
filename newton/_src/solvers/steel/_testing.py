# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test and tuning seam that pins the kernel and launch choices of SolverSteel."""

import contextlib
import contextvars
from collections.abc import Iterator, Mapping

_KERNEL_OVERRIDES: contextvars.ContextVar[Mapping[str, object] | None] = contextvars.ContextVar(
    "steel_kernel_overrides", default=None
)


@contextlib.contextmanager
def kernel_overrides(overrides: Mapping[str, object]) -> Iterator[None]:
    """Pin the kernel and launch choices of every solver constructed in this context.

    A solver reads the overrides once at construction and keeps them. Tasks and threads that
    inherit this context see the overrides; others do not. The articulated-body and loop-closure keys
    (``mass_solve``, ``parallel_tree_ab_factor_max_articulations`` and the ``closure_*`` keys below) are also
    :class:`~newton.solvers.SolverSteel` constructor options of the same name; where an override gives one, it
    replaces the constructor argument. Keys: ``cholesky_kernel``, ``trisolve_kernel``,
    ``hinv_jt_kernel``, ``tile_threads``, ``serial_kernel_block_dim``,
    ``sparse_mass_matrix``, ``diagonal_mass``, ``propagation_tree_kernel``, ``mass_solve``
    (``"articulated_body"`` replaces the dense Cholesky factor, solve and ``H^-1 J^T`` of the dense articulation
    groups with articulated-body passes), ``parallel_tree_ab_factor_max_articulations`` (with
    ``mass_solve="articulated_body"`` and ``parallel_tree``, a non-negative integer, default ``None`` = no cap:
    factors the articulations of one DOF count over their trees only while there are at most that many of them;
    more keep the serial articulated-body factor, one thread per articulation, whose fuller warps are faster once
    the articulations fill the device. The tree tau solve is unaffected, and both factors give the same result
    bit for bit), ``contact_unit_sweep`` (``False``
    keeps rod worlds on the fused row sweep), ``rod_cholesky`` (``"panels"`` factors rod articulations with the
    double-precision panels), ``split_contact_jacobian`` (``False`` builds rod contact Jacobians one thread per
    contact), ``propagation_refine_paths`` (``False`` refines same-articulation propagation rows one
    articulation per thread), ``propagation_split_same_articulation_rows`` (``False`` steps those rows with
    their exact, unsplit response), ``tree_dynamics`` (``False`` keeps rod trees on the dense unconstrained
    velocity), ``rod_tree_kernel`` and ``rod_tree_factor``/``rod_tree_response``/``rod_tree_propagate``
    (``False`` keeps rod trees on the generic multi-DOF tree kernels), ``rod_serial_immediate`` (``False``
    colors the immediate response of rod worlds in ``solve_mode="colored"``), ``propagation_serial_units``
    (``False`` keeps the serial propagation sweep on its row-at-a-time kernel), ``exact_free_body_rows``
    (``False`` allocates the whole ``free_body_constraint_max`` for free-body rows that hold only velocity limits),
    ``response_provider``
    (internal construction-time velocity-solve extension point tracking the solver version; see
    ``provider_response.py`` for the full ``prepare`` / ``finish`` / ``mark_awake`` contract) and the
    ``colored_*`` sweep variants.

    ``drive_effort_saturation`` sets how ``drive_mode="augmented"`` applies
    :attr:`~newton.Model.joint_effort_limit`. ``"explicit"`` (the default) clamps only the explicit drive force; the
    implicit ``dt * kd + dt^2 * ke`` stays in the mass matrix, so a saturated drive still adds that much mass and
    damping to its DOF. ``"total"`` solves the clamped implicit step of each limited drive for its own DOF (the
    joint-space diagonal mass of its subtree and the other forces of the step) and replaces the implicit term by the
    secant slope between the clamped force at the start of the step and that solution. A drive that stays saturated
    then adds no stiffness and no damping and acts as a constant force at the limit, and a drive that reaches its
    target within the step stops on it. The slope is also capped so that the force stays within the limit if a contact
    or limit stops the DOF. Drives that the test finds unsaturated keep their terms bit for bit. The test counts the
    force that contacts and joint limits put on the DOF in the previous step (while the DOF continues from that step's
    velocity): a drive that such a force holds at its limit, for example a finger pressed on an object, acts as the
    constant force at the limit, with no lag, while a contact of the step can stop the DOF in the drive's direction
    (the contact then bounds the motion if the object gives way). A contact counts on the DOFs of every joint above
    its bodies, and through a mimic row also on the follower's reference DOF and the other way around.
    ``drive_blocking_markers`` (a callable or a sequence of them, internal like ``response_provider``) adds the
    flags of a constraint stage outside the contact list: each is called before every saturation test as
    ``marker(solver, state_in, state_aug, control, contacts, dt, flags)`` and ORs bits into the per-DOF ``int32``
    array ``flags`` (bit 1: the stage can resist positive motion of the DOF this step, bit 2: negative motion).
    An installed ``response_provider`` with a ``mark_drive_blocking`` method is called the same way. The order is:
    zero the flags, contacts, markers, then the mimic share, then the saturation test. Without such a contact (it went, or a joint limit
    holds the DOF) the drive's line runs through the held end at the limit and the free end of the step, so the
    DOF does not take a kick. :meth:`SolverSteel.reset` drops the recorded force of the selected worlds. The first
    contact step is not seen: a
    drive that saturates only because a contact stops it keeps its implicit terms for that step. For a chain the
    per-DOF mass ignores the coupling to the other DOFs.
    ``"total"`` requires ``update_mass_matrix_interval=1`` and has no effect with ``drive_mode="rows"``, whose rows
    bound the complete force inside the solve.

    ``closure_direct_factor="sparse"`` replaces the serial sweep over loop-closure rows by the
    experimental sparse direct solve (see ``closure_direct_sparse.py``), tuned by
    ``closure_direct_eps`` (row regularization, default ``1e-3``), ``closure_direct_bias``
    (``"baumgarte"`` or ``"implicit"`` with ``closure_direct_timeconst`` [s] and
    ``closure_direct_dampratio``), ``closure_direct_pivot_floor`` and ``closure_direct_pivot_shift``
    (defaults ``1e-4 * min(1, closure_direct_eps / 1e-3)`` and ``1e-3``: a world whose factor meets a pivot at or
    below the floor times its diagonal entry of ``K``, which float32 cannot resolve, is factored again with the shift
    times ``diag(K)`` added, also in the refinements' proximal term; ``_closure_direct_sparse.status[0]``
    counts those refactors), ``closure_ds_threads`` (threads per world block),
    ``closure_ds_bc`` (update columns per pass) and ``closure_ds_timing`` (per-world phase times).
    The shift trades accuracy along the nearly singular direction for a finite factor: on a flat scissor's
    opening mode the shifted solve's velocities differ from the unshifted solution by tens of percent (the first
    steps of flat 6- and 8-unit scissors land 12-17% off a 256-iteration serial sweep instead of 1-3%), while
    worlds whose factor never meets the floor run the unshifted arithmetic. Where that mode's accuracy matters,
    use the serial sweep.
    Small factors take a dense variant instead (``closure_direct_dense.py``): ``closure_dd_lanes`` threads per
    world (default 4; 2 from 16,384 worlds for factors of at least 100 entries) each hold the factor of ``K`` in
    registers, only the entries of its fill pattern, and split the contact rows, ``closure_dd_threads`` per block
    (default 64). By default it takes articulations of up to 64 DOFs whose factor has at most 300 entries (a full
    24-DOF triangle), at most 600 from 4,096 worlds and at most 1,024 from 16,384 worlds;
    ``closure_direct_dense_max_dofs`` instead gives it every articulation of at most that many DOFs (0: the block
    solve everywhere). The two paths agree to float32 rounding, not bitwise, and the default choice depends on the
    world count: the same world can take the block solve in a batch of 2,048 worlds and the dense kernel in one of
    4,096, and the two runs part at rounding. To rerun one world of a large batch on the same path, set
    ``closure_direct_dense_max_dofs`` (with ``closure_direct_contacts="elim"``, also
    ``closure_compact_worlds_per_warp``, whose default also depends on the world count). The dense kernel is
    generated for each mechanism and compiled on its first step, then loaded from Warp's kernel cache: about 10 s up
    to 600 entries, but about 190 s for a full 946-entry factor (a 43-DOF folded scissor), which the default takes
    from 16,384 worlds.
    ``closure_direct_contacts="elim"`` adds contact rows to it: their responses come from the
    closure factor and ``closure_direct_contact_sweeps`` (default 16) sweeps solve them
    (``closure_ds_contact_warps`` and ``closure_ds_contact_rows_per_warp`` shape the response phase).
    ``closure_direct_contact_refinements`` (a non-negative integer, default 1) refines each contact row's response
    ``y_0 = K^-1 J^T`` that many times, ``(K + S) y_k = (H + S) y_(k-1)`` (``S`` the pivot shift, when it fires), as
    the closure solve refines its own rows. The fixed point moves the closure rows not at all, ``J_c y = 0``; ``y_0``
    alone lets each closure give like a spring of compliance about ``closure_direct_eps`` while the contacts push on
    it. From the same state, one step of the resting landing four-bar opens its closure about 5 um at the default
    ``closure_direct_eps=1e-3`` and 0.5 um at ``1e-4`` (the serial sweep: 0.01 um), its resting trajectory ends 0.1
    to 1 mm off the serial sweep's however many sweeps run, and that offset depends on the closure row basis.
    Substeps shrink the opening only with the square of the step. One refinement brings a step to the serial
    sweep's 0.01 um and costs 7 to 11% of a step on mechanisms with many closures and contacts (the 55-DOF,
    24-closure Strandbeest walker), 1 to 9% on smaller ones; more refinements cost more and are not more accurate
    (each adds float32 rounding of the solve). 0 keeps the earlier responses.
    The closure rows' impulses include their share of each contact push, so ``H (v_out - v_hat) = J^T lambda`` holds
    over all rows whenever the pivot shift does not fire (when it does, the contact responses use the shifted ``K``
    and the balance misses the shift's share), and ``body_parent_f`` carries the contact loads. Where a closure has
    redundant rows (a BALL closure on a planar loop needs two of its three), the regularization, not the physics,
    sets how the reaction splits along the redundant direction: the split is self-balancing and leaves
    ``J^T lambda`` unchanged, but ``body_parent_f`` can differ from the serial sweep's along that axis. On the
    landing four-bar (eigenbasis closure rows, refined responses) the parent forces at rest agree with the serial
    sweep's to about 1e-3 N of 4.9 to 6.9 N per body, and a step taken from the serial sweep's state to 1e-4 of them;
    through the landing, where the feet touch down at slightly different times, they differ by up to 0.4 N at
    ``closure_direct_eps=1e-3`` and 2 to 6 N at ``1e-4`` against impact forces of up to 88 N (unrefined: 7 N and 6 N).
    With ``closure_direct_contacts="elim"`` the solve also takes joint-limit rows and mimic rows: like contact
    rows, their responses come from the closure factor and the same sweeps solve them, the limit rows projected to a
    non-negative impulse and the mimic rows bilateral. ``closure_direct_mimic="factor"`` instead adds each mimic row to
    the factor's static pattern as a one-row closure (default ``"sweep"``). These sweeps run plain by default;
    ``SolverSteel(nesterov_momentum=True)`` adds Steel's Nesterov momentum to them, which on a gripper holding an
    object lets one substep reach what plain sweeps need many substeps for. Without ``"elim"``, joint limits and swept
    mimic rows raise :class:`NotImplementedError`, as does a free rigid body or more than one articulation per world.
    ``closure_direct_contacts="sweep"`` instead keeps every other row (contacts and their friction and torsion, joint
    limits, joint friction, mimic rows, PGS drive rows, joint velocity limits, DISTANCE joint limits and mesh recovery
    contacts, with contact compliance and adhesion, on any articulation or free rigid body of the world) on Steel's
    regular row builders and sweeps them with Steel's regular matrix-free Gauss-Seidel kernel after the closure solve,
    for ``closure_direct_contact_sweeps`` sweeps; only the mechanism's block of each row's response is ``K^-1 J^T``,
    refined ``closure_direct_contact_refinements`` times as for ``"elim"``, and the closure rows take their share of the
    swept impulses afterwards. It accepts contact warm start, ``nesterov_momentum=True`` and ``velocity_iterations``
    (the velocity-only pass solves the closures again from the position pass's velocity with the unbiased right-hand
    side and the same factor, then sweeps the other rows with the position pass's responses). The drive rows'
    descriptors are formed after the closure factor, and the direct solve's mass matrix keeps the implicit passive joint
    damping. Joint velocity limits are swept as on the serial path, per ``velocity_limit_mode``: by default each row
    accumulates an impulse it releases once other rows such as contacts slow the joint, with ``"stateless"`` each
    visit applies only the current overshoot's correction and never releases it. With the closures factored a
    correction moves only the mechanism's free motion, so on a looped mechanism alone even stateless limits hold where
    the constrained solution has them (matched to 3e-7 rad/s on a four-bar and 8e-5 rad/s on a Robotiq 2F-85 before
    contact, where the stateless serial sweep keeps corrections fired on the unconverged loop's transient rates and is
    0.1-0.45 rad/s off). When other rows slow a limited joint after a stateless correction fired in the same solve,
    neither path releases it: both brake the joint below its limit and their fixed points differ. ``status[7]`` of the
    direct solve counts only the worlds whose limits still fail after the sweep. It
    refuses, with :class:`NotImplementedError` at
    construction, the options that replace that sweep or its response path or split it: ``row_schedule`` other than
    ``"interleaved"``, bilateral pre-elimination (use ``closure_direct_mimic="factor"``), rod joints and
    ``solve_mode="colored"``, and as guards ``articulated_contact_response="propagation"`` (the constructor already
    rejects it with loop-closing joints), the sparse mass matrix and the sparse-diagonal contact solve (chosen only
    without loop-closing joints) and the paired response (not chosen for the loop-closed mechanism). It needs one
    loop-closed articulation per world, identical across worlds and in world order, and no other articulation of its DOF
    count (a free rigid body counts as six). ``closure_sweep_row_offset=True`` stores no ``J`` / ``Y`` row of each
    world's leading factored rows (same results bit for bit, less memory); it raises :class:`NotImplementedError` with
    ``drive_mode="rows"`` (the drive rows come before the factored rows) and :class:`ValueError` when the factored rows
    leave no slot of ``articulation_constraint_max``. In either layout a closure or factored mimic row disabled at
    runtime keeps its slots as inert placeholders, so the other rows never move into the factored rows' slots.
    ``closure_compact_worlds_per_warp`` packs that many worlds into each warp of those sweeps (1, 2, 4, 8,
    16 or 32, each world on ``32 / G`` lanes; same results to float32 rounding, bitwise when ``32 / G`` lanes
    cover the longest DOF path). The default ``"auto"`` keeps one world per warp until the warps no longer fit
    on the device at once and caps G by the mechanism's size and contact-row capacity
    (``closure_direct_compact.auto_worlds_per_warp``); a G whose shared memory does not fit raises
    :class:`ValueError` at construction.
    The sparse direct solve is correct on either mass solve, but on large looped mechanisms the dense Cholesky
    mass solve dominates the step (the Hoberman flower at resolution 2, one world: 199 ms per frame against
    2.37 ms with ``mass_solve="articulated_body"``), so pair it with the articulated-body solve there. Past the
    device's shared memory for its tiled triangular solve (157 DOFs at 99 KiB per block), the Cholesky
    mass solve takes one thread block per articulation instead.
    Internal VMM tuning keys (used when ``virtual_memory_buffers=True``): ``virtual_memory_initial_rows``
    (optional initial mapped rows per world), ``virtual_memory_row_block`` (row growth alignment, default ``32``),
    ``virtual_memory_min_worlds`` (row-pool world-count gate, default ``2048``) and
    ``virtual_memory_patch_min_worlds`` (friction-patch world-count gate, default ``0`` unless
    ``virtual_memory_min_worlds`` is specified).
    """
    token = _KERNEL_OVERRIDES.set(dict(overrides))
    try:
        yield
    finally:
        _KERNEL_OVERRIDES.reset(token)


def current_kernel_overrides() -> dict[str, object]:
    """Return a copy of the overrides active in the current context."""
    return dict(_KERNEL_OVERRIDES.get() or {})
