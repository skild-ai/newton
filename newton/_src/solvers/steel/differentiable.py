# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Experimental differentiable Steel step.

The step reuses the Steel forward law with a fixed kernel selection and
stores every intermediate in buffers owned by the output state, so a
:class:`warp.Tape` spanning many steps replays the values each step produced.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import warp as wp

from ...core.types import MAXVAL
from ...geometry.flags import ShapeFlags
from ...geometry.utils import scan_with_total
from ...sim import Contacts, Control, Model, State
from ...sim.articulation import eval_fk
from ...sim.enums import FRICTION_ROLLING_BIT, BodyFlags, JointType, ShapeFrictionMode
from ..featherstone.kernels import spatial_cross
from ..solver import contact_friction_mode
from . import differentiable_closures as closures
from . import differentiable_implicit_mf as implicit_mf
from . import differentiable_rows_adjoint as rows_adjoint
from .contact_angular_friction import free_rigid_friction_modes
from .contact_torsion import _contact_groups, _flag_torsion_overflow, _group_budget, validate_torsion_step
from .differentiable_barrier import (
    BARRIER_DAMPED,
    BARRIER_HARD_ROWS,
    VECTOR_ROWS,
    barrier_row_pairs,
    clear_row_pairs,
    pgs_barrier_adjoint,
)
from .differentiable_implicit import (
    VELOCITY_LIMIT_HELD_TOLERANCE,
    cholesky_adjoint_left,
    cholesky_adjoint_phi,
    cholesky_adjoint_right,
    cholesky_adjoint_scatter,
    pgs_implicit_adjoint,
)
from .friction import contact_tangent_basis, patch_ellipsoid_root, patch_ellipsoid_solve
from .friction_patches import (
    FrictionPatches,
    _PatchFrame,
    _world_point,
    coupled_patch_partner,
    finish_patch_impulses,
    link_patch_rows,
)
from .kernels import (
    CONNECT_BASIS_WORLD,
    CONNECT_ROW_REL_TOL,
    MATERIAL_COMBINE_MAX,
    MATERIAL_COMBINE_MIN,
    MATERIAL_COMBINE_MULTIPLY,
    PGS_CONSTRAINT_TYPE_CONNECT,
    PGS_CONSTRAINT_TYPE_CONTACT,
    PGS_CONSTRAINT_TYPE_CONTACT_ROLLING,
    PGS_CONSTRAINT_TYPE_CONTACT_SPIN,
    PGS_CONSTRAINT_TYPE_FRICTION,
    PGS_CONSTRAINT_TYPE_JOINT_LIMIT,
    PGS_CONSTRAINT_TYPE_JOINT_TARGET,
    PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT,
    PGS_CONSTRAINT_TYPE_MIMIC,
    PGS_CONSTRAINT_TYPE_TORSION,
    ROW_SLOTS_COUNT,
    WARP_DETERMINISM_OFF,
    _anchor_to_world,
    _compute_body_net_wrench,
    _contact_mu,
    _gyro_skew,
    _is_identity_rotation,
    accumulate_contact_wrenches_from_impulses,
    accumulate_free_rigid_angular_wrenches_from_impulses,
    accumulate_torsion_wrenches_from_impulses,
    advance_world_contact_counters,
    allocate_connect_slots,
    allocate_joint_velocity_limit_slots,
    allocate_mimic_slots,
    allocate_physx_drive_slots,
    allocate_rigid_velocity_limit_slots,
    allocate_world_contact_slots,
    apply_free_root_transport_to_predictor,
    assign_world_contact_slots,
    combine_coefficient_pair,
    compute_contact_spatial_force_from_impulses,
    compute_link_transform,
    compute_physx_pgs_drive_desc,
    compute_velocity_predictor,
    contact_max_depenetration_velocity,
    contact_rebound_velocity,
    contact_restitution_fires,
    copy_unarticulated_body_state,
    eval_post_solve_parent_wrenches,
    fill_contact_family_sort_keys,
    finalize_mf_constraint_counts,
    finalize_world_constraint_counts,
    find_contact_family_segments,
    free_rigid_angular_contact_torque,
    free_rigid_angular_friction_coefficients,
    integrate_generalized_joints,
    joint_limit_effective_gap,
    link_joint_motion,
    mixed_contact_restitution,
    populate_joint_velocity_limit_J_for_size,
    populate_mimic_J_for_size,
    populate_physx_drive_J_for_size,
    prescribed_relative_contact_target,
    remove_free_root_transport_from_qdd,
    reserve_world_rows,
    subtract_arrays,
    surface_contact_target,
    update_qdd_from_velocity,
    write_body_dynamics,
    zero_unattached_parent_wrenches,
)

if TYPE_CHECKING:
    from ..solver import SolverBase
    from .solver_steel import SolverSteel

# Unroll fixed-count loops up to 32 iterations, so taped kernels replay every iterate. The ordered kernel copies
# select Warp's deterministic lowering themselves; this module keeps it off, as every Steel module does.
wp.set_module_options({"max_unroll": 32, **WARP_DETERMINISM_OFF})


def _taped(kernel: wp.Kernel) -> wp.Kernel:
    """Rebuild a Steel kernel in this module, which keeps the adjoint the Steel modules disable."""
    return wp.kernel(kernel.func, enable_backward=True, module=wp.get_module(__name__))


_taped_compute_velocity_predictor = _taped(compute_velocity_predictor)
_taped_apply_free_root_transport_to_predictor = _taped(apply_free_root_transport_to_predictor)
_taped_update_qdd_from_velocity = _taped(update_qdd_from_velocity)
_taped_remove_free_root_transport_from_qdd = _taped(remove_free_root_transport_from_qdd)
_taped_integrate_generalized_joints = _taped(integrate_generalized_joints)
_taped_compute_contact_spatial_force_from_impulses = _taped(compute_contact_spatial_force_from_impulses)
_taped_accumulate_contact_wrenches_from_impulses = _taped(accumulate_contact_wrenches_from_impulses)
_taped_accumulate_torsion_wrenches_from_impulses = _taped(accumulate_torsion_wrenches_from_impulses)
_taped_accumulate_free_rigid_angular_wrenches_from_impulses = _taped(
    accumulate_free_rigid_angular_wrenches_from_impulses
)
_taped_eval_post_solve_parent_wrenches = _taped(eval_post_solve_parent_wrenches)
_taped_zero_unattached_parent_wrenches = _taped(zero_unattached_parent_wrenches)
_taped_subtract_arrays = _taped(subtract_arrays)
_taped_populate_physx_drive_J_for_size = _taped(populate_physx_drive_J_for_size)
_taped_compute_physx_pgs_drive_desc = _taped(compute_physx_pgs_drive_desc)
_taped_populate_mimic_J_for_size = _taped(populate_mimic_J_for_size)


@contextmanager
def _untaped():
    """Launch the enclosed work off any active :class:`warp.Tape`."""
    runtime = wp._src.context.runtime
    tape, runtime.tape = runtime.tape, None
    try:
        yield
    finally:
        runtime.tape = tape


def validate_differentiable_options(model: Model, production_forward: bool, options: dict) -> None:
    """Raise for constructor options the differentiable step does not reproduce.

    The production forward runs the default step, so options that change only the iterates are accepted there.
    """
    mirrored = not production_forward
    checks = (
        (not model.requires_grad, "a model finalized with requires_grad=True"),
        (model.particle_count > 0, "no particles"),
        (getattr(model, "_has_rod_joints", False), "no rod joints"),
        (mirrored and options["solve_mode"] != "serial", 'solve_mode="serial"'),
        (mirrored and options["contact_warmstart"], "contact_warmstart=False"),
        (options["contact_compliance"], "contact_compliance=False"),
        (
            mirrored and options["articulated_contact_response"] != "immediate",
            'articulated_contact_response="immediate"',
        ),
        (mirrored and options["update_mass_matrix_interval"] != 1, "update_mass_matrix_interval=1"),
        (options["enable_joint_friction"], "enable_joint_friction=False"),
        (options["row_schedule"] != "interleaved", 'row_schedule="interleaved"'),
        (options["friction_mode"] != "fixed_normal", 'friction_mode="fixed_normal"'),
        (options["velocity_iterations"] != 0, "velocity_iterations=0"),
        (mirrored and options["parallel_tree"], "parallel_tree=False"),
        (mirrored and options["nesterov_momentum"], "nesterov_momentum=False"),
        (production_forward and options["reuse_kinematics"], "reuse_kinematics=False"),
        # The lagged velocity-product correction carries the solved velocity into the next step off the tape.
        (options["velocity_terms_theta"] != 0.0, "velocity_terms_theta=0"),
        (options["free_rigid_rotation"] != "end", 'free_rigid_rotation="end"'),
        # The step's buffers are sized for the full capacities, which virtual-memory pools map on demand.
        (options["virtual_memory_buffers"], "virtual_memory_buffers=False"),
    )
    for unsupported, requirement in checks:
        if unsupported:
            raise ValueError(f"differentiable=True requires {requirement}")


def validate_differentiable_model(solver: SolverSteel) -> None:
    """Raise for model features and resolved kernels the differentiable step does not reproduce."""
    plan = solver._model_plan
    options = solver._differentiable_options or DifferentiableOptions()
    mirrored = options.forward == "mirrored"
    velocity_limits = solver._enable_joint_velocity_limits or solver._has_rigid_body_velocity_limits
    model = solver.model
    hydroelastic = model.shape_count > 0 and bool(np.any(model.shape_flags.numpy() & int(ShapeFlags.HYDROELASTIC)))
    modes = model.shape_material_friction_mode
    rolling_override = solver._free_rigid_override_values[1]
    free_rolling = solver._free_rigid_angular_rows and (
        rolling_override > 0.0
        or (rolling_override < 0.0 and modes is not None and bool(np.any(modes.numpy() & FRICTION_ROLLING_BIT)))
    )
    # Held rolling rows of a free body that an articulation also presses, such as a slender part in a grasp, can
    # leave the held contact system nearly singular; the default damping then biases the gradient by order one, sign
    # included. The barrier's energy biases it as well, and gave wrong signs in a grasp with four or more links.
    articulated = model.articulation_count > 0 and bool(np.any(np.asarray(plan.is_free_rigid) == 0))
    links = (
        np.asarray(plan.articulation_joint_end) - model.articulation_start.numpy()[:-1]
        if model.articulation_count
        else np.zeros(0, dtype=np.int32)
    )
    long_chain = links.size > 0 and int(links.max()) >= 4
    checks = (
        (solver._velocity_limits_fused, "fuse_joint_velocity_limits=False"),
        # The mirrored sweeps clamp velocity limits statelessly; the default step releases them.
        (
            mirrored and velocity_limits and not solver._stateless_velocity_limits,
            'velocity_limit_mode="stateless" for velocity limits under forward="mirrored"',
        ),
        # Loop-closing joints are taped as the default's closure rows; a ROD closure (part of the mass matrix) or a
        # local D6 joint has none.
        (
            int(np.count_nonzero(np.asarray(plan.loop_joint_articulation) >= 0)) != solver._connect_count,
            'loop-closing joints be BALL, REVOLUTE or FIXED closure rows (no ROD closures, local_d6="off")',
        ),
        (solver._connect_count and solver._closure_ds_active, "closure_direct_factor=None with loop-closing joints"),
        (
            solver._connect_count and solver._articulated_contact_response != "immediate",
            'articulated_contact_response="immediate" with loop-closing joints',
        ),
        (solver._preelim_active, "enable_bilateral_preelimination=False"),
        (solver._adhesion_enabled, "no steel:adhesion"),
        (solver._distance_limit_count, "no DISTANCE joint limits"),
        (solver._articulated_rolling_friction, "articulated_rolling_friction=False"),
        # The production forward would run the provider's prepare and finish, which the adjoints do not see.
        (solver._response_provider is not None, "no response_provider kernel override"),
        # Hydroelastic spin rows turn about the footprint's mean normal with its measured radius.
        (solver._contact_torsion_enabled and hydroelastic, "no hydroelastic shapes with contact torsion"),
        (
            free_rolling
            and articulated
            and options.pgs_adjoint == "implicit"
            and options.implicit_regularization > 1.0e-4,
            "implicit_regularization<=1e-4 with free-body rolling friction and an articulated body",
        ),
        # The coefficient adjoint assumes separate friction disks for the anchors.
        (
            solver._friction_patch_ellipsoid and options.friction_gradients,
            'friction_patch_limit_surface="anchors" with friction_gradients=True',
        ),
        # The barrier's cones and the torsion budget bound each anchor by its own friction disk.
        (
            solver._friction_patch_ellipsoid and options.pgs_adjoint == "barrier",
            'friction_patch_limit_surface="anchors" with pgs_adjoint="barrier"',
        ),
        (
            solver._friction_patch_ellipsoid and solver._contact_torsion_enabled,
            'friction_patch_limit_surface="anchors" with contact torsion',
        ),
        (
            free_rolling and long_chain and options.pgs_adjoint == "barrier",
            'no free-body rolling friction with pgs_adjoint="barrier" and an articulation of four or more links',
        ),
    )
    for unsupported, requirement in checks:
        if unsupported:
            raise ValueError(f"differentiable=True requires {requirement}")


_NONFINITE_STATE = wp.constant(1)
_NONFINITE_ADJOINT = wp.constant(2)
_FORWARD_UNCONVERGED = wp.constant(16)
_FORWARD_LAYOUT = wp.constant(32)
_BARRIER_BAND_DROPPED = wp.constant(64)
_IMPLICIT_LEAST_SQUARES = wp.constant(128)
_VELOCITY_LIMIT_HISTORY = wp.constant(256)


@dataclass(frozen=True, kw_only=True)
class DifferentiableOptions:
    """Backward settings for ``SolverSteel(differentiable=True)``.

    .. experimental::

        The adjoint modes and diagnostics may change without prior notice.
    """

    pgs_adjoint: Literal["unrolled", "truncated", "implicit", "barrier"] = "implicit"
    """How the PGS solve is differentiated. ``"unrolled"`` differentiates every sweep of the mirrored forward as
    executed: it is the exact derivative of the executed solve with the contact set, normals and witness points held
    fixed (stop-gradient), so a normal that turns or a witness that moves with the bodies contributes nothing.
    ``"truncated"`` differentiates only the last :attr:`truncated_sweeps` sweeps and treats the impulses entering
    them as constant. ``"implicit"`` differentiates the complementarity conditions at the final impulses with one
    dense solve per world, so its cost does not grow with the iteration count; it assumes a converged solve, treats
    friction coefficients as constant, and requires no PhysX drive rows. Friction patches pool each region's normal
    load in the friction cone; with ``friction_patch_limit_surface="ellipsoid"`` a region's two anchors are held on
    its ellipsoid, with the shares and the span ratio constant. The implicit adjoint includes the change in the
    ellipsoid's twist direction in the velocity equations but omits the matching rotation of the applied impulse
    couple, which can bias gradients when the two anchors differ in height along the contact normal. Mimic and
    loop-closure rows are held as equalities, and joint and
    rigid-body velocity-limit rows while their impulse is positive. Under ``velocity_limit_mode="stateless"`` a
    velocity-limit impulse only grows during the solve, so on coupled DOFs it can stay positive with the row's velocity
    inside the limit; that value depends on the sweep history. The production forward holds such an impulse constant
    and, with :attr:`world_diagnostics`, flags the world ``VELOCITY_LIMIT_HISTORY``; its gradient misses the history.
    Under the mirrored forward a world with such a row, or with rows it cannot otherwise linearize, or whose system is
    singular, gets NaN input adjoints.
    ``"barrier"`` keeps the hard forward and differentiates a log-barrier problem on the same rows instead (see
    :attr:`barrier_energy`); it has the same requirements as ``"implicit"``, and worlds with rows other than contacts,
    point or patch friction, free-body rolling and spin rows, contact torsion, joint and velocity limits and mimic rows
    fall back to the implicit adjoint."""
    truncated_sweeps: int = 1
    """Sweeps differentiated by ``pgs_adjoint="truncated"``."""
    implicit_regularization: float = 1.0e-2
    """Damping ``eps * C_ii`` added to the held rows of the implicit backward system only (the forward solve is
    unchanged). It bounds the adjoint of redundant contacts, and on a solve that stopped short of its fixed point it
    tracks differences of the executed forward more closely than the undamped derivative. On a converged solve it
    biases the gradient by about ``eps / lambda_min`` relative, with ``lambda_min`` the smallest eigenvalue of the
    Jacobi-scaled held system. That is of order one on soft modes, such as the normal loads of a cable lying on the
    ground, where ``1e-4`` with two :attr:`implicit_refinement` corrections removes it on a converged solve.
    :attr:`DifferentiableDiagnostics.implicit_error` estimates the bias. Smaller values let rare worlds' adjoints
    grow by orders of magnitude."""
    implicit_refinement: int = 0
    """Corrections of the damped implicit solve toward the undamped one, each a pair of triangular solves with the
    same factors: the damping's error shrinks by about ``eps`` per correction where the undamped system is well
    conditioned, and a redundant contact's adjoint stays bounded by the damping. Use it where the forward converges;
    on an unconverged solve it can move the gradient away from differences of the forward."""
    barrier_energy: float = 1.0e-5
    """Barrier energy ``e`` [J] per shape pair of ``pgs_adjoint="barrier"``, split evenly across the pair's witnesses.
    Each witness's backward normal impulse ``n`` and slack ``s`` satisfy ``n s = e``; larger values smooth more and
    reach farther into positive gaps. The smoothing biases the gradient where ``e`` is not small against a witness's
    ``n^2 C_nn``, as on light contacts. Against differences of the forward, the default was off by up to 71% on a
    10-link cable lying on the ground and by up to 44% on a three-link arm holding a part, where ``1e-9`` was within
    1.3% on both. Lower it where gradient accuracy matters."""
    barrier_iterations: int = 24
    """Maximum interior-point iterations of ``pgs_adjoint="barrier"`` per world and step."""
    barrier_damped_residual: float = 1.0e-4
    """Scaled residual above which a world's barrier derivative is row-damped and flagged
    :attr:`DifferentiableDiagnostics.BARRIER_DAMPED`."""
    barrier_max_rows: int = 256
    """Largest barrier system (contact rows, band rows, active limit and spin rows) per world; larger worlds take the
    implicit adjoint, which ignores band rows, and are flagged :attr:`DifferentiableDiagnostics.BARRIER_HARD_ROWS`."""
    backward_contact_band: float | None = None
    """Largest gap [m] of a backward-only contact with ``pgs_adjoint="barrier"``. The forward solves the contacts
    within the solver's ``contact_gap_gate``; contacts with a gap above the gate and at most this band get normal and
    friction rows in the barrier backward only, with zero forward impulse. Collide with a shape gap that reaches the
    band. ``None`` adds no band rows."""
    barrier_band_rows: int = 192
    """Rows per world reserved for backward-only band contacts (three per contact); band contacts past it are dropped
    and flagged :attr:`DifferentiableDiagnostics.BARRIER_BAND_DROPPED`."""
    barrier_smooth_gap: bool = True
    """Replace the contact gap bias of ``pgs_adjoint="barrier"`` by a softplus of width ``dt sqrt(C_ii e)`` with a
    sigmoid-blended Baumgarte slope, in the backward only. The derivative includes the width's dependence on ``C_ii``."""
    deterministic_adjoint: bool = True
    """With ``deterministic=RUN_TO_RUN``, also reduce the backward's shared-read atomic adds in a fixed order. Known
    issue: repeated backward passes are not bitwise identical on every scene. Warp's ordered reductions keep a record
    per atomic add, which grows with the world count and the row capacity and can exceed device memory or Warp's
    array size limit at a few hundred worlds. False keeps the fixed row order of the forward and uses plain atomics in
    the backward."""
    world_diagnostics: bool = False
    """Record per-world adjoint norms and non-finite flags for every step; read them with
    :meth:`~newton.solvers.SolverSteel.differentiable_diagnostics`."""
    contact_geometry_derivatives: bool = False
    """Differentiate analytic contact witnesses and turning normals (sphere, capsule, plane, box) with respect to
    ``body_q``. Requires ``pgs_adjoint="implicit"``. Skipped automatically for models without a supported pair."""
    zero_nonfinite_adjoints: bool = False
    """Drop a step's contribution to a world's input-state and control adjoints when the backward leaves it with a
    non-finite one, so one diverged world cannot spread NaN to the batch. With :attr:`friction_gradients`, the world's
    contribution to ``model.shape_material_mu.grad`` is dropped too; a shape shared by several worlds keeps the other
    worlds' sum. Requires :attr:`world_diagnostics`."""
    forward: Literal["mirrored", "production"] | None = None
    """``"production"`` runs the default Steel step as the forward, so from the same input state and contacts its
    output equals the default step's bitwise for every option it accepts, while no island sleeps (the differentiable
    step keeps every island awake), and records the implicit or barrier adjoint at the impulses that step returned. It requires ``pgs_adjoint="implicit"`` or ``"barrier"`` and accepts Nesterov momentum, contact warm
    start, colored and propagation solves, ``parallel_tree`` and ``update_mass_matrix_interval > 1`` (whose stale
    mass matrix the adjoint treats as fresh). Without an active :class:`warp.Tape` only the default step runs.
    ``"mirrored"`` runs the step's own fixed-selection forward with plain sweeps, which the unrolled and truncated
    adjoints differentiate; its velocity-limit rows are stateless clamps, so with velocity limits it requires
    ``velocity_limit_mode="stateless"``. ``None`` selects ``"production"`` for the implicit and barrier adjoints and
    ``"mirrored"`` for the others."""
    forward_residual_tolerance: float = 1.0e-2
    """Largest row relative-velocity change ``|C (lambda' - lambda)|`` [m/s or rad/s] one further plain sweep may
    make at the production forward's impulses before the world is flagged :attr:`DifferentiableDiagnostics.FORWARD_UNCONVERGED`. Checked
    only with :attr:`world_diagnostics`. It measures the forward's convergence, not the gradient's accuracy; a world
    below it can still be far from its fixed point relative to its velocities."""
    forward_residual_policy: Literal["flag", "zero", "refine"] = "flag"
    """What an unconverged production-forward world gets: ``"flag"`` keeps its adjoint, ``"zero"`` drops the step's
    contribution to its input-state and control adjoints, and to ``shape_material_mu.grad`` with
    :attr:`friction_gradients` (gradients reaching them by other paths are kept),
    ``"refine"`` linearizes at the impulses after :attr:`forward_refine_sweeps` more plain sweeps (the forward is
    unchanged) and drops the step of worlds still unconverged.
    Refining moves the linearization away from the impulses the forward applied, so it does not make the adjoint
    match differences of the forward more closely."""
    forward_refine_sweeps: int = 16
    """Plain sweeps of ``forward_residual_policy="refine"``."""
    friction_gradients: bool = False
    """Differentiate the Coulomb friction coefficients: the backward accumulates the gradient of each contact row's
    coefficient into ``model.shape_material_mu.grad``, through ``contact_friction_scale`` and the solver's
    ``friction_combine``. The unrolled and truncated adjoints differentiate the cone bound of every taped sweep. The
    implicit adjoint adds ``load * u_i`` for each sliding pair, whose radial equation ``d^T lambda_t = mu * load``
    moves with ``mu`` (sticking pairs do not depend on it). A sliding pair's adjoint is exact on its active set; a pair
    at the stick-slip boundary takes the one-sided derivative of the side the solve ended on. Contact torsion's spin
    budget ``r mu L`` is differentiated too; free-body torsional and rolling coefficients stay constant. Requires
    ``pgs_adjoint`` other than ``"barrier"`` and excludes ellipsoid friction patches.
    With ``False``, friction coefficients are constant, as before."""
    retain_y_per_step: bool = False
    """Retain per-step ``Y = H^-1 J^T`` buffers to skip backward recomputation (~11 KiB/world/step at 184 rows x 15 DOFs; 4 * rows * sum_dof bytes/world/step)."""

    def __post_init__(self):
        if self.pgs_adjoint not in ("unrolled", "truncated", "implicit", "barrier"):
            raise ValueError(f"unknown pgs_adjoint {self.pgs_adjoint!r}")
        if self.contact_geometry_derivatives and self.pgs_adjoint != "implicit":
            raise ValueError("contact_geometry_derivatives requires pgs_adjoint='implicit'")
        if self.truncated_sweeps < 1:
            raise ValueError(f"truncated_sweeps must be at least 1, got {self.truncated_sweeps}")
        if not (math.isfinite(self.implicit_regularization) and self.implicit_regularization >= 0.0):
            raise ValueError(f"implicit_regularization must be finite and >= 0, got {self.implicit_regularization}")
        if self.implicit_refinement < 0:
            raise ValueError(f"implicit_refinement must be >= 0, got {self.implicit_refinement}")
        if not (math.isfinite(self.barrier_energy) and self.barrier_energy > 0.0):
            raise ValueError(f"barrier_energy must be finite and > 0, got {self.barrier_energy}")
        if self.barrier_iterations < 0:
            raise ValueError(f"barrier_iterations must be >= 0, got {self.barrier_iterations}")
        if not (math.isfinite(self.barrier_damped_residual) and self.barrier_damped_residual >= 0.0):
            raise ValueError(f"barrier_damped_residual must be finite and >= 0, got {self.barrier_damped_residual}")
        if self.barrier_max_rows < 0:
            raise ValueError(f"barrier_max_rows must be >= 0, got {self.barrier_max_rows}")
        if self.backward_contact_band is not None:
            if self.pgs_adjoint != "barrier":
                raise ValueError("backward_contact_band requires pgs_adjoint='barrier'")
            if not (math.isfinite(self.backward_contact_band) and self.backward_contact_band > 0.0):
                raise ValueError(f"backward_contact_band must be finite and > 0, got {self.backward_contact_band}")
        if self.barrier_band_rows < 0:
            raise ValueError(f"barrier_band_rows must be >= 0, got {self.barrier_band_rows}")
        if self.zero_nonfinite_adjoints and not self.world_diagnostics:
            raise ValueError("zero_nonfinite_adjoints requires world_diagnostics=True")
        if self.friction_gradients and self.pgs_adjoint == "barrier":
            raise ValueError("friction_gradients requires pgs_adjoint other than 'barrier'")
        if self.forward is None:
            # Frozen: resolve the default in place.
            production = self.pgs_adjoint in ("implicit", "barrier")
            object.__setattr__(self, "forward", "production" if production else "mirrored")
        if self.forward not in ("mirrored", "production"):
            raise ValueError(f"unknown forward {self.forward!r}")
        if self.forward == "production" and self.pgs_adjoint not in ("implicit", "barrier"):
            raise ValueError('forward="production" requires pgs_adjoint="implicit" or "barrier"')
        if not (math.isfinite(self.forward_residual_tolerance) and self.forward_residual_tolerance >= 0.0):
            raise ValueError(
                f"forward_residual_tolerance must be finite and >= 0, got {self.forward_residual_tolerance}"
            )
        if self.forward_residual_policy not in ("flag", "zero", "refine"):
            raise ValueError(f"unknown forward_residual_policy {self.forward_residual_policy!r}")
        if self.forward_residual_policy != "flag" and not self.world_diagnostics:
            raise ValueError("forward_residual_policy other than 'flag' requires world_diagnostics=True")
        if self.forward_refine_sweeps < 1:
            raise ValueError(f"forward_refine_sweeps must be at least 1, got {self.forward_refine_sweeps}")


@dataclass(frozen=True)
class DifferentiableDiagnostics:
    """Per-world backward diagnostics of one differentiable step, each array of shape ``[world_count]``.

    The arrays belong to the step's output state. Each forward step into that state clears the norms and sets
    :attr:`NONFINITE_STATE`; a backward pass through the step writes the norms and :attr:`NONFINITE_ADJOINT`, so the
    norms are zero until one does. Joints and bodies outside every world (world -1) count toward world 0, where Steel
    solves them.
    """

    NONFINITE_STATE = int(_NONFINITE_STATE)
    """Flag bit: the step's output joint coordinates or velocities are not finite."""
    NONFINITE_ADJOINT = int(_NONFINITE_ADJOINT)
    """Flag bit: the backward left a non-finite adjoint on the step's input state or the control."""
    BARRIER_DAMPED = int(BARRIER_DAMPED)
    """Flag bit: ``pgs_adjoint="barrier"`` used the row-damped derivative in this world."""
    BARRIER_HARD_ROWS = int(BARRIER_HARD_ROWS)
    """Flag bit: ``pgs_adjoint="barrier"`` fell back to the implicit hard-row derivative in this world."""
    FORWARD_UNCONVERGED = int(_FORWARD_UNCONVERGED)
    """Flag bit: the production forward's impulses miss :attr:`DifferentiableOptions.forward_residual_tolerance`
    (after refinement, with ``forward_residual_policy="refine"``)."""
    FORWARD_LAYOUT = int(_FORWARD_LAYOUT)
    """Flag bit: a production-forward row has no row of the same kind in the adjoint's layout, or that layout
    dropped rows; the world's adjoint misses those rows."""
    BARRIER_BAND_DROPPED = int(_BARRIER_BAND_DROPPED)
    """Flag bit: backward-only band contacts of this world exceeded :attr:`DifferentiableOptions.barrier_band_rows`."""
    IMPLICIT_LEAST_SQUARES = int(_IMPLICIT_LEAST_SQUARES)
    """Flag bit: the rank-deficient implicit adjoint received an incompatible right-hand side and returned the
    equilibrated least-squares projection."""
    VELOCITY_LIMIT_HISTORY = int(_VELOCITY_LIMIT_HISTORY)
    """Flag bit, production forward with world diagnostics: a velocity-limit impulse is positive with its row inside
    the limit, a value that depends on the sweep history (``velocity_limit_mode="stateless"``, or a solve that
    stopped short). The adjoint holds it constant."""

    adjoint_out: wp.array[wp.float32]
    """Norm of the world's adjoints of the output state's joint and body coordinates and velocities when the
    backward enters the step."""
    adjoint_in: wp.array[wp.float32]
    """Norm of the world's adjoints of the input state's joint coordinates and velocities and body forces when the
    backward leaves the step (before any zeroing). When nothing else on the tape adds to those adjoints, such as a
    loss on the input state, ``adjoint_in / adjoint_out`` is the step's backward growth."""
    flags: wp.array[wp.int32]
    """Bitwise OR of the flag bits, int32."""
    barrier_residual: wp.array[wp.float32]
    """Scaled residual of the barrier solve the backward differentiated (``pgs_adjoint="barrier"``), else zero."""
    forward_residual: wp.array[wp.float32]
    """Production forward: the largest relative-velocity change of one further plain sweep at the impulses the
    adjoint linearizes at [m/s or rad/s], else zero."""
    forward_mismatch: wp.array[wp.float32]
    """Production forward: the largest difference between the default step's joint velocities and those the
    adjoint's linearization reproduces from its impulses, else zero."""
    implicit_error: wp.array[wp.float32]
    """Implicit adjoint (and the barrier's implicit fallback worlds): the norm of one further correction toward the
    undamped solve relative to the world's adjoint, an estimate of the relative error that
    :attr:`DifferentiableOptions.implicit_regularization` leaves; NaN for a world with NaN gradients, else zero."""
    band_rows: wp.array[wp.int32]
    """Backward-only band rows of the world (``backward_contact_band``) in this step."""
    band_dropped: wp.array[wp.int32]
    """Backward-only band contacts of the world that found no row within
    :attr:`DifferentiableOptions.barrier_band_rows`."""


class DifferentiableStep:
    """Fixed-selection Steel step whose intermediates are owned by the output state."""

    # Set from DifferentiableOptions in __init__; the class default keeps friction coefficients constant.
    friction_gradients = False
    # The current step's coefficient scatters, run after its world-adjoint check; None while no world can be rejected.
    _deferred_mu_scatter = None

    def __init__(self, solver: SolverSteel, options: DifferentiableOptions | None = None):
        options = DifferentiableOptions() if options is None else options
        self.solver = solver
        self.options = options
        self._ordered_kernels = (
            _ordered_kernel_set(solver) if solver._ordered_rows and options.deterministic_adjoint else {}
        )
        model = solver.model
        device = model.device
        joint_parent = model.joint_parent.numpy()
        joint_child = model.joint_child.numpy()
        joint_qd_start = model.joint_qd_start.numpy()

        dof_joint = np.zeros(model.joint_dof_count, dtype=np.int32)
        for joint in range(model.joint_count):
            dof_joint[joint_qd_start[joint] : joint_qd_start[joint + 1]] = joint
        self.dof_joint = wp.array(dof_joint, dtype=wp.int32, device=device)

        # Tree joints only: a loop-closing joint's child already has its tree joint.
        tree = solver._articulation_joint_end.numpy()
        start = model.articulation_start.numpy()
        loop = np.zeros(model.joint_count, dtype=bool)
        for art in range(model.articulation_count):
            loop[int(tree[art]) : int(start[art + 1])] = True
        body_to_joint = {int(joint_child[j]): j for j in range(model.joint_count) if not loop[j]}

        # Each body's child joints in ascending order: the motion pass's parent-pose adjoints sum in this order.
        child_joints = np.flatnonzero(joint_parent >= 0)
        child_joints = child_joints[np.argsort(joint_parent[child_joints], kind="stable")]
        child_counts = np.bincount(joint_parent[child_joints], minlength=model.body_count)
        self.body_child_start = wp.array(np.concatenate(([0], np.cumsum(child_counts))), dtype=wp.int32, device=device)
        self.body_child_joints = wp.array(child_joints, dtype=wp.int32, device=device)

        def is_ancestor_or_self(ancestor: int, joint: int) -> bool:
            while joint >= 0:
                if joint == ancestor:
                    return True
                parent_body = joint_parent[joint]
                joint = body_to_joint.get(int(parent_body), -1) if parent_body >= 0 else -1
            return False

        # Per (group, row, col): the descendant-side DOF's composite body and the DOF pair in the
        # order crba_fill_par_dof forms dot(S_ancestor, I_c * S_descendant); -1 marks a zero entry.
        self.crba_body = {}
        self.crba_dofs = {}
        self.crba_gathers = {}
        self.composite_lists = _composite_inertia_lists(model, solver._articulation_joint_end.numpy(), device)
        dof_start = solver._model_plan.articulation_dof_start
        for size in solver._size_groups:
            arts = np.flatnonzero(solver._model_plan.response_dof_count == size)
            body = np.full((len(arts), size, size), -1, dtype=np.int32)
            dofs = np.zeros((len(arts), size, size, 2), dtype=np.int32)
            for group, art in enumerate(arts):
                base = int(dof_start[art])
                for r in range(size):
                    for c in range(size):
                        dr, dc = base + r, base + c
                        jr, jc = int(dof_joint[dr]), int(dof_joint[dc])
                        if jr == jc:
                            ancestor, descendant = min(dr, dc), max(dr, dc)
                        elif is_ancestor_or_self(jr, jc):
                            ancestor, descendant = dr, dc
                        elif is_ancestor_or_self(jc, jr):
                            ancestor, descendant = dc, dr
                        else:
                            continue
                        body[group, r, c] = joint_child[dof_joint[descendant]]
                        dofs[group, r, c] = (ancestor, descendant)
            self.crba_body[size] = wp.array(body, dtype=wp.int32, device=device)
            self.crba_dofs[size] = wp.array(dofs.reshape(len(arts), size, size * 2), dtype=wp.int32, device=device)
            self.crba_gathers[size] = _crba_gathers(body, dofs, dof_start[arts], model.body_count, device)
        self.mass_update_mask = wp.ones(model.articulation_count, dtype=wp.int32, device=device)
        # Ordered rows / matrix-free implicit adjoint: each size group's articulations listed per world.
        art_world = solver._art_to_world.numpy()
        art_dofs = solver._articulation_H_rows.numpy()
        valid_art = art_world >= 0
        self._dofs_per_world = (
            int(np.bincount(art_world[valid_art], weights=art_dofs[valid_art], minlength=solver._world_count).max())
            if np.any(valid_art)
            else 0
        )
        self._mimics_per_world = 0
        if solver._mimic_count:
            mimic_world = solver._mimic_world.numpy()
            valid_m = mimic_world >= 0
            if np.any(valid_m):
                self._mimics_per_world = int(np.bincount(mimic_world[valid_m], minlength=solver._world_count).max())
        # Loop closures: each closure's DOF range (its articulation's) and the closure rows per world.
        self._closure_rows_per_world = 0
        if solver._connect_count:
            closure_art = solver._connect_art_np
            self._closure_dof_start = wp.array(
                np.asarray(dof_start)[closure_art].astype(np.int32), dtype=wp.int32, device=device
            )
            self._closure_dofs = wp.array(
                np.asarray(solver._model_plan.response_dof_count)[closure_art].astype(np.int32),
                dtype=wp.int32,
                device=device,
            )
            closure_world = solver._connect_world.numpy()
            valid_c = closure_world >= 0
            if np.any(valid_c):
                self._closure_rows_per_world = int(
                    np.bincount(
                        closure_world[valid_c],
                        weights=solver._connect_rows_np[valid_c],
                        minlength=solver._world_count,
                    ).max()
                )
        self.world_groups_by_size = {}
        self._ordered_impulse_adjoint = solver._ordered_rows or options.pgs_adjoint == "implicit"
        for size in solver._size_groups:
            group_world = art_world[solver._group_to_art[size].numpy()].astype(np.int64)
            listed = np.flatnonzero(group_world >= 0)
            elements = listed[np.argsort(group_world[listed], kind="stable")]
            counts = np.bincount(group_world[listed], minlength=solver._world_count)
            start = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
            self.world_groups_by_size[size] = (
                wp.array(start, dtype=wp.int32, device=device),
                wp.array(elements.astype(np.int32), dtype=wp.int32, device=device),
            )
        # body_dof_chain[body, d]: DOF d of the body's articulation moves the body (its joint chain).
        body_art = solver._body_to_articulation.numpy()
        self._free_bodies_per_world = 0
        if solver._has_free_rigid_bodies and solver._free_rigid_body_count:
            fb_world = art_world[body_art[solver._free_rigid_body_indices.numpy()]]
            valid_fb = fb_world >= 0
            if np.any(valid_fb):
                self._free_bodies_per_world = int(np.bincount(fb_world[valid_fb], minlength=solver._world_count).max())
        if solver._enable_joint_limits:
            # Topology-based upper bound (2 sides per limitable DOF); remains valid under in-place limit edits.
            q_idx = solver._joint_limit_q_index.numpy()
            lim_counts = np.zeros(solver._world_count, dtype=np.int64)
            for art in np.flatnonzero(valid_art):
                w = int(art_world[art])
                d0 = int(dof_start[art])
                n_d = int(art_dofs[art])
                lim_counts[w] += 2 * int(np.count_nonzero(q_idx[d0 : d0 + n_d] >= 0))
            self._limit_rows_per_world = int(lim_counts.max()) if solver._world_count > 0 else 0
        else:
            self._limit_rows_per_world = 0
        max_size = max(solver._size_groups, default=1)
        chain = np.zeros((max(model.body_count, 1), max_size), dtype=np.int32)
        for body, body_joint in body_to_joint.items():
            art = int(body_art[body])
            if art < 0:
                continue
            base = int(dof_start[art])
            joint = body_joint
            while joint >= 0:
                for dof in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                    chain[body, dof - base] = 1
                parent_body = joint_parent[joint]
                joint = body_to_joint.get(int(parent_body), -1) if parent_body >= 0 else -1
        self.body_dof_chain = wp.array(chain, dtype=wp.int32, device=device)
        self.body_inertia_terms = wp.zeros((1, 12), dtype=wp.float32, device=device)
        self.pgs_adjoint = options.pgs_adjoint
        if self.pgs_adjoint in ("implicit", "barrier"):
            self._validate_implicit(solver._drive_mode == "rows")
        self.pgs_truncate = options.truncated_sweeps
        self.implicit_regularization = options.implicit_regularization
        self.implicit_refinement = options.implicit_refinement
        self.implicit_slide_tolerance = 1.0e-3
        self._implicit_scratch = None
        self._mf_implicit_scratch = None
        self._shared_Y = {}
        self.retain_y_per_step = options.retain_y_per_step
        self._shared_row_grad_pools = {}
        self._hinv_adjoint_scratch = {}
        self._torsion_gather_scratch = None
        self._solve_adjoint_scratch = {}
        self._barrier_scratch = None
        self._guard_scratch = None
        self._velocity_limit_scratch = None
        self._patch_history_kept = None
        self._ellipsoid_scratch = None
        # The step whose patches the solver's carried history holds, so the next step can chain to its buffers.
        self._patch_history_buffers = None
        self.barrier_energy = options.barrier_energy
        self.barrier_iterations = options.barrier_iterations
        self.barrier_damped_residual = options.barrier_damped_residual
        self.barrier_smooth_gap = options.barrier_smooth_gap
        self.barrier_tolerance = 1.0e-8
        self.backward_contact_band = options.backward_contact_band
        self.band_rows = options.barrier_band_rows if self.backward_contact_band is not None else 0
        if self.backward_contact_band is not None and solver.contact_gap_gate is None:
            raise ValueError("backward_contact_band requires contact_gap_gate, the forward's contact gap")
        self.barrier_max_slots = min(options.barrier_max_rows, solver._articulation_constraint_max + self.band_rows)
        # Cumulative [barrier worlds, damped worlds, hard-row fallback worlds, band contacts dropped, band rows]
        # seen by the barrier adjoint.
        self.barrier_status = wp.zeros(5, dtype=wp.int32, device=device)
        # Test switches: the serial factorization adjoint, serial untaped sweeps on CUDA, and the patch history chain.
        self._parallel_cholesky_adjoint = True
        # Test switch: the serial per-articulation Cholesky in place of the default step's tiled one on CUDA.
        self._tiled_cholesky = True
        self._tiled_sweeps = True
        self._patch_history_chain = True
        # Cumulative [unsupported rows, singular pivots] seen by the implicit adjoint.
        self.implicit_status = wp.zeros(2, dtype=wp.int32, device=device)
        # Cumulative redundant/rank-deficient rows resolved via min-norm QR.
        # Cumulative [dropped_rank_sum, incompatible_rhs_worlds] for compact QR solves.
        self.implicit_rank_deficient = wp.zeros(2, dtype=wp.int32, device=device)
        self.world_diagnostics = options.world_diagnostics
        self.contact_geometry_derivatives = options.contact_geometry_derivatives and _model_supports_contact_geometry(
            model
        )
        self.zero_nonfinite_adjoints = options.zero_nonfinite_adjoints
        self.friction_gradients = options.friction_gradients
        self.production_forward = options.forward == "production"
        # The production forward gathers the default step's final impulses and differentiates no sweep.
        self.stored_sweeps = 0 if self.production_forward else solver._iterations
        self.forward_residual_tolerance = options.forward_residual_tolerance
        self.forward_residual_policy = options.forward_residual_policy
        self.forward_refine_sweeps = options.forward_refine_sweeps
        self.zero_unconverged = self.production_forward and options.forward_residual_policy != "flag"
        self._matrix_free_implicit = self.pgs_adjoint == "implicit"
        has_vlim = solver._enable_joint_velocity_limits or (
            solver._has_free_rigid_bodies and solver._has_rigid_body_velocity_limits
        )
        self._skip_dense_C = (
            self._matrix_free_implicit
            and self.production_forward
            and self.forward_residual_policy != "refine"
            and len(solver._size_groups) <= 2
            and not (self.world_diagnostics and (solver._contact_torsion_enabled or has_vlim))
        )
        # Row-loss bookkeeping: the production forward reports the default step's own, so the adjoint's layout
        # (which also budgets free-body rows as articulated) writes to its own arrays.
        self.status = _RowStatus(solver, own=self.production_forward)
        if self.world_diagnostics:
            self._world_joints = _world_index(model.joint_world, model.joint_count, model.world_count, device)
            self._world_bodies = _world_index(model.body_world, model.body_count, model.world_count, device)

    def _non_contact_max_rows(self) -> int:
        solver = self.solver
        total = 0
        if solver._has_drive_rows:
            total += self._dofs_per_world
        if solver._mimic_count:
            total += self._mimics_per_world
        total += self._closure_rows_per_world
        if solver._enable_joint_limits:
            total += self._limit_rows_per_world
        if solver._enable_joint_velocity_limits:
            total += 2 * self._dofs_per_world
        if solver._has_free_rigid_bodies and solver._has_rigid_body_velocity_limits:
            total += 12 * self._free_bodies_per_world
        return min(total, solver._articulation_constraint_max)

    def _ensure_shared_row_grad_pool(self, rows: int, num_2d: int) -> _SharedRowGradPool:
        key = (rows, num_2d)
        pool = self._shared_row_grad_pools.get(key)
        if pool is None:
            pool = _SharedRowGradPool(self.solver, rows, num_2d)
            self._shared_row_grad_pools[key] = pool
        return pool

    def _ensure_shared_Y(self, rows: int, pool: _SharedRowGradPool) -> dict[int, wp.array]:
        shared = self._shared_Y.get(rows)
        if shared is None:
            solver = self.solver
            device = solver.model.device
            shared = {}
            for size in solver._size_groups:
                arr = wp.zeros((solver._n_arts_by_size[size], rows, size), dtype=wp.float32, device=device)
                arr.grad = pool.Y_grad[size]
                shared[size] = arr
            self._shared_Y[rows] = shared
        return shared

    def _ordered(self, kernel: wp.Kernel) -> wp.Kernel:
        """The copy of ``kernel`` whose atomics, its adjoint's included, reduce in a fixed order under RUN_TO_RUN."""
        return self._ordered_kernels.get(kernel, kernel)

    def buffers(self, state_out: State) -> _StepBuffers:
        buffers = getattr(state_out, "_steel_differentiable_buffers", None)
        if buffers is None or buffers.owner is not self:
            buffers = _StepBuffers(self)
            state_out._steel_differentiable_buffers = buffers
        buffers.written = True
        return buffers

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        observables: SolverBase.Observables | None = None,
    ):
        solver = self.solver
        model = solver.model
        device = model.device
        if contacts is not None:
            self.validate_contacts(contacts)
        if solver._contact_torsion_enabled:
            validate_torsion_step(solver)
        if state_in is state_out:
            raise ValueError("differentiable=True requires distinct input and output states")
        if solver._connect_count and observables is not None:
            # Deferred: the solver module imports this one.
            from ..solver import SolverBase  # noqa: PLC0415

            if observables.is_requested(SolverBase.ObservableKind.BODY_PARENT_F):
                # The closure rows' reactions are not taped into the parent wrenches.
                raise ValueError("differentiable=True reports BODY_PARENT_F only without loop-closing joints")
        if control is None:
            control = model.control(clone_variables=False)
        if self.production_forward:
            if wp._src.context.runtime.tape is None:
                # An untaped step breaks the anchor-history chain: the next taped step treats the history as constant.
                self._patch_history_buffers = None
                previous = getattr(state_out, "_steel_differentiable_buffers", None)
                if previous is not None and previous.owner is self:
                    # The output's buffers now describe an overwritten step.
                    previous.written = False
                return solver._default_step(state_in, state_out, control, contacts, dt, observables)
            with _untaped():
                if solver._friction_anchors_enabled:
                    # The default step stores this step's patches as the history; the linearization needs the one
                    # it built from.
                    self._keep_patch_history()
                solver._default_step(state_in, state_out, control, contacts, dt, None)
                b = self.buffers(state_out)
                b.keep_forward(state_out)
                if self.world_diagnostics:
                    diagnostics = b.diagnostics()
                    for array in (diagnostics.flags, diagnostics.forward_residual, diagnostics.forward_mismatch):
                        array.zero_()
                else:
                    b.layout_flags().zero_()
        # Deferred: the solver module imports this one.
        from .solver_steel import _flag_disabled_tree_joints, _get_cholesky_kernel  # noqa: PLC0415

        # Bodies outside every articulation keep their prescribed, stop-gradient state.
        unarticulated = solver._unarticulated_bodies
        if unarticulated.size:
            wp.launch(
                copy_unarticulated_body_state,
                dim=unarticulated.size,
                inputs=[unarticulated, state_in.body_q, state_in.body_qd],
                outputs=[state_out.body_q, state_out.body_qd],
                device=device,
                record_tape=False,
            )
        if not model.joint_count:
            if self.world_diagnostics:
                diagnostics = self.buffers(state_out).diagnostics()
                for array in (
                    diagnostics.adjoint_out,
                    diagnostics.adjoint_in,
                    diagnostics.flags,
                    diagnostics.implicit_error,
                    diagnostics.barrier_residual,
                    diagnostics.band_rows,
                    diagnostics.band_dropped,
                ):
                    array.zero_()
            return state_out
        b = self.buffers(state_out)
        if wp._src.context.runtime.tape is not None:
            b.gradients.zero()
        if self.world_diagnostics:
            # The PGS adjoints write these only for steps with rows; a reused state must not keep a previous step's.
            diagnostics = b.diagnostics()
            for array in (
                diagnostics.implicit_error,
                diagnostics.barrier_residual,
                diagnostics.band_rows,
                diagnostics.band_dropped,
            ):
                array.zero_()
            self._record_deferred_mu_scatter()
            self._record_world_adjoint(b, state_in, state_out, control, leaving=True)
        # The wrench recursion accumulates into body_ft_s; buffers are reused when a state is stepped into again.
        b.body_ft_s.zero_()
        if unarticulated.size:
            # Contact rows read every pose from b.body_q, which FK writes for articulated bodies only.
            wp.launch(
                copy_unarticulated_body_state,
                dim=unarticulated.size,
                inputs=[unarticulated, state_in.body_q, state_in.body_qd],
                outputs=[b.body_q, state_out.body_qd],
                device=device,
                record_tape=False,
            )
        wp.launch(
            _flag_disabled_tree_joints,
            dim=model.joint_count,
            inputs=[
                model.joint_enabled,
                model.joint_articulation,
                model.joint_world,
                int(model.world_count),
                solver._coupling_owned_joint,
            ],
            outputs=[solver._disabled_tree_joint],
            device=device,
            record_tape=False,
        )
        # The default scales each articulation's velocity into its joint velocity limits before the dynamics;
        # the joint torques and the integration keep the input velocity.
        stage_qd = state_in.joint_qd
        if solver._enable_joint_velocity_limits:
            wp.launch(
                _limiting_velocity_limit_dof,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    model.joint_type,
                    model.joint_child,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_velocity_limit,
                    model.body_flags,
                    state_in.joint_qd,
                ],
                outputs=[b.velocity_limit_dof],
                device=device,
                record_tape=False,
            )
            wp.launch(
                _prescale_joint_velocity_limits,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    model.joint_type,
                    model.joint_child,
                    model.joint_qd_start,
                    model.joint_velocity_limit,
                    model.body_flags,
                    b.velocity_limit_dof,
                    state_in.joint_qd,
                ],
                outputs=[b.velocity_limit_ratio, b.qd_prescaled],
                device=device,
            )
            stage_qd = b.qd_prescaled
        wp.launch(
            _eval_fk_poses,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                solver._articulation_joint_end,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state_in.joint_q,
                model.joint_X_p,
                model.joint_X_c,
                solver._body_X_com,
                model.joint_axis,
                model.joint_dof_dim,
                model.body_com,
            ],
            outputs=[b.body_q, b.body_q_com, b.articulation_origin],
            device=device,
        )
        # The motion pass runs one joint per thread on its own copies of the shared reads.
        wp.launch(
            _gather_joint_frames,
            dim=model.joint_count,
            inputs=[model.joint_parent, model.joint_articulation, b.body_q, b.articulation_origin],
            outputs=[b.joint_parent_q, b.joint_origin],
            device=device,
            record_tape=False,
        )
        self._record_gather_joint_frames_adjoint(b)
        wp.launch(
            _eval_joint_motion,
            dim=model.joint_count,
            inputs=[
                model.joint_articulation,
                model.articulation_start,
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state_in.joint_q,
                stage_qd,
                model.joint_axis,
                model.joint_dof_dim,
                model.joint_X_p,
                b.joint_parent_q,
                b.joint_origin,
                b.body_q_com,
            ],
            outputs=[b.joint_S_s, b.joint_v_j, b.joint_c_app],
            device=device,
        )
        wp.launch(
            _eval_link_velocities,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                solver._articulation_joint_end,
                model.joint_parent,
                model.joint_child,
                b.joint_v_j,
                b.joint_c_app,
            ],
            outputs=[b.body_v_s, b.body_a_s],
            device=device,
        )
        wp.launch(
            self._ordered(_body_dynamics),
            dim=model.body_count,
            inputs=[
                solver._body_to_articulation,
                b.articulation_origin,
                b.body_q_com,
                model.body_mass,
                model.body_inertia,
                model.body_world,
                model.body_disable_gravity,
                model.gravity,
                b.body_v_s,
                b.body_a_s,
                self.body_inertia_terms,
            ],
            outputs=[b.body_I_s, b.body_f_s],
            device=device,
        )
        wp.launch(
            _accumulate_body_wrenches,
            dim=model.articulation_count,
            inputs=[
                model.articulation_start,
                solver._articulation_joint_end,
                model.joint_parent,
                model.joint_child,
                model.joint_articulation,
                b.body_f_s,
                state_in.body_f,
                model.body_flags,
                b.body_q,
                model.body_com,
                b.articulation_origin,
            ],
            outputs=[b.body_ft_s, b.body_fnet_s],
            device=device,
        )
        tau_inputs = [
            self.dof_joint,
            model.joint_type,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            control.joint_f,
            state_in.joint_q,
            stage_qd,
            solver._passive_spring_stiffness,
            solver._passive_spring_rest_q,
            solver._passive_joint_damping,
            b.joint_S_s,
            b.body_fnet_s,
        ]
        wp.launch(
            _project_joint_tau,
            dim=model.joint_dof_count,
            inputs=tau_inputs,
            outputs=[b.tau_rigid],
            device=device,
            record_tape=False,
        )
        self._record_project_tau_adjoint(tau_inputs, b.tau_rigid)
        wp.launch(
            _augmented_drives_by_dof,
            dim=model.joint_dof_count,
            inputs=[
                self.dof_joint,
                model.joint_type,
                model.joint_q_start,
                model.joint_qd_start,
                model.joint_target_q_start,
                state_in.joint_q,
                state_in.joint_qd,
                model.joint_target_ke,
                model.joint_target_kd,
                control.joint_target_q,
                control.joint_target_qd,
                model.joint_effort_limit,
                solver._passive_joint_damping,
                b.tau_rigid,
                dt,
                solver._drive_stiffness_theta,
                int(solver._drive_mode == "augmented"),
            ],
            outputs=[b.tau, b.drive_K],
            device=device,
        )
        # Each body sums its subtree's spatial inertias, and its adjoint its ancestors' (static lists, no atomics).
        subtree_start, subtree = self.composite_lists[:2]
        wp.launch(
            rows_adjoint.composite_inertia,
            dim=model.body_count,
            inputs=[subtree_start, subtree, b.body_I_s],
            outputs=[b.body_I_c],
            device=device,
            record_tape=False,
        )
        self._record_composite_inertia_adjoint(b)
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            wp.launch(
                _crba_dense,
                dim=(n_arts, size, size),
                inputs=[
                    solver._group_to_art[size],
                    solver._articulation_dof_start,
                    self.crba_body[size],
                    self.crba_dofs[size],
                    b.joint_S_s,
                    b.body_I_c,
                    b.drive_K,
                ],
                outputs=[b.H[size]],
                device=device,
                record_tape=False,
            )
            self._record_crba_adjoint(b, size, n_arts)
            if self._tiled_cholesky and self._parallel_cholesky_adjoint and wp.get_device(device).is_cuda:
                # One block per articulation factors in shared memory; the adjoint is recorded below.
                wp.launch_tiled(
                    _get_cholesky_kernel(size, wp.get_device(device).arch, solver._tile_threads),
                    dim=[n_arts],
                    inputs=[b.H[size], solver._R_by_size[size], solver._group_to_art[size], self.mass_update_mask],
                    outputs=[b.L[size]],
                    block_dim=solver._tile_threads,
                    device=device,
                    record_tape=False,
                )
            else:
                wp.launch(
                    _factor_dense,
                    dim=n_arts,
                    inputs=[b.H[size], solver._R_by_size[size], size, b.factor_tmp[size]],
                    outputs=[b.L[size]],
                    device=device,
                    record_tape=not self._parallel_cholesky_adjoint,
                )
            if self._parallel_cholesky_adjoint:
                self._record_cholesky_adjoint(b.H[size], b.L[size], b.factor_tmp[size], size, n_arts)
            # One block per articulation stages its factor in shared memory for the serial substitutions.
            small = device.is_cuda and 16 <= size <= 48
            layout = [solver._group_to_art[size], solver._articulation_dof_start, size]
            if small:
                args = [b.L[size], b.tau, None, *layout]
            else:
                args = [b.L[size], *layout, b.tau, b.solve_tmp]
            wp.launch(
                rows_adjoint.solve_small if small else _solve_dense,
                dim=n_arts * 32 if small else n_arts,
                block_dim=32 if small else 256,
                inputs=args,
                outputs=[None, None, None, None, b.joint_qdd] if small else [b.joint_qdd],
                device=device,
                record_tape=False,
            )
            self._record_dense_solve_adjoint(b, size, n_arts, small)
        wp.launch(
            _taped_compute_velocity_predictor,
            dim=model.joint_dof_count,
            inputs=[stage_qd, solver._kinematic_dof_mask, dt, solver._dynamics_dof_active],
            outputs=[b.joint_qdd, b.v_hat],
            device=device,
        )
        if solver._free_root_joint_count:
            wp.launch(
                _taped_apply_free_root_transport_to_predictor,
                dim=solver._free_root_joint_count,
                inputs=[
                    solver._free_root_joint_indices,
                    model.joint_qd_start,
                    solver._kinematic_joint_mask,
                    stage_qd,
                    dt,
                    solver._dynamics_joint_active,
                ],
                outputs=[b.v_hat],
                device=device,
            )
        v_out = b.v_hat
        if solver._free_rigid_body_count:
            wp.copy(b.v_gyro, b.v_hat)
            wp.launch(
                _free_rigid_gyroscopic_update,
                dim=solver._free_root_joint_count,
                inputs=[
                    solver._free_root_joint_indices,
                    model.joint_qd_start,
                    model.joint_child,
                    solver._body_to_articulation,
                    solver._is_free_rigid,
                    solver._art_group_idx,
                    solver._free_root_anchor,
                    b.body_q,
                    model.body_inertia,
                    b.L[6],
                    stage_qd,
                    b.v_hat,
                    dt,
                ],
                outputs=[b.gyro_iterates, b.v_gyro],
                device=device,
            )
            v_out = b.v_gyro
        if contacts is not None or self._non_contact_max_rows() > 0:
            v_out = self._solve_dense_rows(b, state_in, control, contacts, v_out, dt)
        wp.launch(
            _taped_update_qdd_from_velocity,
            dim=model.joint_dof_count,
            inputs=[state_in.joint_qd, solver._kinematic_dof_mask, 1.0 / dt, solver._dynamics_dof_active],
            outputs=[v_out, b.joint_qdd_out],
            device=device,
        )
        if solver._free_root_joint_count:
            wp.launch(
                _taped_remove_free_root_transport_from_qdd,
                dim=solver._free_root_joint_count,
                inputs=[
                    solver._free_root_joint_indices,
                    model.joint_qd_start,
                    solver._kinematic_joint_mask,
                    state_in.joint_qd,
                    solver._dynamics_joint_active,
                ],
                outputs=[b.joint_qdd_out],
                device=device,
            )
        wp.launch(
            _taped_integrate_generalized_joints,
            dim=model.joint_count,
            inputs=[
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                solver._kinematic_joint_mask,
                model.joint_dof_dim,
                model.body_com,
                model.joint_X_c,
                state_in.joint_q,
                state_in.joint_qd,
                b.joint_qdd_out,
                dt,
                solver._rigid_body_angular_damping,
                solver._rigid_body_linear_damping,
                solver._dynamics_joint_active,
            ],
            outputs=[b.shadow_q, b.shadow_qd] if self.production_forward else [state_out.joint_q, state_out.joint_qd],
            device=device,
        )
        if self.production_forward:
            self._adopt_forward(b, state_out)
        # The production step already published both body arrays. The extra FK
        # connects body losses to the joint tape only when an output needs gradients.
        if not self.production_forward or state_out.body_q.requires_grad or state_out.body_qd.requires_grad:
            eval_fk(model, state_out.joint_q, state_out.joint_qd, state_out)
            if self.production_forward:
                wp.copy(state_out.body_q, b.forward_body_q)
                wp.copy(state_out.body_qd, b.forward_body_qd)
        self._publish_observables(b, state_in, state_out, contacts, dt, observables, stage_qd)
        self.finish_friction_patches(b, state_out, contacts, dt)
        if self.world_diagnostics:
            diagnostics = b.diagnostics()
            wp.launch(
                _flag_nonfinite_worlds,
                dim=diagnostics.flags.shape[0],
                inputs=[
                    self._world_joints[0],
                    self._world_joints[1],
                    model.joint_q_start,
                    model.joint_qd_start,
                    state_out.joint_q,
                    state_out.joint_qd,
                    int(_FORWARD_UNCONVERGED | _FORWARD_LAYOUT | _VELOCITY_LIMIT_HISTORY)
                    if self.production_forward
                    else 0,
                ],
                outputs=[diagnostics.adjoint_out, diagnostics.adjoint_in, diagnostics.flags],
                device=device,
                record_tape=False,
            )
            self._record_world_adjoint(b, state_in, state_out, control, leaving=False)
        return state_out

    def _rejected_world_flags(self) -> int:
        """Flag bits that make the leaving world-adjoint check reject a world's step (zero when none can)."""
        bits = int(_FORWARD_UNCONVERGED) if self.zero_unconverged else 0
        if self.zero_nonfinite_adjoints:
            bits |= int(_NONFINITE_ADJOINT)
        return bits

    def _record_deferred_mu_scatter(self) -> None:
        """Record where this step's ``shape_material_mu`` scatter runs when worlds can be rejected.

        Recorded just before the leaving world-adjoint check, the scatter runs right after it in the backward, once the
        check has flagged the step's rejected worlds; the scatter then skips their contacts. A shape shared by several
        worlds, such as the ground, keeps the accepted worlds' sum.
        """
        self._deferred_mu_scatter = None
        tape = wp._src.context.runtime.tape
        if not self.friction_gradients or tape is None or not self._rejected_world_flags():
            return
        launches = []
        self._deferred_mu_scatter = launches

        def scatter():
            for launch in launches:
                launch()

        tape.record_func(scatter, [self.solver.model.shape_material_mu])

    def _record_world_adjoint(
        self, b: _StepBuffers, state_in: State, state_out: State, control: Control, leaving: bool
    ) -> None:
        """Record a callback that measures, flags and optionally rejects the world adjoints of the step.

        Recorded first, it runs after the step's adjoint (``leaving``) on ``state_in``; recorded last, before it on
        ``state_out``, where it also snapshots the input and control adjoints that a rejected world gets back.
        """
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        model = self.solver.model
        diagnostics = b.diagnostics()
        joints, bodies = self._world_joints, self._world_bodies
        zero_flags = int(_FORWARD_UNCONVERGED) if self.zero_unconverged else 0
        state = state_in if leaving else state_out
        controls = (control.joint_f, control.joint_target_q, control.joint_target_qd)
        inputs = (state_in.joint_q, state_in.joint_qd, state_in.body_f, *controls)
        rejecting = zero_flags != 0 or self.zero_nonfinite_adjoints
        snapshots = b.adjoint_snapshots(inputs) if rejecting else (None,) * len(inputs)

        def grad(array):
            return None if array is None else array.grad

        def backward():
            if not leaving:
                for source, snapshot in zip(inputs, snapshots, strict=True):
                    if snapshot is not None and source.grad is not None:
                        wp.copy(snapshot, source.grad)
            wp.launch(
                _world_adjoint_norm,
                dim=diagnostics.flags.shape[0],
                inputs=[
                    joints[0],
                    joints[1],
                    bodies[0],
                    bodies[1],
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_target_q_start,
                    grad(state.joint_q),
                    grad(state.joint_qd),
                    None if leaving else grad(state.body_q),
                    None if leaving else grad(state.body_qd),
                    grad(state.body_f) if leaving else None,
                    grad(controls[0]) if leaving else None,
                    grad(controls[1]) if leaving else None,
                    grad(controls[2]) if leaving else None,
                    int(leaving and self.zero_nonfinite_adjoints),
                    int(leaving),
                    zero_flags if leaving else 0,
                    *snapshots,
                ],
                outputs=[diagnostics.adjoint_in if leaving else diagnostics.adjoint_out, diagnostics.flags],
                device=model.device,
            )

        tape.record_func(backward, [])

    def validate_contacts(self, contacts: Contacts) -> None:
        """Raise for contact configurations the differentiable step does not reproduce yet."""
        if contacts._mesh_recovery_contacts is not None:
            raise NotImplementedError("differentiable=True contacts require a collision pipeline without mesh recovery")
        if contacts.vmm_enabled:
            raise NotImplementedError("differentiable=True contacts require virtual_memory_buffers=False")

    def _solve_dense_rows(
        self,
        b: _StepBuffers,
        state_in: State,
        control: Control,
        contacts: Contacts | None,
        v_hat: wp.array,
        dt: float,
    ) -> wp.array:
        """Drive, limit and contact rows in one dense system, and fixed-iteration PGS with every iterate stored."""
        # Deferred: the solver module imports this one.
        from .solver_steel import (  # noqa: PLC0415
            _CONTACT_BUILD_THREAD_CAP,
            _ROW_SLOT_UNBOUNDED,
            _clear_row_allocation,
            _finalize_constraint_status,
        )

        solver = self.solver
        model = solver.model
        device = model.device
        # Every contact row takes a dense slot, including free-body rows the default budgets as matrix-free.
        c = b.contact_buffers(contacts)
        max_rows = c.max_rows
        if wp._src.context.runtime.tape is not None:
            # The step's intermediate adjoints start at zero, so a backward needs only the user arrays zeroed.
            c.gradients.zero()
        has_contacts = contacts is not None
        c.count.zero_()
        for src, dst in (
            ()
            if not has_contacts
            else (
                (contacts.rigid_contact_count, c.count),
                (contacts.rigid_contact_point0, c.point0),
                (contacts.rigid_contact_point1, c.point1),
                (contacts.rigid_contact_normal, c.normal),
                (contacts.rigid_contact_shape0, c.shape0),
                (contacts.rigid_contact_shape1, c.shape1),
                (contacts.rigid_contact_margin0, c.margin0),
                (contacts.rigid_contact_margin1, c.margin1),
            )
        ):
            wp.copy(dst, src)
        threads = min(c.capacity, _CONTACT_BUILD_THREAD_CAP)

        # Topology: integer bookkeeping, frozen for the derivative and kept off the tape.
        wp.launch(
            _clear_row_allocation,
            dim=solver._world_count,
            outputs=[
                c.slot_counter,
                c.dense_world_flag,
                self.status.row_dropped_all,
                self.status.dense_first_rejected_slot,
                c.mf_slot_counter,
                c.mf_first_rejected,
                c.propagation_slot_counter,
                c.propagation_first_rejected,
                self.status.cross_world_contacts,
            ],
            device=device,
            record_tape=False,
        )
        # Free-body contacts reserve matrix-free slots first and take dense rows after the articulated ones,
        # the order in which the matrix-free kernel sweeps the two families.
        free_rows = int(solver._has_free_rigid_bodies)
        ordered = int(solver._ordered_rows)
        rows = c.rows
        for size in solver._size_groups:
            wp.launch(
                implicit_mf.mf_zero_active_art_rows,
                dim=(solver._n_arts_by_size[size], rows),
                inputs=[c.prev_row_count, solver._group_to_art[size], solver._art_to_world, size],
                outputs=[c.J[size]],
                device=device,
                record_tape=False,
            )
        if not self._skip_dense_C:
            for mat in (c.C, *c.C_chain):
                wp.launch(
                    implicit_mf.mf_zero_active_mat_rows,
                    dim=(solver._world_count, rows, rows),
                    inputs=[c.prev_row_count],
                    outputs=[mat],
                    device=device,
                    record_tape=False,
                )
            for vec in (c.diag, *c.diag_chain, c.rhs, *c.rhs_chain):
                wp.launch(
                    implicit_mf.mf_zero_active_world_rows,
                    dim=(solver._world_count, rows),
                    inputs=[c.prev_row_count],
                    outputs=[vec],
                    device=device,
                    record_tape=False,
                )
        # The default reserves drive rows, then joint-limit rows, then velocity-limit rows, ahead of the contacts.
        drives = solver._has_drive_rows
        if drives:
            self._reserve_drive_rows(c, state_in, control)
        if solver._mimic_count:
            self._reserve_mimic_rows(c, state_in.joint_q)
        if solver._connect_count:
            self._build_closure_rows(b, c, state_in)
        if solver._enable_joint_limits:
            self._reserve_joint_limit_rows(c, state_in.joint_q, v_hat, dt)
        if solver._enable_joint_velocity_limits:
            self._reserve_velocity_limit_rows(c, v_hat)
        patches = solver._friction_anchors_enabled and has_contacts
        if patches:
            self._build_friction_patches(b, c, state_in, contacts, dt)
        wp.launch(
            allocate_world_contact_slots,
            dim=threads,
            inputs=[
                c.count,
                threads,
                c.shape0,
                c.shape1,
                c.point0,
                c.point1,
                c.normal,
                c.margin0,
                c.margin1,
                b.body_q,
                model.shape_body,
                solver._body_to_articulation,
                solver._art_to_world,
                solver._articulation_response_dof_count,
                model.body_flags,
                solver._body_has_response_dofs,
                solver._dummy_is_free_rigid if solver._is_free_rigid is None else solver._is_free_rigid,
                free_rows,
                0,
                0,
                None,
                0,
                max_rows,
                solver._free_body_constraint_max,
                solver._propagation_max_constraints,
                solver._articulation_model_world,
                solver._contact_gap_limit,
                solver._friction_gap,
                solver._friction_patches.view,
                solver._angular_status,
                free_rigid_friction_modes(solver),
                solver._free_rigid_mu_torsional,
                solver._free_rigid_mu_rolling,
                solver._articulated_mu_rolling,
                ordered,
                solver._no_torsion_radius,
                0,
                None,
            ],
            outputs=[
                c.world,
                c.slot,
                c.art_a,
                c.art_b,
                c.slots_needed,
                c.slot_counter,
                c.path,
                c.mf_slot_counter,
                c.propagation_slot_counter,
                c.dense_world_flag,
                self.status.row_dropped_dense,
                self.status.row_dropped_mf,
                self.status.row_dropped_propagation,
                self.status.dense_first_rejected_slot,
                c.mf_first_rejected,
                c.propagation_first_rejected,
                self.status.cross_world_contacts,
            ],
            device=device,
            record_tape=False,
        )
        if ordered and has_contacts:
            self._assign_slots_by_world(c, contacts)
        wp.launch(
            finalize_world_constraint_counts,
            dim=solver._world_count,
            inputs=[c.slot_counter, max_rows, 3, self.status.dense_first_rejected_slot],
            outputs=[c.row_count],
            device=device,
            record_tape=False,
        )
        if free_rows:
            wp.launch(
                finalize_mf_constraint_counts,
                dim=solver._world_count,
                inputs=[c.mf_slot_counter, solver._free_body_constraint_max, 3, c.mf_first_rejected],
                outputs=[c.mf_row_count],
                device=device,
                record_tape=False,
            )
            c.appended_first_rejected.fill_(_ROW_SLOT_UNBOUNDED)
            wp.launch(
                _append_free_body_rows,
                dim=c.capacity,
                inputs=[c.count, c.world, c.row_count, max_rows, c.slots_needed],
                outputs=[c.path, c.slot, self.status.row_dropped_dense, c.appended_first_rejected],
                device=device,
                record_tape=False,
            )
            wp.launch(
                _finalize_appended_rows,
                dim=solver._world_count,
                inputs=[c.mf_row_count, c.appended_first_rejected, max_rows],
                outputs=[c.row_count],
                device=device,
                record_tape=False,
            )
            if solver._has_rigid_body_velocity_limits:
                self._reserve_rigid_velocity_limit_rows(c, v_hat)
        # The production forward reports the default step's row losses; this layout's go to FORWARD_LAYOUT.
        wp.launch(
            _finalize_constraint_status,
            dim=0 if self.production_forward else solver._world_count + 1,
            inputs=[
                c.slot_counter,
                c.mf_slot_counter,
                c.propagation_slot_counter,
                self.status.row_dropped_all,
                self.status.cross_world_contacts,
                c.count,
                contacts._reduction_overflow if has_contacts else solver._dummy_contact_count,
                max_rows,
                max_rows,
                solver._free_body_constraint_max,
                solver._free_body_constraint_max,
                solver._propagation_max_constraints,
                solver._propagation_max_constraints,
                contacts.rigid_contact_max if has_contacts else 0,
                int(contacts.rigid_contact_shape0.shape[0]) if has_contacts else 0,
                contacts.rigid_contact_max if has_contacts else 0,
                int(solver._has_responding_global),
                solver.constraint_overflow,
                solver._overflow_causes,
            ],
            device=device,
            record_tape=False,
        )

        if solver._enable_joint_limits:
            wp.launch(
                self._ordered(_joint_limit_gap),
                dim=(solver._world_count, max_rows),
                inputs=[
                    c.row_count,
                    c.row_type,
                    c.limit_coordinate,
                    c.limit_dof,
                    state_in.joint_q,
                    model.joint_limit_lower,
                    model.joint_limit_upper,
                ],
                outputs=[c.phi],
                device=device,
            )
        self._contact_rows(b, c, contacts, c.forward_route, patches)
        if patches:
            self._link_patch_rows(c, contacts)
        if solver._contact_torsion_enabled and has_contacts:
            if self.production_forward:
                self._gather_torsion_rows(b, c)
            else:
                self._append_torsion_rows(b, c, contacts)
        all_rows = c.row_count
        if self.backward_contact_band is not None and has_contacts:
            all_rows = self._append_band_rows(b, c, contacts)
            if patches:
                # Band rows belong to no patch region: each is its own ring.
                wp.launch(
                    _label_band_rings,
                    dim=(solver._world_count, c.rows),
                    inputs=[c.row_count, all_rows],
                    outputs=[c.ring],
                    device=device,
                    record_tape=False,
                )
        rows = c.rows

        def hinv_jt():
            for size in solver._size_groups:
                wp.launch(
                    rows_adjoint.hinv_jt_kernel(rows_adjoint.solve_capacity(size)),
                    dim=(solver._n_arts_by_size[size], rows),
                    inputs=[b.L[size], c.J[size], solver._group_to_art[size], solver._art_to_world, all_rows, size],
                    outputs=[c.Y[size]],
                    device=device,
                    record_tape=False,
                )

        hinv_jt()
        for size in solver._size_groups:
            self._record_hinv_jt_adjoint(b.L[size], c.J[size], c.Y[size], all_rows, size)
        last = len(solver._size_groups) - 1
        for group, size in enumerate(solver._size_groups):
            n_arts = solver._n_arts_by_size[size]
            if self._skip_dense_C:
                world_group_start, world_groups = self.world_groups_by_size[size]
                diag_in = c.diag_chain[group - 1] if group > 0 else None
                diag_out = c.diag if group == last else c.diag_chain[group]
                wp.launch(
                    implicit_mf.delassus_diag_ordered,
                    dim=(solver._world_count, rows),
                    inputs=[c.J[size], c.Y[size], world_group_start, world_groups, all_rows, size, diag_in],
                    outputs=[diag_out],
                    device=device,
                    record_tape=False,
                )
                self._record_delassus_diag_adjoint(c.J[size], c.Y[size], all_rows, size, diag_in, diag_out)
                continue
            if solver._ordered_rows:
                # A world's articulations add in a fixed order, so repeated steps are bitwise identical. Each size
                # group adds onto the previous group's sums in a new array, so no launch reads what it writes.
                world_group_start, world_groups = self.world_groups_by_size[size]
                C_in = c.C_chain[group - 1] if group > 0 else None
                diag_in = c.diag_chain[group - 1] if group > 0 else None
                C_out = c.C if group == last else c.C_chain[group]
                diag_out = c.diag if group == last else c.diag_chain[group]
                wp.launch(
                    _delassus_dense_ordered,
                    dim=(solver._world_count, rows, rows),
                    inputs=[c.J[size], c.Y[size], world_group_start, world_groups, all_rows, size, C_in, diag_in],
                    outputs=[C_out, diag_out],
                    device=device,
                    record_tape=False,
                )
                if self._matrix_free_implicit:
                    self._record_delassus_diag_adjoint(c.J[size], c.Y[size], all_rows, size, diag_in, diag_out)
                else:
                    self._record_delassus_adjoint(c.J[size], c.Y[size], all_rows, size, C_in, diag_in, C_out, diag_out)
                continue
            wp.launch(
                _delassus_dense,
                dim=(n_arts, rows, rows),
                inputs=[
                    c.J[size],
                    c.Y[size],
                    solver._group_to_art[size],
                    solver._art_to_world,
                    all_rows,
                    size,
                    rows,
                    n_arts,
                ],
                outputs=[c.C, c.diag],
                device=device,
                record_tape=not self._matrix_free_implicit,
            )
            if self._matrix_free_implicit:
                self._record_delassus_diag_adjoint(c.J[size], c.Y[size], all_rows, size, None, c.diag)
        if self._matrix_free_implicit:
            wp.launch(
                implicit_mf.copy_row_array,
                dim=(solver._world_count, rows),
                inputs=[all_rows, c.diag],
                outputs=[c.diag_raw],
                device=device,
                record_tape=False,
            )
        wp.launch(
            _world_diag_cfm,
            dim=solver._world_count,
            inputs=[all_rows, c.row_type, solver._cfm],
            outputs=[c.diag],
            device=device,
        )
        if drives:
            wp.launch(
                _taped_compute_physx_pgs_drive_desc,
                dim=solver._world_count * rows,
                inputs=[
                    c.row_count,
                    rows,
                    c.row_type,
                    c.diag,
                    c.target_velocity,
                    c.drive_stiffness,
                    c.drive_damping,
                    c.drive_geom_error,
                    c.drive_max_force,
                    dt,
                ],
                outputs=[c.drive_bias, c.drive_velocity_scale, c.drive_impulse_scale, c.drive_max_impulse],
                device=device,
            )
        wp.launch(
            _world_row_bias,
            dim=solver._world_count,
            inputs=[
                all_rows,
                c.phi,
                c.row_type,
                c.target_velocity,
                solver._baumgarte,
                solver._friction_anchor_beta,
                solver._contact_speculative_scale,
                solver._contact_w,
                dt,
            ],
            outputs=[c.rhs_bias, c.row_w],
            device=device,
        )
        if drives:
            # The force-drive update reads J v from the residual; the drive target enters through drive_bias.
            wp.launch(
                _clear_drive_row_bias,
                dim=(solver._world_count, rows),
                inputs=[c.row_count, c.row_type],
                outputs=[c.rhs_bias],
                device=device,
            )
        # A world's articulations add in a fixed order, one thread per row; each size group adds onto the previous
        # group's sums in a new array, so no launch reads what it writes.
        for group, size in enumerate(solver._size_groups):
            world_group_start, world_groups = self.world_groups_by_size[size]
            rhs_in = c.rhs_chain[group - 1] if group > 0 else c.rhs_bias
            rhs_out = c.rhs if group == last else c.rhs_chain[group]
            wp.launch(
                _rhs_accum_world_par_row,
                dim=(solver._world_count, rows),
                inputs=[
                    all_rows,
                    world_group_start,
                    world_groups,
                    solver._group_to_art[size],
                    solver._articulation_dof_start,
                    v_hat,
                    c.J[size],
                    size,
                    rows,
                    rhs_in,
                ],
                outputs=[rhs_out],
                device=device,
                record_tape=False,
            )
            self._record_rhs_adjoint(c.J[size], v_hat, all_rows, size, rhs_in, rhs_out)

        rhs = c.rhs_restituted
        row_w = c.row_w_restituted
        wp.launch(
            _dense_contact_restitution,
            dim=(solver._world_count, rows),
            inputs=[
                all_rows,
                c.phi,
                solver._baumgarte,
                c.row_type,
                c.row_rebound_velocity,
                c.row_max_depenetration,
                c.rhs,
                c.row_w,
                dt,
                solver._contact_speculative_scale,
            ],
            outputs=[c.rhs_restituted, c.row_w_restituted],
            device=device,
        )

        # Fixed-iteration PGS; iteration k reads impulses[k] and writes impulses[k + 1] once.
        if not self.production_forward:
            c.impulses[0].zero_()
        friction_start = solver._friction_start_iteration(solver._iterations)
        torsion = solver._contact_torsion_enabled
        velocity_limits = solver._enable_joint_velocity_limits or solver._has_rigid_body_velocity_limits
        iterations = solver._iterations
        is_cuda = wp.get_device(device).is_cuda
        if self.pgs_adjoint in ("implicit", "barrier"):
            self._validate_implicit(drives)
        if self.production_forward:
            self._gather_forward_impulses(b, c, contacts, v_hat, rhs, dt)
            if self.world_diagnostics:
                self._check_forward_residual(b, c, rhs, row_w)
            iterations = 0
            first_taped = 0
        elif self.pgs_adjoint == "unrolled":
            first_taped = 0
        elif self.pgs_adjoint == "truncated":
            first_taped = max(iterations - self.pgs_truncate, 0)
        elif self.pgs_adjoint in ("implicit", "barrier"):
            first_taped = iterations
        else:
            raise ValueError(f"unknown pgs_adjoint {self.pgs_adjoint!r}")
        for k in range(iterations):
            record = k >= first_taped
            # A sweep is the contact and limit rows, then the torsion rows, then the velocity-limit rows,
            # each pass writing the next one's input.
            torsion_out = c.velocity_limit_input[k] if velocity_limits else c.impulses[k + 1]
            sweep_out = c.torsion_input[k] if torsion else torsion_out
            tiled = self._tiled_sweeps and not record and is_cuda
            wp.launch(
                _dense_pgs_sweep_tiled if tiled else _dense_pgs_sweep,
                dim=(solver._world_count, TILE_LANES) if tiled else solver._world_count,
                block_dim=TILE_LANES if tiled else 256,
                inputs=[
                    c.row_count,
                    c.diag,
                    c.C,
                    rhs,
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    row_w,
                    int(solver._regularization_enabled),
                    solver._relaxation,
                    int(k < friction_start),
                    _sweep_patches(solver, patches),
                    c.ring,
                    c.drive_bias,
                    c.drive_velocity_scale,
                    c.drive_impulse_scale,
                    c.drive_max_impulse,
                    c.impulses[k],
                ],
                outputs=[c.residuals[k], c.pair_load[k] if patches else c.pair_load_dummy, sweep_out],
                device=device,
                record_tape=record,
            )
            if torsion:
                wp.launch(
                    _dense_torsion_sweep,
                    dim=solver._world_count,
                    inputs=[
                        c.row_count,
                        c.row_type,
                        c.row_parent,
                        c.torsion_group,
                        c.torsion_radius,
                        c.row_mu,
                        c.diag,
                        c.C,
                        rhs,
                        solver._relaxation,
                        int(k < friction_start),
                        c.torsion_input[k],
                    ],
                    outputs=[
                        c.torsion_load[k],
                        c.torsion_sliding[k],
                        c.torsion_scale[k],
                        c.torsion_scaled_sliding[k],
                        c.torsion_residuals[k],
                        torsion_out,
                    ],
                    device=device,
                    record_tape=record,
                )
            if velocity_limits:
                wp.launch(
                    _dense_velocity_limit_sweep,
                    dim=solver._world_count,
                    inputs=[c.row_count, c.row_type, c.diag, c.C, rhs, 0, c.velocity_limit_input[k]],
                    outputs=[c.velocity_limit_residuals[k], c.impulses[k + 1]],
                    device=device,
                    record_tape=record,
                )
        if all_rows is not c.row_count:
            # Band rows carry no forward impulse.
            wp.launch(
                _zero_band_impulses,
                dim=(solver._world_count, rows),
                inputs=[c.row_count, all_rows],
                outputs=[c.impulses[-1]],
                device=device,
                record_tape=False,
            )
        if self.pgs_adjoint == "implicit":
            self._record_implicit_adjoint(b, c, all_rows, rhs, row_w)
        elif self.pgs_adjoint == "barrier":
            self._record_barrier_adjoint(b, c, all_rows, rhs, row_w, dt)
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            use_custom_adj = self._ordered_impulse_adjoint
            wp.launch(
                _apply_impulses_world_par_dof,
                dim=n_arts * size,
                inputs=[
                    solver._group_to_art[size],
                    solver._art_to_world,
                    solver._articulation_dof_start,
                    size,
                    n_arts,
                    all_rows,
                    c.Y[size],
                    c.impulses[-1],
                    v_hat,
                ],
                outputs=[c.v_out],
                device=device,
                record_tape=not use_custom_adj,
            )
            if use_custom_adj:
                self._record_apply_impulses_adjoint(c.Y[size], c.impulses[-1], all_rows, size, v_hat, c.v_out)
        wp.copy(c.prev_row_count, all_rows)
        pool = c.shared_row_grad_pool
        tape = wp._src.context.runtime.tape
        if pool is not None and tape is not None:

            def _prepare_row_backward():
                pool.zero_active(solver)
                wp.copy(pool.prev_row_count, all_rows)
                if c.y_is_shared:
                    hinv_jt()

            tape.record_func(_prepare_row_backward, [])
        return c.v_out

    def _record_gather_joint_frames_adjoint(self, b: _StepBuffers) -> None:
        """Record the fixed-order adjoint of the joints' gathered parent poses and solve origins."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        model = self.solver.model

        def backward():
            wp.launch(
                _gather_joint_frames_adjoint,
                dim=max(model.body_count, model.articulation_count),
                inputs=[
                    self.body_child_start,
                    self.body_child_joints,
                    model.articulation_start,
                    b.joint_parent_q.grad,
                    b.joint_origin.grad,
                    model.body_count,
                    model.articulation_count,
                ],
                outputs=[b.body_q.grad, b.articulation_origin.grad],
                device=model.device,
            )

        tape.record_func(backward, [b.body_q, b.articulation_origin, b.joint_parent_q, b.joint_origin])

    def _record_project_tau_adjoint(self, inputs: list, tau: wp.array) -> None:
        """Record the atomic-free adjoint of the per-DOF joint torque projection."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        (
            dof_joint,
            joint_type,
            joint_child,
            q_start,
            qd_start,
            joint_f,
            joint_q,
            joint_qd,
            stiffness,
            rest_q,
            damping,
            joint_S_s,
            body_fnet_s,
        ) = inputs
        model = self.solver.model
        device = model.device

        def grad(array):
            return None if array is None else array.grad

        def backward():
            wp.launch(
                rows_adjoint.project_tau_adjoint_dof,
                dim=model.joint_dof_count,
                inputs=[
                    dof_joint,
                    joint_type,
                    joint_child,
                    q_start,
                    qd_start,
                    joint_q,
                    joint_qd,
                    stiffness,
                    rest_q,
                    damping,
                    body_fnet_s,
                    tau.grad,
                ],
                outputs=[
                    grad(joint_f),
                    grad(joint_q),
                    grad(joint_qd),
                    grad(stiffness),
                    grad(rest_q),
                    grad(damping),
                    joint_S_s.grad,
                ],
                device=device,
            )
            wp.launch(
                rows_adjoint.project_tau_adjoint_joint,
                dim=model.joint_count,
                inputs=[joint_child, qd_start, joint_S_s, tau.grad],
                outputs=[body_fnet_s.grad],
                device=device,
            )

        tape.record_func(backward, [a for a in (*inputs, tau) if isinstance(a, wp.array) and a.grad is not None])

    def _record_crba_adjoint(self, b: _StepBuffers, size: int, n_arts: int) -> None:
        """Record the atomic-free adjoint of one size group's generalized mass matrix."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        H, crba_body, crba_dofs = b.H[size], self.crba_body[size], self.crba_dofs[size]

        def backward():
            dof_start, dof_entries, body_start, body_entries = self.crba_gathers[size]
            wp.launch(
                rows_adjoint.crba_adjoint_dof,
                dim=(n_arts, size),
                inputs=[
                    solver._group_to_art[size],
                    solver._articulation_dof_start,
                    dof_start,
                    dof_entries,
                    crba_body,
                    crba_dofs,
                    b.joint_S_s,
                    b.body_I_c,
                    b.drive_K,
                    size,
                    H.grad,
                ],
                outputs=[b.joint_S_s.grad, b.drive_K.grad],
                device=device,
            )
            wp.launch(
                rows_adjoint.crba_adjoint_body,
                dim=solver.model.body_count,
                inputs=[
                    body_start,
                    body_entries,
                    crba_dofs,
                    b.joint_S_s,
                    size,
                    H.grad,
                ],
                outputs=[b.body_I_c.grad],
                device=device,
            )

        tape.record_func(backward, [b.joint_S_s, b.body_I_c, H])

    def _record_dense_solve_adjoint(self, b: _StepBuffers, size: int, n_arts: int, small: bool) -> None:
        """Record the atomic-free adjoint of one size group's qdd = H^-1 tau into tau and the Cholesky factor."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        scratch = self._solve_adjoint_scratch.get(size)
        if scratch is None:
            scratch = tuple(wp.zeros((n_arts, size), dtype=wp.float32, device=device) for _ in range(4))
            self._solve_adjoint_scratch[size] = scratch
        Z, X, Wt, U = scratch
        L = b.L[size]

        def backward():
            wp.launch(
                rows_adjoint.solve_small if small else rows_adjoint.dense_solve_adjoint_rows,
                dim=n_arts * 32 if small else n_arts,
                block_dim=32 if small else 256,
                inputs=[L, b.tau, b.joint_qdd.grad, solver._group_to_art[size], solver._articulation_dof_start, size],
                outputs=[Z, X, Wt, U, b.tau.grad],
                device=device,
            )
            wp.launch(
                rows_adjoint.dense_solve_adjoint_factor,
                dim=(n_arts, size, size),
                inputs=[Z, X, Wt, U],
                outputs=[L.grad],
                device=device,
            )

        tape.record_func(backward, [L, b.tau, b.joint_qdd])

    def _record_composite_inertia_adjoint(self, b: _StepBuffers) -> None:
        """Record the composite inertia's adjoint: each body's spatial inertia collects its ancestors' adjoints."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        model = self.solver.model
        ancestor_start, ancestors = self.composite_lists[2:]

        def backward():
            wp.launch(
                rows_adjoint.composite_inertia_adjoint,
                dim=model.body_count,
                inputs=[ancestor_start, ancestors, b.body_I_c.grad],
                outputs=[b.body_I_s.grad],
                device=model.device,
            )

        tape.record_func(backward, [b.body_I_s, b.body_I_c])

    def _record_hinv_jt_adjoint(self, L: wp.array, J: wp.array, Y: wp.array, row_count: wp.array, size: int) -> None:
        """Record the atomic-free adjoint of Y = H^-1 J^T into J and the Cholesky factor."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        scratch = self._hinv_adjoint_scratch.get(size)
        if scratch is None or scratch[0].shape != Y.shape:
            scratch = tuple(wp.zeros(Y.shape, dtype=wp.float32, device=device) for _ in range(3))
            self._hinv_adjoint_scratch[size] = scratch
        U, Wt, Z = scratch
        group_to_art, art_to_world = solver._group_to_art[size], solver._art_to_world

        def backward():
            wp.launch(
                rows_adjoint.hinv_jt_adjoint_rows,
                dim=(Y.shape[0], Y.shape[1]),
                inputs=[L, Y, Y.grad, group_to_art, art_to_world, row_count, size],
                outputs=[U, Wt, Z, J.grad],
                device=device,
            )
            wp.launch(
                rows_adjoint.hinv_jt_adjoint_factor,
                dim=(Y.shape[0], size, size),
                inputs=[Y, U, Wt, Z, group_to_art, art_to_world, row_count],
                outputs=[L.grad],
                device=device,
            )

        tape.record_func(backward, [L, J, Y])

    def _record_delassus_adjoint(self, J, Y, row_count, size, C_in, diag_in, C_out, diag_out) -> None:
        """Record the atomic-free adjoint of one size group's ordered Delassus sum."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        group_to_art, art_to_world = solver._group_to_art[size], solver._art_to_world

        def backward():
            wp.launch(
                rows_adjoint.delassus_adjoint_jy,
                dim=J.shape,
                inputs=[J, Y, group_to_art, art_to_world, row_count, size, C_out.grad, diag_out.grad],
                outputs=[J.grad, Y.grad],
                device=device,
            )
            if C_in is not None:
                wp.launch(
                    rows_adjoint.chain_adjoint,
                    dim=C_out.shape,
                    inputs=[row_count, C_out.grad, diag_out.grad],
                    outputs=[C_in.grad, diag_in.grad],
                    device=device,
                )

        tape.record_func(backward, [J, Y, C_out, diag_out])

    def _record_dense_contact_jacobian_adjoint(self, b, c, route, pt0, pt1, nrm, size: int, patches: bool) -> None:
        """Record contact-parallel early-skip adjoint of _dense_contact_jacobian (geom_deriv=False)."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        model = solver.model
        device = model.device
        J_group = c.J[size]
        fmodes = free_rigid_friction_modes(solver)
        shared = int(solver._contact_shared_anchor)
        fric_shared = int(solver._contact_friction_shared_anchor)
        p_int = int(patches)
        patch_pa = c.patch_view.point_a if patches else c.patch_local_a
        patch_pb = c.patch_view.point_b if patches else c.patch_local_b
        patch_pa_bar = patch_pa.grad if patches else None
        patch_pb_bar = patch_pb.grad if patches else None

        def backward():
            wp.launch(
                _dense_contact_jacobian_adj,
                dim=c.capacity,
                inputs=[
                    c.count,
                    pt0,
                    pt1,
                    nrm,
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
                    self.body_dof_chain,
                    b.joint_S_s,
                    model.shape_body,
                    b.body_q,
                    shared,
                    fmodes,
                    solver._free_rigid_mu_torsional,
                    solver._free_rigid_mu_rolling,
                    fric_shared,
                    p_int,
                    patch_pa,
                    patch_pb,
                    c.patch_local_a,
                    c.patch_local_b,
                    c.patch_q0,
                    J_group.grad,
                ],
                outputs=[
                    b.body_q.grad,
                    b.articulation_origin.grad,
                    b.joint_S_s.grad,
                    patch_pa_bar,
                    patch_pb_bar,
                ],
                device=device,
            )

        arrays = [b.body_q, b.articulation_origin, b.joint_S_s, J_group]
        if patches:
            if patch_pa.grad is not None:
                arrays.append(patch_pa)
            if patch_pb.grad is not None:
                arrays.append(patch_pb)
        tape.record_func(backward, arrays)

    def _record_rhs_adjoint(self, J, v_hat, row_count, size, rhs_in, rhs_out) -> None:
        """Record the atomic-free adjoint of one size group's ordered rhs = rhs_in + J v_hat."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        group_to_art, art_to_world = solver._group_to_art[size], solver._art_to_world
        dof_start = solver._articulation_dof_start

        def backward():
            wp.launch(
                rows_adjoint.rhs_adjoint_j,
                dim=J.shape,
                inputs=[group_to_art, art_to_world, dof_start, row_count, v_hat, size, rhs_out.grad],
                outputs=[J.grad],
                device=device,
            )
            wp.launch(
                rows_adjoint.rhs_adjoint_v,
                dim=(J.shape[0], size),
                inputs=[group_to_art, art_to_world, dof_start, row_count, J, rhs_out.grad],
                outputs=[v_hat.grad],
                device=device,
            )
            if rhs_in is not None:
                wp.launch(
                    rows_adjoint.pass_through_adjoint,
                    dim=rhs_out.shape,
                    inputs=[row_count, rhs_out.grad],
                    outputs=[rhs_in.grad],
                    device=device,
                )

        arrays = [J, v_hat, rhs_out] if rhs_in is None else [J, v_hat, rhs_in, rhs_out]
        tape.record_func(backward, arrays)

    def _record_apply_impulses_adjoint(self, Y, impulses, row_count, size, v_hat, v_out) -> None:
        """Record the atomic-free adjoint of one size group's v_out = v_hat + Y impulses."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        group_to_art, art_to_world = solver._group_to_art[size], solver._art_to_world
        dof_start = solver._articulation_dof_start
        world_group_start, world_groups = self.world_groups_by_size[size]

        def backward():
            wp.launch(
                rows_adjoint.apply_impulses_adjoint_dof,
                dim=(Y.shape[0], size),
                inputs=[group_to_art, art_to_world, dof_start, row_count, impulses, v_out.grad, size],
                outputs=[Y.grad, v_hat.grad],
                device=device,
            )
            wp.launch(
                rows_adjoint.apply_impulses_adjoint_rows,
                dim=impulses.shape,
                inputs=[world_group_start, world_groups, group_to_art, dof_start, row_count, Y, v_out.grad, size],
                outputs=[impulses.grad],
                device=device,
            )

        tape.record_func(backward, [Y, impulses, v_hat, v_out])

    def _record_cholesky_adjoint(self, H: wp.array, L: wp.array, tmp: wp.array, n: int, n_arts: int) -> None:
        """Record the parallel Cholesky adjoint on the active tape."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        device = self.solver.model.device

        def backward():
            wp.launch(cholesky_adjoint_phi, dim=(n_arts, n, n), inputs=[L, L.grad, n], outputs=[tmp], device=device)
            wp.launch(cholesky_adjoint_left, dim=(n_arts, n), inputs=[L, n], outputs=[tmp], device=device)
            wp.launch(cholesky_adjoint_right, dim=(n_arts, n), inputs=[L, n], outputs=[tmp], device=device)
            wp.launch(
                cholesky_adjoint_scatter, dim=(n_arts, n, n), inputs=[tmp], outputs=[H.grad, L.grad], device=device
            )

        tape.record_func(backward, [H, L])

    def _validate_implicit(self, drives: bool) -> None:
        """Raise for forward laws the implicit adjoint does not linearize; rows that only appear at runtime poison their world."""
        if drives:
            raise NotImplementedError(f"pgs_adjoint={self.pgs_adjoint!r} requires no PhysX drive rows")

    def _record_delassus_diag_adjoint(self, J, Y, row_count, size, diag_in, diag_out) -> None:
        """Record the atomic-free adjoint of diagonal-only Delassus diag = diag_in + diag(J Y^T)."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        group_to_art, art_to_world = solver._group_to_art[size], solver._art_to_world

        def backward():
            wp.launch(
                implicit_mf.delassus_diag_adjoint_jy,
                dim=J.shape,
                inputs=[J, Y, group_to_art, art_to_world, row_count, size, diag_out.grad],
                outputs=[J.grad, Y.grad],
                device=device,
            )
            if diag_in is not None:
                wp.launch(
                    implicit_mf.diag_chain_adjoint,
                    dim=diag_out.shape,
                    inputs=[row_count, diag_out.grad],
                    outputs=[diag_in.grad],
                    device=device,
                )

        arrays = [J, Y, diag_out] if diag_in is None else [J, Y, diag_in, diag_out]
        tape.record_func(backward, arrays)

    def _ensure_mf_implicit_scratch(self, rows: int) -> dict:
        """Allocate solver-level scratch for the matrix-free + compact-LU implicit adjoint (no (B, m, m))."""
        if self._mf_implicit_scratch is not None and self._mf_implicit_scratch["rows"] == rows:
            return self._mf_implicit_scratch
        solver = self.solver
        device = solver.model.device
        worlds = solver._world_count
        compact_m = min(rows, int(implicit_mf.COMPACT_MAX))
        art_vec = {
            size: wp.zeros((solver._n_arts_by_size[size], size), dtype=wp.float32, device=device)
            for size in solver._size_groups
        }
        art_vec2 = {
            size: wp.zeros((solver._n_arts_by_size[size], size), dtype=wp.float32, device=device)
            for size in solver._size_groups
        }
        scratch = {
            "rows": rows,
            "compact_m": compact_m,
            "w": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
            "row_class": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
            "alpha_buf": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
            "active_rows": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
            "row_to_active": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
            "active_count": wp.zeros(worlds, dtype=wp.int32, device=device),
            "unsupported_flag": wp.zeros(worlds, dtype=wp.int32, device=device),
            "singular_flag": wp.zeros(worlds, dtype=wp.int32, device=device),
            "rank_def_flag": wp.zeros(worlds, dtype=wp.int32, device=device),
            "u_full": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
            "b_bar": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
            "C_small": wp.zeros((worlds, compact_m, compact_m), dtype=wp.float32, device=device),
            "M_small": wp.zeros((worlds, compact_m, compact_m), dtype=wp.float32, device=device),
            "perm_small": wp.zeros((worlds, compact_m), dtype=wp.int32, device=device),
            "row_scale_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "q_tau_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "rz_tau_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "col_norms_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "ref_norms_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "u_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "z_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "r_small": wp.zeros((worlds, compact_m), dtype=wp.float32, device=device),
            "art_vec": art_vec,
            "art_vec2": art_vec2,
        }
        if rows > int(implicit_mf.COMPACT_MAX):
            K = int(implicit_mf.GMRES_K)
            scratch.update(
                {
                    "gmres_active_count": wp.zeros(worlds, dtype=wp.int32, device=device),
                    "island_count": wp.zeros(worlds, dtype=wp.int32, device=device),
                    "island_parent": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                    "island_id": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                    "island_rows": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                    "island_offsets": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                    "island_sizes": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                    "V": wp.zeros((worlds, K + 1, rows), dtype=wp.float32, device=device),
                    "H": wp.zeros((worlds, K + 1, K), dtype=wp.float32, device=device),
                    "g_rhs": wp.zeros((worlds, K + 1), dtype=wp.float32, device=device),
                    "y_coeff": wp.zeros((worlds, K), dtype=wp.float32, device=device),
                    "beta_buf": wp.zeros(worlds, dtype=wp.float32, device=device),
                    "b_norm_buf": wp.zeros(worlds, dtype=wp.float32, device=device),
                    "converged": wp.zeros(worlds, dtype=wp.int32, device=device),
                    "x_tmp": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                    "z_tmp": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                    "q_tmp": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                    "y_tmp": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                    "r_large": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                    "delta_large": wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                }
            )
        self._mf_implicit_scratch = scratch
        return scratch

    def _mf_matvec_C_add(
        self,
        c: _ContactBuffers,
        all_rows: wp.array,
        vec: wp.array,
        out_row: wp.array,
        scratch: dict,
        J: dict | None = None,
        Y: dict | None = None,
    ) -> None:
        """out_row += C vec = sum_g J_g (Y_g^T vec), matrix-free in O(m * n_dofs); ``J``, ``Y`` default to ``c``'s."""
        J = c.J if J is None else J
        Y = c.Y if Y is None else Y
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.rows
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            art_vec = scratch["art_vec"][size]
            world_group_start, world_groups = self.world_groups_by_size[size]
            wp.launch(
                implicit_mf.mf_art_dot_rows,
                dim=(n_arts, size),
                inputs=[
                    Y[size],
                    vec,
                    solver._group_to_art[size],
                    solver._art_to_world,
                    all_rows,
                    0,
                    scratch["active_count"],
                ],
                outputs=[art_vec],
                device=device,
                record_tape=False,
            )
            wp.launch(
                implicit_mf.mf_row_dot_art_add,
                dim=(worlds, rows),
                inputs=[
                    J[size],
                    art_vec,
                    world_group_start,
                    world_groups,
                    all_rows,
                    size,
                    0,
                    scratch["active_count"],
                    scratch["row_to_active"],
                ],
                outputs=[out_row],
                device=device,
                record_tape=False,
            )

    def _record_implicit_adjoint(
        self, b: _StepBuffers, c: _ContactBuffers, all_rows: wp.array, rhs: wp.array, row_w: wp.array
    ) -> None:
        """Record the matrix-free, active-set-compacted implicit PGS adjoint on the active tape."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.rows
        scratch = self._ensure_mf_implicit_scratch(rows)
        lam = c.impulses[-1]
        regularization, tolerance = self.implicit_regularization, self.implicit_slide_tolerance
        error = b.diagnostics().implicit_error if self.world_diagnostics else None
        diag_flags = b.diagnostics().flags if self.world_diagnostics else None
        regularize = int(solver._regularization_enabled)
        torsion = int(solver._contact_torsion_enabled)
        patches = int(solver._friction_anchors_enabled)
        freeze_stuck = int(self.production_forward)
        compact_m = scratch["compact_m"]
        # Coupled patches solve in their own basis: the solve reads rewritten copies of the rows (see implicit_mf).
        ellipsoid = solver._friction_patch_ellipsoid and b.contacts is not None
        if ellipsoid:
            basis = self._ensure_ellipsoid_scratch(rows)
            J_s, Y_s, lam_s = basis["J"], basis["Y"], basis["lam"]
            mu_s, diag_raw_s = basis["mu"], basis["diag_raw"]
        else:
            basis = None
            J_s, Y_s, lam_s, mu_s, diag_raw_s = c.J, c.Y, lam, c.row_mu, c.diag_raw

        def _apply_mt_large(x_in: wp.array, y_out: wp.array) -> None:
            """y_out = (M_AA)^T x_in on worlds routed to GMRES, matrix-free."""
            wp.launch(
                implicit_mf.gmres_form_q_and_zero_y,
                dim=(worlds, rows),
                inputs=[
                    all_rows,
                    scratch["row_class"],
                    lam_s,
                    scratch["gmres_active_count"],
                    scratch["unsupported_flag"],
                    scratch["converged"],
                    x_in,
                ],
                outputs=[scratch["q_tmp"], y_out],
                device=device,
            )
            for size in solver._size_groups:
                n_arts = solver._n_arts_by_size[size]
                art_vec = scratch["art_vec"][size]
                world_group_start, world_groups = self.world_groups_by_size[size]
                wp.launch(
                    implicit_mf.mf_art_dot_rows,
                    dim=(n_arts, size),
                    inputs=[
                        J_s[size],
                        scratch["q_tmp"],
                        solver._group_to_art[size],
                        solver._art_to_world,
                        all_rows,
                        1,
                        scratch["gmres_active_count"],
                    ],
                    outputs=[art_vec],
                    device=device,
                )
                wp.launch(
                    implicit_mf.mf_row_dot_art_add,
                    dim=(worlds, rows),
                    inputs=[
                        Y_s[size],
                        art_vec,
                        world_group_start,
                        world_groups,
                        all_rows,
                        size,
                        1,
                        scratch["gmres_active_count"],
                        scratch["row_to_active"],
                    ],
                    outputs=[y_out],
                    device=device,
                )
            wp.launch(
                implicit_mf.gmres_add_sparse_mt,
                dim=worlds,
                inputs=[
                    all_rows,
                    c.row_type,
                    c.row_parent,
                    mu_s,
                    diag_raw_s,
                    c.diag,
                    row_w,
                    regularize,
                    regularization,
                    torsion,
                    c.torsion_group,
                    c.torsion_radius,
                    patches,
                    c.ring,
                    lam_s,
                    scratch["row_class"],
                    scratch["alpha_buf"],
                    scratch["active_rows"],
                    scratch["row_to_active"],
                    scratch["gmres_active_count"],
                    scratch["unsupported_flag"],
                    scratch["converged"],
                    x_in,
                ],
                outputs=[y_out],
                device=device,
            )

        def backward():
            tiled = self._tiled_sweeps and wp.get_device(device).is_cuda
            if error is not None:
                error.zero_()

            # 1. Matrix-free w = rhs + C lam.
            wp.launch(
                implicit_mf.copy_row_array,
                dim=(worlds, rows),
                inputs=[all_rows, rhs],
                outputs=[scratch["w"]],
                device=device,
            )
            self._mf_matvec_C_add(c, all_rows, lam, scratch["w"], scratch)
            lam_bar_s = lam.grad
            if ellipsoid:
                self._rewrite_coupled_patches(c, all_rows, lam, scratch["w"], basis, regularization, tolerance)
                lam_bar_s = basis["lam_bar"]

            # 2. Classify rows in parallel across (worlds, rows) and compact active set.
            scratch["unsupported_flag"].zero_()
            scratch["singular_flag"].zero_()
            wp.launch(
                implicit_mf.mf_classify_rows,
                dim=(worlds, rows),
                inputs=[
                    all_rows,
                    c.row_type,
                    c.row_parent,
                    mu_s,
                    diag_raw_s,
                    rhs,
                    scratch["w"],
                    lam_s,
                    torsion,
                    c.torsion_group,
                    c.torsion_radius,
                    patches,
                    c.ring,
                    regularization,
                    tolerance,
                    freeze_stuck,
                    basis["class"] if ellipsoid else None,
                    basis["alpha"] if ellipsoid else None,
                ],
                outputs=[
                    scratch["row_class"],
                    scratch["alpha_buf"],
                    scratch["row_to_active"],
                    scratch["unsupported_flag"],
                ],
                device=device,
            )
            if tiled:
                wp.launch(
                    implicit_mf.mf_compact_active_rows_tiled,
                    dim=(worlds, TILE_LANES),
                    block_dim=TILE_LANES,
                    inputs=[all_rows, scratch["row_class"]],
                    outputs=[
                        scratch["active_rows"],
                        scratch["row_to_active"],
                        scratch["active_count"],
                    ],
                    device=device,
                )
            else:
                wp.launch(
                    implicit_mf.mf_compact_active_rows,
                    dim=worlds,
                    inputs=[all_rows, scratch["row_class"]],
                    outputs=[
                        scratch["active_rows"],
                        scratch["row_to_active"],
                        scratch["active_count"],
                    ],
                    device=device,
                )

            scratch["u_full"].zero_()
            scratch["rank_def_flag"].zero_()

            # 3A. Compact column-pivoted QR + min-norm RZ for worlds with 1 <= m_act <= COMPACT_MAX (128).
            for g_idx, size in enumerate(solver._size_groups):
                world_group_start, world_groups = self.world_groups_by_size[size]
                wp.launch(
                    implicit_mf.mf_compact_accum_C,
                    dim=(worlds, compact_m),
                    inputs=[
                        J_s[size],
                        Y_s[size],
                        world_group_start,
                        world_groups,
                        scratch["active_count"],
                        scratch["unsupported_flag"],
                        scratch["active_rows"],
                        size,
                        1 if g_idx == 0 else 0,
                    ],
                    outputs=[scratch["C_small"]],
                    device=device,
                )
            wp.launch(
                implicit_mf.mf_compact_qr_solve_tiled if tiled else implicit_mf.mf_compact_qr_solve,
                dim=(worlds, TILE_LANES) if tiled else worlds,
                block_dim=TILE_LANES if tiled else 256,
                inputs=[
                    all_rows,
                    c.row_type,
                    c.row_parent,
                    mu_s,
                    diag_raw_s,
                    lam_s,
                    lam_bar_s,
                    c.diag,
                    row_w,
                    regularize,
                    torsion,
                    c.torsion_group,
                    c.torsion_radius,
                    patches,
                    c.ring,
                    regularization,
                    self.implicit_refinement,
                    scratch["row_class"],
                    scratch["alpha_buf"],
                    scratch["active_rows"],
                    scratch["row_to_active"],
                    scratch["active_count"],
                    scratch["unsupported_flag"],
                    scratch["C_small"],
                    scratch["M_small"],
                    scratch["perm_small"],
                    scratch["row_scale_small"],
                    scratch["q_tau_small"],
                    scratch["rz_tau_small"],
                    scratch["col_norms_small"],
                    scratch["ref_norms_small"],
                    scratch["u_small"],
                    scratch["z_small"],
                    scratch["r_small"],
                ],
                outputs=[scratch["u_full"], scratch["singular_flag"], scratch["rank_def_flag"], error],
                device=device,
            )

            # 3B. Contact-island decoupling + compact QR for m_act > COMPACT_MAX; GMRES only if an island exceeds COMPACT_MAX.
            run_large = rows > int(implicit_mf.COMPACT_MAX)
            capturing = wp.get_device(device).is_capturing
            if run_large and not capturing:
                run_large = int(scratch["active_count"].numpy().max()) > int(implicit_mf.COMPACT_MAX)
            run_gmres = False
            if run_large:
                for g_idx, size in enumerate(solver._size_groups):
                    world_group_start, world_groups = self.world_groups_by_size[size]
                    wp.launch(
                        implicit_mf.mf_islands_union_dofs,
                        dim=worlds,
                        inputs=[
                            J_s[size],
                            Y_s[size],
                            world_group_start,
                            world_groups,
                            scratch["active_count"],
                            scratch["unsupported_flag"],
                            scratch["active_rows"],
                            size,
                            1 if g_idx == 0 else 0,
                        ],
                        outputs=[scratch["island_parent"]],
                        device=device,
                    )
                can_island_qr = 1 if 1 <= len(solver._size_groups) <= 4 else 0
                wp.launch(
                    implicit_mf.mf_islands_finalize,
                    dim=worlds,
                    inputs=[
                        c.row_type,
                        c.row_parent,
                        c.torsion_group,
                        patches,
                        c.ring,
                        scratch["row_class"],
                        scratch["active_rows"],
                        scratch["row_to_active"],
                        scratch["active_count"],
                        scratch["unsupported_flag"],
                        can_island_qr,
                        scratch["island_parent"],
                        scratch["island_id"],
                    ],
                    outputs=[
                        scratch["island_rows"],
                        scratch["island_offsets"],
                        scratch["island_sizes"],
                        scratch["island_count"],
                        scratch["gmres_active_count"],
                    ],
                    device=device,
                )
                if can_island_qr:
                    s0 = solver._size_groups[0]
                    wg_s0, wg_g0 = self.world_groups_by_size[s0]
                    j0, y0, n0 = J_s[s0], Y_s[s0], s0
                    if len(solver._size_groups) >= 2:
                        s1 = solver._size_groups[1]
                        wg_s1, wg_g1 = self.world_groups_by_size[s1]
                        j1, y1, n1 = J_s[s1], Y_s[s1], s1
                    else:
                        wg_s1, wg_g1, j1, y1, n1 = wg_s0, wg_g0, j0, y0, 0
                    if len(solver._size_groups) >= 3:
                        s2 = solver._size_groups[2]
                        wg_s2, wg_g2 = self.world_groups_by_size[s2]
                        j2, y2, n2 = J_s[s2], Y_s[s2], s2
                    else:
                        wg_s2, wg_g2, j2, y2, n2 = wg_s0, wg_g0, j0, y0, 0
                    if len(solver._size_groups) >= 4:
                        s3 = solver._size_groups[3]
                        wg_s3, wg_g3 = self.world_groups_by_size[s3]
                        j3, y3, n3 = J_s[s3], Y_s[s3], s3
                    else:
                        wg_s3, wg_g3, j3, y3, n3 = wg_s0, wg_g0, j0, y0, 0
                    wp.launch(
                        implicit_mf.mf_islands_qr_solve_tiled if tiled else implicit_mf.mf_islands_qr_solve,
                        dim=(worlds, TILE_LANES) if tiled else worlds,
                        block_dim=TILE_LANES if tiled else 256,
                        inputs=[
                            all_rows,
                            c.row_type,
                            c.row_parent,
                            mu_s,
                            diag_raw_s,
                            lam_s,
                            lam_bar_s,
                            c.diag,
                            row_w,
                            regularize,
                            torsion,
                            c.torsion_group,
                            c.torsion_radius,
                            patches,
                            c.ring,
                            regularization,
                            self.implicit_refinement,
                            scratch["row_class"],
                            scratch["alpha_buf"],
                            scratch["unsupported_flag"],
                            scratch["island_rows"],
                            scratch["island_offsets"],
                            scratch["island_sizes"],
                            scratch["island_count"],
                            j0,
                            y0,
                            wg_s0,
                            wg_g0,
                            n0,
                            j1,
                            y1,
                            wg_s1,
                            wg_g1,
                            n1,
                            j2,
                            y2,
                            wg_s2,
                            wg_g2,
                            n2,
                            j3,
                            y3,
                            wg_s3,
                            wg_g3,
                            n3,
                            scratch["C_small"],
                            scratch["M_small"],
                            scratch["perm_small"],
                            scratch["row_scale_small"],
                            scratch["q_tau_small"],
                            scratch["rz_tau_small"],
                            scratch["col_norms_small"],
                            scratch["ref_norms_small"],
                            scratch["u_small"],
                            scratch["z_small"],
                            scratch["r_small"],
                        ],
                        outputs=[scratch["u_full"], scratch["singular_flag"], scratch["rank_def_flag"], error],
                        device=device,
                    )
                run_gmres = (
                    True
                    if capturing
                    else (int(scratch["gmres_active_count"].numpy().max()) > int(implicit_mf.COMPACT_MAX))
                )
            if run_gmres:
                K = int(implicit_mf.GMRES_K)
                use_fused_gmres = capturing and 1 <= len(solver._size_groups) <= 2

                def _gmres_solve(rhs_vec: wp.array, sol_out: wp.array) -> None:
                    if use_fused_gmres:
                        s0 = solver._size_groups[0]
                        wg_s0, wg_g0 = self.world_groups_by_size[s0]
                        if len(solver._size_groups) == 2:
                            s1 = solver._size_groups[1]
                            wg_s1, wg_g1 = self.world_groups_by_size[s1]
                            j1, y1, dv1, n1 = J_s[s1], Y_s[s1], scratch["art_vec"][s1], s1
                        else:
                            wg_s1, wg_g1, j1, y1, dv1, n1 = wg_s0, wg_g0, J_s[s0], Y_s[s0], scratch["art_vec"][s0], 0
                        wp.launch(
                            implicit_mf.mf_gmres_solve_large,
                            dim=worlds,
                            inputs=[
                                all_rows,
                                c.row_type,
                                c.row_parent,
                                mu_s,
                                diag_raw_s,
                                c.diag,
                                row_w,
                                regularize,
                                regularization,
                                torsion,
                                c.torsion_group,
                                c.torsion_radius,
                                patches,
                                c.ring,
                                lam_s,
                                scratch["row_class"],
                                scratch["alpha_buf"],
                                scratch["active_rows"],
                                scratch["row_to_active"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                J_s[s0],
                                Y_s[s0],
                                wg_s0,
                                wg_g0,
                                s0,
                                scratch["art_vec"][s0],
                                j1,
                                y1,
                                wg_s1,
                                wg_g1,
                                n1,
                                dv1,
                                rhs_vec,
                                scratch["V"],
                                scratch["H"],
                                scratch["g_rhs"],
                                scratch["y_coeff"],
                                scratch["beta_buf"],
                                scratch["b_norm_buf"],
                                scratch["x_tmp"],
                                scratch["z_tmp"],
                                scratch["q_tmp"],
                                scratch["y_tmp"],
                            ],
                            outputs=[sol_out, scratch["converged"], scratch["singular_flag"]],
                            device=device,
                        )
                        return
                    for restart in range(int(implicit_mf.GMRES_RESTARTS)):
                        if restart > 0:
                            _apply_mt_large(sol_out, scratch["y_tmp"])
                        wp.launch(
                            implicit_mf.gmres_init_restart,
                            dim=worlds,
                            inputs=[
                                scratch["active_rows"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                scratch["singular_flag"],
                                rhs_vec,
                                scratch["y_tmp"],
                                1 if restart == 0 else 0,
                            ],
                            outputs=[scratch["V"], scratch["beta_buf"], scratch["b_norm_buf"], scratch["converged"]],
                            device=device,
                        )
                        for k in range(K):
                            wp.launch(
                                implicit_mf.gmres_vk_precond_to_q,
                                dim=(worlds, rows),
                                inputs=[
                                    all_rows,
                                    c.row_type,
                                    scratch["row_class"],
                                    diag_raw_s,
                                    c.diag,
                                    row_w,
                                    regularize,
                                    regularization,
                                    lam_s,
                                    scratch["alpha_buf"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["converged"],
                                    scratch["V"],
                                    k,
                                ],
                                outputs=[scratch["z_tmp"], scratch["q_tmp"], scratch["y_tmp"]],
                                device=device,
                            )
                            for size in solver._size_groups:
                                n_arts = solver._n_arts_by_size[size]
                                art_vec = scratch["art_vec"][size]
                                world_group_start, world_groups = self.world_groups_by_size[size]
                                wp.launch(
                                    implicit_mf.mf_art_dot_rows,
                                    dim=(n_arts, size),
                                    inputs=[
                                        J_s[size],
                                        scratch["q_tmp"],
                                        solver._group_to_art[size],
                                        solver._art_to_world,
                                        all_rows,
                                        1,
                                        scratch["gmres_active_count"],
                                    ],
                                    outputs=[art_vec],
                                    device=device,
                                )
                                wp.launch(
                                    implicit_mf.mf_row_dot_art_add,
                                    dim=(worlds, rows),
                                    inputs=[
                                        Y_s[size],
                                        art_vec,
                                        world_group_start,
                                        world_groups,
                                        all_rows,
                                        size,
                                        1,
                                        scratch["gmres_active_count"],
                                        scratch["row_to_active"],
                                    ],
                                    outputs=[scratch["y_tmp"]],
                                    device=device,
                                )
                            wp.launch(
                                implicit_mf.gmres_add_sparse_mt,
                                dim=worlds,
                                inputs=[
                                    all_rows,
                                    c.row_type,
                                    c.row_parent,
                                    mu_s,
                                    diag_raw_s,
                                    c.diag,
                                    row_w,
                                    regularize,
                                    regularization,
                                    torsion,
                                    c.torsion_group,
                                    c.torsion_radius,
                                    patches,
                                    c.ring,
                                    lam_s,
                                    scratch["row_class"],
                                    scratch["alpha_buf"],
                                    scratch["active_rows"],
                                    scratch["row_to_active"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["converged"],
                                    scratch["z_tmp"],
                                ],
                                outputs=[scratch["y_tmp"]],
                                device=device,
                            )
                            wp.launch(
                                implicit_mf.gmres_arnoldi_step_tiled if tiled else implicit_mf.gmres_arnoldi_step,
                                dim=(worlds, TILE_LANES) if tiled else worlds,
                                block_dim=TILE_LANES if tiled else 256,
                                inputs=[
                                    scratch["active_rows"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["converged"],
                                    k,
                                ],
                                outputs=[scratch["y_tmp"], scratch["V"], scratch["H"]],
                                device=device,
                            )
                        wp.launch(
                            implicit_mf.gmres_solve_hessenberg_and_combine,
                            dim=worlds,
                            inputs=[
                                scratch["active_rows"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                scratch["converged"],
                                K,
                                scratch["beta_buf"],
                                scratch["H"],
                                scratch["V"],
                                scratch["g_rhs"],
                                scratch["y_coeff"],
                            ],
                            outputs=[scratch["x_tmp"]],
                            device=device,
                        )
                        wp.launch(
                            implicit_mf.gmres_apply_precond,
                            dim=(worlds, rows),
                            inputs=[
                                all_rows,
                                c.row_type,
                                scratch["row_class"],
                                diag_raw_s,
                                c.diag,
                                row_w,
                                regularize,
                                regularization,
                                lam_s,
                                scratch["alpha_buf"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                scratch["converged"],
                                scratch["x_tmp"],
                            ],
                            outputs=[scratch["z_tmp"]],
                            device=device,
                        )
                        wp.launch(
                            implicit_mf.gmres_add_update,
                            dim=(worlds, rows),
                            inputs=[
                                scratch["active_rows"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                scratch["converged"],
                                scratch["z_tmp"],
                            ],
                            outputs=[sol_out],
                            device=device,
                        )
                    _apply_mt_large(sol_out, scratch["y_tmp"])
                    wp.launch(
                        implicit_mf.gmres_check_final_residual,
                        dim=worlds,
                        inputs=[
                            scratch["active_rows"],
                            scratch["gmres_active_count"],
                            scratch["unsupported_flag"],
                            rhs_vec,
                            scratch["y_tmp"],
                            scratch["b_norm_buf"],
                        ],
                        outputs=[scratch["converged"], scratch["singular_flag"]],
                        device=device,
                    )

                _gmres_solve(lam_bar_s, scratch["u_full"])

                corrections = self.implicit_refinement + (1 if error is not None else 0)
                if corrections > 0:
                    wp.launch(
                        implicit_mf.gmres_copy_active_vec,
                        dim=(worlds, rows),
                        inputs=[
                            scratch["active_rows"],
                            scratch["gmres_active_count"],
                            scratch["unsupported_flag"],
                            scratch["singular_flag"],
                            scratch["u_full"],
                            scratch["r_large"],
                            0,
                        ],
                        device=device,
                    )
                    for correction in range(corrections):
                        scratch["w"].zero_()
                        wp.launch(
                            implicit_mf.gmres_apply_damping_transposed,
                            dim=worlds,
                            inputs=[
                                scratch["active_rows"],
                                scratch["gmres_active_count"],
                                scratch["unsupported_flag"],
                                scratch["singular_flag"],
                                regularization,
                                scratch["row_class"],
                                diag_raw_s,
                                lam_s,
                                scratch["r_large"],
                            ],
                            outputs=[scratch["w"]],
                            device=device,
                        )
                        scratch["delta_large"].zero_()
                        _gmres_solve(scratch["w"], scratch["delta_large"])
                        if correction < self.implicit_refinement:
                            wp.launch(
                                implicit_mf.gmres_copy_active_vec,
                                dim=(worlds, rows),
                                inputs=[
                                    scratch["active_rows"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["singular_flag"],
                                    scratch["delta_large"],
                                    scratch["u_full"],
                                    1,
                                ],
                                device=device,
                            )
                            wp.launch(
                                implicit_mf.gmres_copy_active_vec,
                                dim=(worlds, rows),
                                inputs=[
                                    scratch["active_rows"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["singular_flag"],
                                    scratch["delta_large"],
                                    scratch["r_large"],
                                    0,
                                ],
                                device=device,
                            )
                        else:
                            scratch["x_tmp"].zero_()
                            self._mf_matvec_C_add(
                                c, all_rows, scratch["delta_large"], scratch["x_tmp"], scratch, J_s, Y_s
                            )
                            scratch["z_tmp"].zero_()
                            self._mf_matvec_C_add(c, all_rows, scratch["u_full"], scratch["z_tmp"], scratch, J_s, Y_s)
                            wp.launch(
                                implicit_mf.gmres_compute_c_norm_error,
                                dim=worlds,
                                inputs=[
                                    scratch["active_rows"],
                                    scratch["gmres_active_count"],
                                    scratch["unsupported_flag"],
                                    scratch["singular_flag"],
                                    scratch["delta_large"],
                                    scratch["x_tmp"],
                                    scratch["u_full"],
                                    scratch["z_tmp"],
                                ],
                                outputs=[error],
                                device=device,
                            )

            # 4. Compute b_bar = -B^T u, accumulate rhs.grad & diag.grad.
            wp.launch(
                implicit_mf.mf_compute_b_bar,
                dim=worlds,
                inputs=[
                    all_rows,
                    c.row_type,
                    row_w,
                    regularize,
                    lam_s,
                    scratch["row_class"],
                    scratch["u_full"],
                    scratch["unsupported_flag"],
                    scratch["singular_flag"],
                    scratch["rank_def_flag"],
                ],
                outputs=[
                    scratch["b_bar"],
                    rhs.grad,
                    c.diag.grad,
                    self.implicit_status,
                    self.implicit_rank_deficient,
                    error,
                    diag_flags,
                ],
                device=device,
            )

            if self.friction_gradients:
                wp.launch(
                    implicit_mf.mf_row_mu_bar,
                    dim=(worlds, rows),
                    inputs=[
                        all_rows,
                        c.row_type,
                        c.row_parent,
                        patches,
                        c.ring,
                        torsion,
                        c.torsion_group,
                        c.torsion_radius,
                        lam,
                        scratch["row_class"],
                        scratch["u_full"],
                        scratch["unsupported_flag"],
                        scratch["singular_flag"],
                    ],
                    outputs=[c.row_mu.grad],
                    device=device,
                )

            if ellipsoid:
                wp.launch(
                    implicit_mf.mf_ellipsoid_restore,
                    dim=(worlds, rows),
                    inputs=[all_rows, c.ellipsoid_partner, basis["T"], basis["axis_term"], basis["twist_row"]],
                    outputs=[scratch["b_bar"], rhs.grad, basis["block_bar"]],
                    device=device,
                )

            # 5. Rank-1 C_bar = b_bar lam^T scatter directly into J.grad and Y.grad.
            for size in solver._size_groups:
                n_arts = solver._n_arts_by_size[size]
                q_Y = scratch["art_vec"][size]
                q_J = scratch["art_vec2"][size]
                wp.launch(
                    implicit_mf.mf_rank1_reduce,
                    dim=(n_arts, size),
                    inputs=[
                        c.J[size],
                        c.Y[size],
                        lam,
                        scratch["b_bar"],
                        solver._group_to_art[size],
                        solver._art_to_world,
                        all_rows,
                    ],
                    outputs=[q_Y, q_J],
                    device=device,
                )
                wp.launch(
                    implicit_mf.mf_rank1_scatter,
                    dim=(n_arts, rows, size),
                    inputs=[
                        lam,
                        scratch["b_bar"],
                        q_Y,
                        q_J,
                        solver._group_to_art[size],
                        solver._art_to_world,
                        all_rows,
                        size,
                    ],
                    outputs=[c.J[size].grad, c.Y[size].grad],
                    device=device,
                )
                if ellipsoid:
                    wp.launch(
                        implicit_mf.mf_ellipsoid_block_scatter,
                        dim=(n_arts, rows, size),
                        inputs=[
                            c.J[size],
                            c.Y[size],
                            solver._group_to_art[size],
                            solver._art_to_world,
                            all_rows,
                            c.ellipsoid_partner,
                            basis["block_bar"],
                            size,
                        ],
                        outputs=[c.J[size].grad, c.Y[size].grad],
                        device=device,
                    )

        tape.record_func(backward, [*c.J.values(), *c.Y.values(), rhs, lam, c.diag])

    def _ensure_ellipsoid_scratch(self, rows: int) -> dict:
        """The implicit adjoint's rewritten rows and per-patch bases for coupled patches."""
        scratch = self._ellipsoid_scratch
        if scratch is not None and scratch["lam"].shape[1] == rows:
            return scratch
        solver = self.solver
        device = solver.model.device
        worlds = solver._world_count
        scratch = {
            "J": {},
            "Y": {},
            "class": wp.zeros((worlds, rows), dtype=wp.int32, device=device),
            "twist_row": wp.zeros((worlds, rows), dtype=wp.vec3, device=device),
        }
        for name in ("lam", "lam_bar", "mu", "diag_raw", "alpha"):
            scratch[name] = wp.zeros((worlds, rows), dtype=wp.float32, device=device)
        for name in ("block", "T", "axis_term", "block_bar"):
            scratch[name] = wp.zeros((worlds, rows, 16), dtype=wp.float32, device=device)
        for size in solver._size_groups:
            shape = (solver._n_arts_by_size[size], rows, size)
            scratch["J"][size] = wp.zeros(shape, dtype=wp.float32, device=device)
            scratch["Y"][size] = wp.zeros(shape, dtype=wp.float32, device=device)
        self._ellipsoid_scratch = scratch
        return scratch

    def _rewrite_coupled_patches(
        self,
        c: _ContactBuffers,
        all_rows: wp.array,
        lam: wp.array,
        w: wp.array,
        basis: dict,
        regularization: float,
        tolerance: float,
    ) -> None:
        """Copy the rows the implicit solve reads, then rewrite each coupled patch's rows in its basis."""
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.rows
        for source, target in ((lam, "lam"), (lam.grad, "lam_bar"), (c.row_mu, "mu"), (c.diag_raw, "diag_raw")):
            wp.copy(basis[target], source)
        basis["class"].fill_(-1)
        for g_idx, size in enumerate(solver._size_groups):
            world_group_start, world_groups = self.world_groups_by_size[size]
            wp.launch(
                implicit_mf.mf_ellipsoid_accum_block,
                dim=(worlds, rows),
                inputs=[
                    c.J[size],
                    c.Y[size],
                    world_group_start,
                    world_groups,
                    all_rows,
                    c.ellipsoid_partner,
                    size,
                    1 if g_idx == 0 else 0,
                ],
                outputs=[basis["block"]],
                device=device,
            )
        wp.launch(
            implicit_mf.mf_ellipsoid_basis,
            dim=(worlds, rows),
            inputs=[
                all_rows,
                c.row_type,
                c.row_mu,
                c.ring,
                c.ellipsoid_partner,
                basis["block"],
                lam,
                lam.grad,
                regularization,
                tolerance,
            ],
            outputs=[
                basis["T"],
                basis["axis_term"],
                basis["twist_row"],
                w,
                basis["lam"],
                basis["lam_bar"],
                basis["mu"],
                basis["diag_raw"],
                basis["class"],
                basis["alpha"],
            ],
            device=device,
        )
        for size in solver._size_groups:
            wp.copy(basis["J"][size], c.J[size])
            wp.copy(basis["Y"][size], c.Y[size])
            wp.launch(
                implicit_mf.mf_ellipsoid_rotate_rows,
                dim=(solver._n_arts_by_size[size], rows, size),
                inputs=[
                    c.J[size],
                    c.Y[size],
                    solver._group_to_art[size],
                    solver._art_to_world,
                    all_rows,
                    c.ellipsoid_partner,
                    basis["T"],
                    size,
                ],
                outputs=[basis["J"][size], basis["Y"][size]],
                device=device,
            )

    def _row_law_inputs(self, c: _ContactBuffers, row_w: wp.array) -> list:
        """diag, row_w, regularize, torsion, torsion_group, torsion_radius of the adjoint kernels."""
        solver = self.solver
        return [
            c.diag,
            row_w,
            int(solver._regularization_enabled),
            int(solver._contact_torsion_enabled),
            c.torsion_group,
            c.torsion_radius,
        ]

    def _record_barrier_adjoint(
        self, b: _StepBuffers, c: _ContactBuffers, all_rows: wp.array, rhs: wp.array, row_w: wp.array, dt: float
    ) -> None:
        """Record the barrier adjoint on the active tape; worlds it does not handle take the implicit adjoint."""
        tape = wp._src.context.runtime.tape
        if tape is None:
            return
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.rows
        if self._implicit_scratch is None or self._implicit_scratch[1].shape != (worlds, rows):
            self._implicit_scratch = (
                wp.zeros((worlds, rows, rows), dtype=wp.float32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                *(wp.zeros((worlds, rows), dtype=wp.float32, device=device) for _ in range(3)),
            )
        if self._barrier_scratch is None or self._barrier_scratch[3].shape != (worlds, rows):
            # The dense barrier matrices only hold systems up to barrier_max_slots.
            slots = max(self.barrier_max_slots, 1)
            self._barrier_scratch = (
                wp.zeros((worlds, slots, slots), dtype=wp.float64, device=device),
                wp.zeros((worlds, slots, slots), dtype=wp.float64, device=device),
                wp.zeros((worlds, VECTOR_ROWS, rows), dtype=wp.float64, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                wp.zeros(worlds, dtype=wp.int32, device=device),
                wp.zeros(worlds, dtype=wp.float32, device=device),
                wp.zeros(worlds, dtype=wp.int32, device=device),
            )
        Wm, Am, vec, slot_row, kinds, perm, pair_a, pair_b, impulse, handled, residual, flags = self._barrier_scratch
        M, row_class, implicit_perm, u, z, r = self._implicit_scratch
        lam = c.impulses[-1]
        error = None
        if self.world_diagnostics:
            diagnostics = b.diagnostics()
            flags, residual, error = diagnostics.flags, diagnostics.barrier_residual, diagnostics.implicit_error
        self.barrier_impulse = impulse
        law = self._row_law_inputs(c, row_w)
        band = all_rows is not c.row_count

        def backward():
            wp.launch(clear_row_pairs, dim=(worlds, rows), outputs=[pair_a, pair_b], device=device)
            routes = [(c.world, c.slot, c.path)]
            if band:
                routes.append((c.band_world, c.band_slot, c.band_path))
                wp.launch(_flag_band_drops, dim=worlds, inputs=[c.band_dropped], outputs=[flags], device=device)
            for world_of, slot_of, path_of in routes:
                wp.launch(
                    barrier_row_pairs,
                    dim=c.capacity,
                    inputs=[c.count, world_of, slot_of, path_of, c.shape0, c.shape1],
                    outputs=[pair_a, pair_b],
                    device=device,
                )
            handled.zero_()
            if error is not None:
                error.zero_()
            for lanes, min_slots, max_slots in self._barrier_bands(device):
                wp.launch(
                    pgs_barrier_adjoint,
                    dim=(worlds, lanes),
                    block_dim=lanes,
                    inputs=[
                        all_rows,
                        c.row_type,
                        c.row_parent,
                        c.row_mu,
                        c.C,
                        rhs,
                        c.rhs,
                        c.phi,
                        lam,
                        lam.grad,
                        pair_a,
                        pair_b,
                        *law,
                        self.implicit_slide_tolerance,
                        int(solver._friction_anchors_enabled),
                        c.ring,
                        self.barrier_energy,
                        solver._baumgarte,
                        solver._contact_speculative_scale,
                        dt,
                        int(self.barrier_smooth_gap),
                        self.barrier_iterations,
                        self.barrier_tolerance,
                        self.barrier_damped_residual,
                        lanes,
                        min_slots,
                        max_slots,
                        int(max_slots == self.barrier_max_slots),
                        Wm,
                        Am,
                        vec,
                        slot_row,
                        kinds,
                        perm,
                    ],
                    outputs=[
                        c.C.grad,
                        rhs.grad,
                        c.phi.grad,
                        c.diag.grad,
                        impulse,
                        handled,
                        residual,
                        flags,
                        self.barrier_status,
                    ],
                    device=device,
                )
            wp.launch(
                pgs_implicit_adjoint,
                dim=worlds,
                inputs=[
                    all_rows,
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    c.C,
                    rhs,
                    lam,
                    lam.grad,
                    *law,
                    int(solver._friction_anchors_enabled),
                    c.ring,
                    self.implicit_regularization,
                    self.implicit_slide_tolerance,
                    int(self.production_forward),
                    self.implicit_refinement,
                    handled,
                    M,
                    row_class,
                    implicit_perm,
                    u,
                    z,
                    r,
                ],
                outputs=[c.C.grad, rhs.grad, c.diag.grad, self.implicit_status, error],
                device=device,
            )

        tape.record_func(backward, [c.C, rhs, c.phi, lam, c.diag])

    def _gather_forward_impulses(
        self,
        b: _StepBuffers,
        c: _ContactBuffers,
        contacts: Contacts | None,
        v_hat: wp.array,
        rhs: wp.array,
        dt: float,
    ) -> None:
        """Copy the default step's solved rows into this layout's final impulses; unmapped rows set FORWARD_LAYOUT."""
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.max_rows
        lam = c.impulses[-1]
        flags = b.diagnostics().flags if self.world_diagnostics else b.layout_flags()
        propagation_row_type = solver._propagation_row_type if solver._propagation_active else solver._row_type
        velocity_limits = solver._enable_joint_velocity_limits or solver._has_rigid_body_velocity_limits
        wp.launch(
            _gather_internal_rows,
            dim=(worlds, rows),
            inputs=[
                c.row_count,
                c.row_type,
                solver._constraint_count,
                solver._row_type,
                solver._impulses,
                self.status.row_dropped_dense,
                int(velocity_limits),
            ],
            outputs=[lam, flags],
            device=device,
            record_tape=False,
        )
        if contacts is not None:
            wp.launch(
                _gather_contact_rows,
                dim=c.capacity,
                inputs=[
                    c.count,
                    c.world,
                    c.slot,
                    c.slots_needed,
                    c.row_count,
                    c.row_type,
                    *solver._contact_row_impulse_inputs(),
                    solver._row_type,
                    solver._mf_row_type,
                    propagation_row_type,
                    int(solver._contact_torsion_enabled),
                    c.torsion_group,
                    solver._contact_torsion_group,
                ],
                outputs=[lam, flags],
                device=device,
                record_tape=False,
            )
        if velocity_limits:
            self._gather_velocity_limit_impulses(b, c, v_hat, dt)

    def _gather_velocity_limit_impulses(self, b: _StepBuffers, c: _ContactBuffers, v_hat: wp.array, dt: float) -> None:
        """Joint and rigid-body velocity-limit rows: the accumulated impulses are solved from the velocity the default
        step applied, ``C_ll lambda_l = J_l (qd_forward - v_hat - Y lambda_others)``, since a stateless projection
        keeps only its last visit's impulse. Rows its sweeps left inside the limit with a positive impulse are history;
        the implicit adjoint holds them constant (``freeze_stuck``)."""
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.max_rows
        lam = c.impulses[-1]
        if self._velocity_limit_scratch is None or self._velocity_limit_scratch[1].shape != (worlds, rows):
            dofs = solver.model.joint_dof_count
            self._velocity_limit_scratch = (
                wp.zeros(dofs, dtype=wp.float32, device=device),
                wp.zeros((worlds, rows), dtype=wp.float32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
                wp.zeros(dofs, dtype=wp.float32, device=device),
                wp.zeros((worlds, rows), dtype=wp.int32, device=device),
            )
        v_partial, w, limit_rows, solved_qd, partner = self._velocity_limit_scratch
        kind = int(PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT)
        wp.launch(
            _zero_rows_of_kind,
            dim=(worlds, rows),
            inputs=[c.row_count, c.row_type, kind],
            outputs=[lam],
            device=device,
            record_tape=False,
        )
        w.zero_()
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            wp.launch(
                _apply_impulses_world_par_dof,
                dim=n_arts * size,
                inputs=[
                    solver._group_to_art[size],
                    solver._art_to_world,
                    solver._articulation_dof_start,
                    size,
                    n_arts,
                    c.row_count,
                    c.Y[size],
                    lam,
                    v_hat,
                ],
                outputs=[v_partial],
                device=device,
                record_tape=False,
            )
        # The default step damps free roots after its solve; the rows act on the solved velocity.
        forward_qd = b.forward_joint_qd
        if solver._free_root_joint_count:
            wp.copy(solved_qd, forward_qd)
            wp.launch(
                _undo_free_root_damping,
                dim=solver._free_root_joint_count,
                inputs=[
                    solver._free_root_joint_indices,
                    solver.model.joint_qd_start,
                    solver._kinematic_joint_mask,
                    solver.model.joint_child,
                    solver._rigid_body_angular_damping,
                    solver._rigid_body_linear_damping,
                    dt,
                    v_partial,
                ],
                outputs=[solved_qd],
                device=device,
                record_tape=False,
            )
            forward_qd = solved_qd
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            if solver._ordered_rows:
                world_group_start, world_groups = self.world_groups_by_size[size]
                wp.launch(
                    _velocity_limit_row_change_ordered,
                    dim=(worlds, rows),
                    inputs=[
                        world_group_start,
                        world_groups,
                        solver._group_to_art[size],
                        solver._articulation_dof_start,
                        size,
                        c.row_count,
                        c.row_type,
                        c.J[size],
                        forward_qd,
                        v_partial,
                    ],
                    outputs=[w],
                    device=device,
                    record_tape=False,
                )
                continue
            wp.launch(
                _velocity_limit_row_change,
                dim=(n_arts, rows),
                inputs=[
                    solver._group_to_art[size],
                    solver._art_to_world,
                    solver._articulation_dof_start,
                    size,
                    c.row_count,
                    c.row_type,
                    c.J[size],
                    forward_qd,
                    v_partial,
                ],
                outputs=[w],
                device=device,
                record_tape=False,
            )
        if self._skip_dense_C:
            scratch = self._ensure_mf_implicit_scratch(c.rows)
            compact_m = scratch["compact_m"]
            wp.launch(
                implicit_mf.mf_collect_vlim_rows,
                dim=worlds,
                inputs=[c.row_count, c.row_type, c.diag_raw],
                outputs=[scratch["active_rows"], scratch["active_count"], scratch["unsupported_flag"]],
                device=device,
                record_tape=False,
            )
            for g_idx, size in enumerate(solver._size_groups):
                world_group_start, world_groups = self.world_groups_by_size[size]
                wp.launch(
                    implicit_mf.mf_compact_accum_C,
                    dim=(worlds, compact_m),
                    inputs=[
                        c.J[size],
                        c.Y[size],
                        world_group_start,
                        world_groups,
                        scratch["active_count"],
                        scratch["unsupported_flag"],
                        scratch["active_rows"],
                        size,
                        1 if g_idx == 0 else 0,
                    ],
                    outputs=[scratch["C_small"]],
                    device=device,
                    record_tape=False,
                )
            wp.launch(
                implicit_mf.mf_solve_vlim_compact,
                dim=worlds,
                inputs=[scratch["active_count"], scratch["active_rows"], scratch["C_small"], w],
                outputs=[lam],
                device=device,
                record_tape=False,
            )
            if c.rows > int(implicit_mf.COMPACT_MAX) and 1 <= len(solver._size_groups) <= 2:
                s0 = solver._size_groups[0]
                wg_s0, wg_g0 = self.world_groups_by_size[s0]
                if len(solver._size_groups) == 2:
                    s1 = solver._size_groups[1]
                    wg_s1, wg_g1 = self.world_groups_by_size[s1]
                    j1, y1, dv1, n1 = c.J[s1], c.Y[s1], scratch["art_vec"][s1], s1
                else:
                    wg_s1, wg_g1, j1, y1, dv1, n1 = wg_s0, wg_g0, c.J[s0], c.Y[s0], scratch["art_vec"][s0], 0
                wp.launch(
                    implicit_mf.mf_solve_vlim_large,
                    dim=worlds,
                    inputs=[
                        scratch["active_count"],
                        scratch["active_rows"],
                        c.diag_raw,
                        w,
                        c.J[s0],
                        c.Y[s0],
                        wg_s0,
                        wg_g0,
                        s0,
                        scratch["art_vec"][s0],
                        j1,
                        y1,
                        wg_s1,
                        wg_g1,
                        n1,
                        dv1,
                    ],
                    outputs=[lam],
                    device=device,
                    record_tape=False,
                )
        else:
            wp.launch(
                _solve_velocity_limit_impulses,
                dim=worlds,
                inputs=[c.row_count, c.row_type, c.C, w],
                outputs=[limit_rows, lam],
                device=device,
                record_tape=False,
            )
        # A velocity limit's two rows have opposite Jacobians, so the solves leave an arbitrary common impulse on both.
        partner.zero_()
        for size in solver._size_groups:
            wp.launch(
                _pair_opposed_velocity_limit_rows,
                dim=(solver._n_arts_by_size[size], rows),
                inputs=[solver._group_to_art[size], solver._art_to_world, size, c.row_count, c.row_type, c.J[size]],
                outputs=[partner],
                device=device,
                record_tape=False,
            )
        wp.launch(
            _keep_net_velocity_limit_impulses,
            dim=(worlds, rows),
            inputs=[c.row_count, partner],
            outputs=[lam],
            device=device,
            record_tape=False,
        )

    def _check_forward_residual(self, b: _StepBuffers, c: _ContactBuffers, rhs: wp.array, row_w: wp.array) -> None:
        """Measure one further plain sweep at the gathered impulses; flag, or refine, unconverged worlds."""
        solver = self.solver
        device = solver.model.device
        worlds, rows = solver._world_count, c.max_rows
        diagnostics = b.diagnostics()
        lam = c.impulses[-1]
        # Patch friction rows bound their pair by the region's pooled normal load, as the solve does.
        patches = solver._friction_anchors_enabled and b.contacts is not None
        torsion = solver._contact_torsion_enabled
        velocity_limits = solver._enable_joint_velocity_limits or (
            solver._has_free_rigid_bodies and solver._has_rigid_body_velocity_limits
        )

        if self._skip_dense_C and not torsion and not velocity_limits and len(solver._size_groups) == 0:
            diagnostics.forward_residual.zero_()
            return
        if self._skip_dense_C and not torsion and not velocity_limits and 1 <= len(solver._size_groups) <= 2:
            scratch = self._ensure_mf_implicit_scratch(c.rows)
            for size in solver._size_groups:
                n_arts = solver._n_arts_by_size[size]
                wp.launch(
                    implicit_mf.mf_art_dot_rows,
                    dim=(n_arts, size),
                    inputs=[
                        c.Y[size],
                        lam,
                        solver._group_to_art[size],
                        solver._art_to_world,
                        c.row_count,
                        0,
                        scratch["active_count"],
                    ],
                    outputs=[scratch["art_vec"][size]],
                    device=device,
                    record_tape=False,
                )
            s0 = solver._size_groups[0]
            wg_s0, wg_g0 = self.world_groups_by_size[s0]
            if len(solver._size_groups) == 2:
                s1 = solver._size_groups[1]
                wg_s1, wg_g1 = self.world_groups_by_size[s1]
                j1, y1, dv1, n1 = c.J[s1], c.Y[s1], scratch["art_vec"][s1], s1
            else:
                wg_s1, wg_g1, j1, y1, dv1, n1 = wg_s0, wg_g0, c.J[s0], c.Y[s0], scratch["art_vec"][s0], 0
            wp.launch(
                implicit_mf.mf_forward_residual_gs_sweep,
                dim=worlds,
                inputs=[
                    c.row_count,
                    c.diag,
                    rhs,
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    row_w,
                    int(solver._regularization_enabled),
                    int(patches),
                    c.ring,
                    int(patches and solver._friction_patch_ellipsoid),
                    c.ellipsoid_partner,
                    lam,
                    c.J[s0],
                    c.Y[s0],
                    wg_s0,
                    wg_g0,
                    s0,
                    scratch["art_vec"][s0],
                    j1,
                    y1,
                    wg_s1,
                    wg_g1,
                    n1,
                    dv1,
                ],
                outputs=[scratch["w"], scratch["b_bar"]],
                device=device,
                record_tape=False,
            )
            scratch["u_full"].zero_()
            self._mf_matvec_C_add(c, c.row_count, scratch["b_bar"], scratch["u_full"], scratch)
            diagnostics.forward_residual.zero_()
            wp.launch(
                implicit_mf.mf_max_abs_residual,
                dim=(worlds, c.rows),
                inputs=[c.row_count, scratch["u_full"]],
                outputs=[diagnostics.forward_residual],
                device=device,
                record_tape=False,
            )
            wp.launch(
                _flag_unconverged_worlds,
                dim=worlds,
                inputs=[diagnostics.forward_residual, self.forward_residual_tolerance],
                outputs=[diagnostics.flags],
                device=device,
                record_tape=False,
            )
            return

        if self._guard_scratch is None or self._guard_scratch[0].shape != (worlds, rows):
            # first, second, residuals, pair load, torsion input and outputs (6), velocity-limit input and residuals.
            self._guard_scratch = tuple(wp.zeros((worlds, rows), dtype=wp.float32, device=device) for _ in range(12))
        first, second, residuals, pair_load = self._guard_scratch[:4]
        torsion_input, *torsion_outputs = self._guard_scratch[4:10]
        limit_input, limit_residuals = self._guard_scratch[10:]

        tiled = self._tiled_sweeps and wp.get_device(device).is_cuda

        def sweep(source, target):
            # A plain sweep as the solve runs it: contact and limit rows, then torsion rows, then velocity limits.
            torsion_out = limit_input if velocity_limits else target
            wp.launch(
                _dense_pgs_sweep_tiled if tiled else _dense_pgs_sweep,
                dim=(worlds, TILE_LANES) if tiled else worlds,
                block_dim=TILE_LANES if tiled else 256,
                inputs=[
                    c.row_count,
                    c.diag,
                    c.C,
                    rhs,
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    row_w,
                    int(solver._regularization_enabled),
                    1.0,
                    0,
                    _sweep_patches(solver, patches),
                    c.ring,
                    c.drive_bias,
                    c.drive_velocity_scale,
                    c.drive_impulse_scale,
                    c.drive_max_impulse,
                    source,
                ],
                outputs=[
                    residuals,
                    pair_load if patches else c.pair_load_dummy,
                    torsion_input if torsion else torsion_out,
                ],
                device=device,
                record_tape=False,
            )
            if torsion:
                wp.launch(
                    _dense_torsion_sweep,
                    dim=worlds,
                    inputs=[
                        c.row_count,
                        c.row_type,
                        c.row_parent,
                        c.torsion_group,
                        c.torsion_radius,
                        c.row_mu,
                        c.diag,
                        c.C,
                        rhs,
                        1.0,
                        0,
                        torsion_input,
                    ],
                    outputs=[*torsion_outputs, torsion_out],
                    device=device,
                    record_tape=False,
                )
            if velocity_limits:
                wp.launch(
                    _dense_velocity_limit_sweep,
                    dim=worlds,
                    inputs=[
                        c.row_count,
                        c.row_type,
                        c.diag,
                        c.C,
                        rhs,
                        int(not solver._stateless_velocity_limits),
                        limit_input,
                    ],
                    outputs=[limit_residuals, target],
                    device=device,
                    record_tape=False,
                )

        def measure():
            sweep(lam, first)
            if velocity_limits:
                wp.launch(
                    _flag_velocity_limit_history,
                    dim=worlds,
                    inputs=[c.row_count, c.row_type, c.C, rhs, lam, self.forward_residual_tolerance],
                    outputs=[diagnostics.flags],
                    device=device,
                    record_tape=False,
                )
            diagnostics.forward_residual.zero_()
            wp.launch(
                _forward_row_residual,
                dim=(worlds, rows),
                inputs=[c.row_count, c.C, lam, first],
                outputs=[diagnostics.forward_residual],
                device=device,
                record_tape=False,
            )
            wp.launch(
                _flag_unconverged_worlds,
                dim=worlds,
                inputs=[diagnostics.forward_residual, self.forward_residual_tolerance],
                outputs=[diagnostics.flags],
                device=device,
                record_tape=False,
            )

        measure()
        if self.forward_residual_policy != "refine":
            return
        source, target = lam, first
        for _ in range(self.forward_refine_sweeps):
            sweep(source, target)
            source, target = target, (second if target is first else first)
        wp.launch(
            _adopt_refined_impulses,
            dim=(worlds, rows),
            inputs=[c.row_count, diagnostics.flags, source],
            outputs=[lam],
            device=device,
            record_tape=False,
        )
        measure()

    def _adopt_forward(self, b: _StepBuffers, state_out: State) -> None:
        """Publish the default step's coordinates with the linearization's adjoint (straight through)."""
        model = self.solver.model
        device = model.device
        if self.world_diagnostics:
            wp.launch(
                _forward_mismatch,
                dim=b.diagnostics().forward_mismatch.shape[0],
                inputs=[
                    self._world_joints[0],
                    self._world_joints[1],
                    model.joint_qd_start,
                    b.shadow_qd,
                    b.forward_joint_qd,
                ],
                outputs=[b.diagnostics().forward_mismatch],
                device=device,
                record_tape=False,
            )
        for shadow, forward, out in (
            (b.shadow_q, b.forward_joint_q, state_out.joint_q),
            (b.shadow_qd, b.forward_joint_qd, state_out.joint_qd),
        ):
            wp.launch(_straight_through_copy, dim=out.shape[0], inputs=[shadow, forward], outputs=[out], device=device)

    def _barrier_bands(self, device) -> list[tuple[int, int, int]]:
        """(lanes, min_slots, max_slots) per barrier launch: one warp per small world, four or eight per large one."""
        if not wp.get_device(device).is_cuda:
            return [(1, -1, self.barrier_max_slots)]
        top = self.barrier_max_slots
        bands = []
        low = -1
        for lanes, limit in ((TILE_LANES, 48), (4 * TILE_LANES, 128), (8 * TILE_LANES, top)):
            high = min(limit, top)
            bands.append((lanes, low, high))
            if high == top:
                break
            low = high
        return bands

    def _reserve_rows(self, launch, slot_counter: wp.array, world_index=None, ordered: bool = False) -> None:
        """Reserve one row family like the default's _reserve_rows: per world in articulation order if ordered."""
        solver = self.solver
        world_index = solver._articulation_world_index if world_index is None else world_index
        # The reservation scans launch without record_tape; the rows they reserve are frozen topology.
        with _untaped():
            solver._reserve_rows(world_index, slot_counter, launch, ordered=ordered)

    def _reserve_mimic_rows(self, c: _ContactBuffers, joint_q: wp.array) -> None:
        """The default's mimic rows; their violation ``phi`` is taped from ``joint_q``."""
        solver = self.solver
        model = solver.model

        def launch(mode):
            wp.launch(
                allocate_mimic_slots,
                dim=solver._mimic_count,
                inputs=[
                    solver._mimic_equality,
                    solver._equality_enabled,
                    solver._mimic_world,
                    c.max_rows,
                ],
                outputs=[
                    solver._mimic_slot,
                    c.slot_counter,
                    solver._dense_first_rejected_slot,
                    solver._row_dropped_dense,
                    mode,
                    solver._row_cursor,
                ],
                device=model.device,
                record_tape=False,
            )

        self._reserve_rows(launch, c.slot_counter, solver._mimic_world_index, ordered=True)
        for size in solver._size_groups:
            if size not in solver._mimic_sizes:
                continue
            wp.launch(
                _taped_populate_mimic_J_for_size,
                dim=solver._n_arts_by_size[size],
                inputs=[
                    solver._articulation_dof_start,
                    solver._art_to_world,
                    solver._group_to_art[size],
                    solver._mimic_slot,
                    solver._mimic_art_start,
                    solver._mimic_art_list,
                    solver._mimic_dof0,
                    solver._mimic_dof1,
                    solver._mimic_q0,
                    solver._mimic_q1,
                    solver._mimic_equality,
                    solver._mimic_owner,
                    solver._equality_polycoef,
                    solver._joint_mimic_coeffs,
                    joint_q,
                ],
                outputs=[c.J[size], c.row_type, c.row_parent, c.row_mu, c.phi, c.target_velocity],
                device=model.device,
            )

    def _build_closure_rows(self, b: _StepBuffers, c: _ContactBuffers, state_in: State) -> None:
        """The default's loop-closure rows, taped from the step's poses (see :mod:`.differentiable_closures`)."""
        solver = self.solver
        model = solver.model
        device = model.device
        count = solver._connect_count

        def launch(mode):
            wp.launch(
                allocate_connect_slots,
                dim=count,
                inputs=[
                    solver._connect_joint,
                    solver._connect_rows,
                    model.joint_enabled,
                    solver._connect_world,
                    c.max_rows,
                ],
                outputs=[
                    solver._connect_slot,
                    c.slot_counter,
                    solver._dense_first_rejected_slot,
                    solver._row_dropped_dense,
                    mode,
                    solver._row_cursor,
                ],
                device=device,
                record_tape=False,
            )

        self._reserve_rows(launch, c.slot_counter, solver._connect_world_index, ordered=True)
        # The step keeps its own slots: the backward replays this step's rows, not the latest step's.
        wp.copy(c.closure_slot, solver._connect_slot)
        closure = (
            c.closure_slot,
            solver._connect_art,
            solver._connect_joint,
            solver._connect_body_p,
            solver._connect_body_c,
            solver._connect_rows,
            solver._connect_parent_prescribed,
            self._closure_dof_start,
            self._closure_dofs,
        )
        wp.launch(
            self._ordered(closures.closure_geometry),
            dim=count,
            inputs=[
                *closure,
                model.joint_axis,
                model.joint_qd_start,
                model.joint_X_p,
                model.joint_X_c,
                b.body_q,
                state_in.body_qd,
                model.body_com,
                b.articulation_origin,
                self.body_dof_chain,
                solver._kinematic_dof_mask,
            ],
            outputs=[c.closure_midpoint, c.closure_lever, c.closure_phi_raw, c.closure_target_raw, c.closure_dir_raw],
            device=device,
        )
        wp.launch(
            self._ordered(closures.closure_raw_jacobian),
            dim=c.closure_J_raw.shape,
            inputs=[
                c.closure_slot,
                solver._connect_art,
                solver._connect_body_p,
                solver._connect_body_c,
                solver._connect_rows,
                solver._connect_parent_prescribed,
                self._closure_dof_start,
                self._closure_dofs,
                self.dof_joint,
                model.joint_type,
                model.joint_child,
                model.joint_X_c,
                b.body_q,
                model.body_com,
                b.joint_S_s,
                b.articulation_origin,
                self.body_dof_chain,
                c.closure_lever,
                c.closure_dir_raw,
            ],
            outputs=[c.closure_J_raw],
            device=device,
        )
        wp.launch(
            closures.closure_row_basis,
            dim=count,
            inputs=[
                c.closure_slot,
                solver._connect_rows,
                self._closure_dof_start,
                self._closure_dofs,
                solver._kinematic_dof_mask,
                c.closure_J_raw,
                int(solver._connect_basis != CONNECT_BASIS_WORLD),
                CONNECT_ROW_REL_TOL,
            ],
            outputs=[c.closure_basis, c.closure_live],
            device=device,
            record_tape=False,
        )
        c.closure_norm_sq.zero_()
        for size in solver._connect_sizes:
            wp.launch(
                closures.closure_rows_for_size,
                dim=count,
                inputs=[
                    solver._articulation_dof_start,
                    solver._art_to_world,
                    solver._group_to_art[size],
                    solver._art_group_idx,
                    size,
                    c.closure_slot,
                    solver._connect_art,
                    solver._connect_rows,
                    c.closure_J_raw,
                    c.closure_phi_raw,
                    c.closure_target_raw,
                    c.closure_basis,
                    c.closure_live,
                    c.closure_norm_sq,
                ],
                outputs=[
                    c.closure_inv_norm,
                    c.closure_phi_scaled,
                    c.J[size],
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    c.phi,
                    c.target_velocity,
                ],
                device=device,
            )

    def _reserve_drive_rows(self, c: _ContactBuffers, state_in: State, control: Control) -> None:
        """allocate_physx_drive_slots off the tape; the rows' targets and errors are written on it."""
        solver = self.solver
        model = solver.model

        def launch(mode):
            wp.launch(
                allocate_physx_drive_slots,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    solver._articulation_dof_start,
                    solver._articulation_H_rows,
                    model.joint_type,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    solver._art_to_world,
                    solver._constraint_art_active,
                    c.max_rows,
                ],
                outputs=[c.drive_slot, c.slot_counter, mode, solver._row_cursor],
                device=model.device,
                record_tape=False,
            )

        self._reserve_rows(launch, c.slot_counter)
        for size in solver._size_groups:
            wp.launch(
                _taped_populate_physx_drive_J_for_size,
                dim=solver._n_arts_by_size[size],
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    solver._articulation_dof_start,
                    model.joint_type,
                    model.joint_q_start,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_target_ke,
                    model.joint_target_kd,
                    model.joint_effort_limit,
                    state_in.joint_q,
                    control.joint_target_q,
                    model.joint_target_q_start,
                    control.joint_target_qd,
                    model.joint_velocity_limit,
                    0,
                    solver._art_to_world,
                    c.drive_slot,
                    solver._group_to_art[size],
                ],
                outputs=[
                    c.J[size],
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    c.phi,
                    c.target_velocity,
                    c.drive_stiffness,
                    c.drive_damping,
                    c.drive_geom_error,
                    c.drive_max_force,
                    c.drive_velocity_limit_rows,
                ],
                device=model.device,
            )

    def _reserve_joint_limit_rows(self, c: _ContactBuffers, joint_q: wp.array, v_hat: wp.array, dt: float) -> None:
        """build_joint_limit_rows' rows; the gaps are recomputed on the tape by _joint_limit_gap."""
        solver = self.solver
        model = solver.model

        def launch(mode):
            for size in solver._joint_limit_sizes:
                wp.launch(
                    _reserve_joint_limit_rows,
                    dim=solver._n_arts_by_size[size],
                    inputs=[
                        solver._articulation_dof_start,
                        solver._art_to_world,
                        solver._group_to_art[size],
                        solver._joint_limit_q_index,
                        model.joint_limit_lower,
                        model.joint_limit_upper,
                        joint_q,
                        solver._joint_limit_gap,
                        v_hat,
                        solver._joint_limit_activation_speed_scale,
                        dt,
                        c.max_rows,
                        size,
                        mode,
                    ],
                    outputs=[
                        c.slot_counter,
                        c.J[size],
                        c.row_type,
                        c.row_parent,
                        c.row_mu,
                        c.phi,
                        c.target_velocity,
                        c.limit_coordinate,
                        c.limit_dof,
                        solver._row_cursor,
                    ],
                    device=model.device,
                    record_tape=False,
                )

        self._reserve_rows(launch, c.slot_counter)

    def _reserve_velocity_limit_rows(self, c: _ContactBuffers, v_hat: wp.array) -> None:
        """The default's velocity-limit rows: constant Jacobian and target, gated on the predicted velocity."""
        solver = self.solver
        model = solver.model

        def launch(mode):
            wp.launch(
                allocate_joint_velocity_limit_slots,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    solver._articulation_dof_start,
                    solver._articulation_H_rows,
                    model.joint_type,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_velocity_limit,
                    v_hat,
                    solver._velocity_limit_activation_fraction,
                    c.drive_slot,
                    int(solver._velocity_limits_fused),
                    solver._art_to_world,
                    c.max_rows,
                    solver._constraint_art_active,
                ],
                outputs=[
                    solver._velocity_limit_slot,
                    solver._velocity_limit_sign,
                    c.slot_counter,
                    mode,
                    solver._row_cursor,
                ],
                device=model.device,
                record_tape=False,
            )

        self._reserve_rows(launch, c.slot_counter)
        for size in solver._size_groups:
            wp.launch(
                populate_joint_velocity_limit_J_for_size,
                dim=solver._n_arts_by_size[size],
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    solver._articulation_dof_start,
                    model.joint_type,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    model.joint_velocity_limit,
                    solver._art_to_world,
                    solver._velocity_limit_slot,
                    solver._velocity_limit_sign,
                    solver._group_to_art[size],
                ],
                outputs=[
                    c.J[size],
                    c.row_type,
                    c.row_parent,
                    c.row_mu,
                    c.phi,
                    c.target_velocity,
                ],
                device=model.device,
                record_tape=False,
            )

    def _build_friction_patches(
        self, b: _StepBuffers, c: _ContactBuffers, state_in: State, contacts: Contacts, dt: float
    ) -> None:
        """Build this step's friction patches with the default's builder, off the tape.

        The anchors' body-frame points are frozen; the rows follow the anchors with the step's poses, and the carried
        displacement's derivative chains to the previous step's poses and displacement (_patch_history_delta).
        """
        solver = self.solver
        model = solver.model
        wp.launch(
            _copy_transforms,
            dim=model.body_count,
            inputs=[b.body_q],
            outputs=[c.patch_q0],
            device=model.device,
            record_tape=False,
        )
        if not self.production_forward:
            # The production forward's default step built them already.
            solver._friction_patches.build(
                model,
                _PoseView(c.patch_q0),
                contacts,
                contact_gap_limit=solver._contact_gap_limit,
                friction_gap_limit=solver._friction_gap,
                shape_material_mu=solver._shape_mu,
                angular_mu=(
                    solver._free_rigid_mu_torsional,
                    solver._free_rigid_mu_rolling,
                    solver._free_rigid_route_body,
                    free_rigid_friction_modes(solver),
                )
                if solver._free_rigid_angular_rows
                else None,
                dt=dt,
                record_tape=False,
            )
        view = solver._friction_patches.view
        # Taped kernels read per-step copies: the next step's build rewrites the solver's patch arrays.
        for name in ("weight", "next_contact", "point_a", "point_b", "phi"):
            wp.copy(getattr(c.patch_view, name), getattr(view, name))
        wp.copy(c.patch_source, solver._friction_patches.current.source)
        self._record_patch_history(b, c, state_in, contacts)
        wp.launch(
            _patch_local_points,
            dim=c.capacity,
            inputs=[
                contacts.rigid_contact_count,
                contacts.rigid_contact_shape0,
                contacts.rigid_contact_shape1,
                model.shape_body,
                c.patch_q0,
                view.point_a,
                view.point_b,
            ],
            outputs=[c.patch_local_a, c.patch_local_b],
            device=model.device,
            record_tape=False,
        )

    def _keep_patch_history(self) -> None:
        """Copy the carried history the linearization reads before the production forward's default step replaces it.

        The carry maps read only the previous anchors' normals and anchor points, and the previous poses.
        """
        patches = self.solver._friction_patches
        previous = patches.previous
        if self._patch_history_kept is None:
            frame = _PatchFrame()
            for name in _PatchFrame.vars:
                count = previous.normal.shape[0] if name in ("normal", "anchor_a", "anchor_b") else 0
                setattr(
                    frame, name, wp.empty(count, dtype=getattr(previous, name).dtype, device=previous.normal.device)
                )
            self._patch_history_kept = (frame, wp.empty_like(patches.previous_q))
        frame, q = self._patch_history_kept
        wp.launch(
            _copy_kept_patch_history,
            dim=max(frame.normal.shape[0], q.shape[0]),
            inputs=[previous.normal, previous.anchor_a, previous.anchor_b, patches.previous_q],
            outputs=[frame.normal, frame.anchor_a, frame.anchor_b, q],
            device=q.device,
            record_tape=False,
        )

    def _record_patch_history(self, b: _StepBuffers, c: _ContactBuffers, state_in: State, contacts: Contacts) -> None:
        """Record the carried displacement's derivative: frozen carry maps off the tape, then the taped delta.

        The chain links to the previous step's buffers only when they hold the history this build carried; otherwise
        (first step, another solver's state) the history is a constant, as for anchors born before a tape.
        """
        solver = self.solver
        device = solver.model.device
        patches = solver._friction_patches
        previous = getattr(state_in, "_steel_differentiable_buffers", None)
        linked = (
            self._patch_history_chain
            and previous is not None
            and previous is self._patch_history_buffers
            and previous.contacts is not None
            and previous.contacts.patch_delta.shape == c.patch_delta.shape
        )
        previous_frame, carried_q = (
            self._patch_history_kept if self.production_forward else (patches.previous, patches.previous_q)
        )
        wp.copy(c.patch_history_previous_q, previous.body_q if linked else carried_q)
        previous_q = previous.body_q if linked else c.patch_history_previous_q
        previous_delta = previous.contacts.patch_delta if linked else c.patch_history_zero
        n = c.patch_delta.shape[0]
        wp.launch(
            _patch_history_coefficients,
            dim=n,
            inputs=[
                contacts.rigid_contact_count,
                patches.current,
                previous_frame,
                patches.view.point_a,
                c.patch_q0,
                c.patch_history_previous_q,
            ],
            outputs=[
                c.patch_history_source,
                c.patch_history_partner,
                c.patch_history_carry,
                c.patch_history_carry_partner,
                c.patch_history_normal,
                c.patch_history_bodies,
            ],
            device=device,
            record_tape=False,
        )
        c.patch_delta.zero_()
        c.patch_delta_row.zero_()
        wp.launch(
            _patch_history_delta,
            dim=n,
            inputs=[
                c.count,
                c.patch_history_source,
                c.patch_history_partner,
                c.patch_history_carry,
                c.patch_history_carry_partner,
                c.patch_history_normal,
                c.patch_history_bodies,
                c.patch_view.point_a,
                b.body_q,
                c.patch_q0,
                previous_q,
                c.patch_history_previous_q,
                previous_delta,
            ],
            outputs=[c.patch_delta, c.patch_delta_row],
            device=device,
        )

    def _link_patch_rows(self, c: _ContactBuffers, contacts: Contacts) -> None:
        """link_patch_rows on each route's rows, then each normal row's region, for the pooled normal load."""
        solver = self.solver
        device = solver.model.device
        for route in (0, 1):
            wp.launch(
                link_patch_rows,
                dim=c.capacity,
                inputs=[
                    c.count,
                    solver._friction_patches.view,
                    c.world,
                    c.slot,
                    c.path,
                    c.slots_needed,
                    route,
                    c.row_parent,
                    c.row_mu,
                ],
                device=device,
                record_tape=False,
            )
        wp.launch(
            _patch_rings,
            dim=solver._world_count,
            inputs=[c.row_count, c.row_type, c.row_parent],
            outputs=[c.ring],
            device=device,
            record_tape=False,
        )
        if solver._friction_patch_ellipsoid:
            wp.launch(
                _ellipsoid_partners,
                dim=solver._world_count,
                inputs=[c.row_count, c.row_type, c.row_parent, c.row_mu],
                outputs=[c.ellipsoid_partner, c.ring],
                device=device,
                record_tape=False,
            )

    def _publish_observables(
        self,
        b: _StepBuffers,
        state_in: State,
        state_out: State,
        contacts: Contacts | None,
        dt: float,
        observables: SolverBase.Observables | None,
        stage_qd: wp.array,
    ) -> None:
        """CONTACT_F and BODY_PARENT_F from this step's solved impulses, on the tape."""
        # Deferred: the solver module imports this one.
        from ..solver import SolverBase  # noqa: PLC0415

        solver = self.solver
        model = solver.model
        device = model.device
        contact_kind, parent_kind = SolverBase.ObservableKind.CONTACT_F, SolverBase.ObservableKind.BODY_PARENT_F
        contact_f = (
            observables.contact_f if observables is not None and observables.is_requested(contact_kind) else None
        )
        body_parent_f = (
            observables.body_parent_f if observables is not None and observables.is_requested(parent_kind) else None
        )
        c = b.contacts if contacts is not None else None
        inv_dt = 1.0 / dt
        if contact_f is not None:
            if c is None or not model.joint_count:
                contact_f.zero_()
            else:
                # The rolling and spin rows' torques replace the angular part, as the default step reports them.
                angular = solver._free_rigid_angular_rows
                force = b.observable_buffers().contact_force(contact_f.shape[0]) if angular else contact_f
                wp.launch(
                    _taped_compute_contact_spatial_force_from_impulses,
                    dim=contact_f.shape[0],
                    inputs=[c.count, c.normal, *_contact_force_inputs(c), inv_dt, contacts.rigid_contact_max],
                    outputs=[force],
                    device=device,
                )
                if angular:
                    wp.launch(
                        _contact_f_with_angular_torques,
                        dim=contact_f.shape[0],
                        inputs=[
                            c.count,
                            contacts.rigid_contact_max,
                            c.world,
                            c.slot,
                            c.path,
                            c.slots_needed,
                            c.normal,
                            c.row_count,
                            c.row_type,
                            c.impulses[-1],
                            inv_dt,
                            force,
                        ],
                        outputs=[contact_f],
                        device=device,
                    )
        if body_parent_f is None:
            return
        if not model.articulation_count:
            body_parent_f.zero_()
        else:
            o = b.observable_buffers()
            # The wrench kernels accumulate, and an output state is stepped into again.
            o.contact_wrench.zero_()
            o.dense_slot_contact.fill_(-1)
            if c is not None and contacts.rigid_contact_max:
                wp.launch(
                    self._ordered(_taped_accumulate_contact_wrenches_from_impulses),
                    dim=c.capacity,
                    inputs=[
                        c.count,
                        c.capacity,
                        c.point0,
                        c.point1,
                        c.normal,
                        c.shape0,
                        c.shape1,
                        c.margin0,
                        c.margin1,
                        model.shape_body,
                        b.body_q,
                        solver._body_to_articulation,
                        b.articulation_origin,
                        *_contact_force_inputs(c),
                        int(solver._contact_shared_anchor),
                        int(solver._contact_friction_shared_anchor),
                        c.patch_view if solver._friction_anchors_enabled else solver._friction_patches.view,
                        inv_dt,
                    ],
                    outputs=[o.contact_wrench, o.dense_slot_contact, None, None],
                    device=device,
                )
                if solver._free_rigid_angular_rows:
                    impulses = c.impulses[-1]
                    wp.launch(
                        self._ordered(_taped_accumulate_free_rigid_angular_wrenches_from_impulses),
                        dim=c.capacity,
                        inputs=[
                            c.count,
                            c.capacity,
                            c.world,
                            c.slot,
                            c.path,
                            c.slots_needed,
                            c.normal,
                            c.shape0,
                            c.shape1,
                            model.shape_body,
                            c.row_count,
                            c.row_type,
                            impulses,
                            c.row_count,
                            c.row_type,
                            impulses,
                            c.row_count,
                            c.row_type,
                            impulses,
                            inv_dt,
                        ],
                        outputs=[o.contact_wrench, None],
                        device=device,
                    )
                if solver._contact_torsion_enabled:
                    # The step's spin rows turn about their lead contact's normal (stop-gradient).
                    wp.launch(
                        _lead_contact_torsion_axis,
                        dim=o.dense_slot_contact.shape,
                        inputs=[c.row_count, c.row_type, c.row_parent, o.dense_slot_contact, c.normal],
                        outputs=[o.torsion_row_axis],
                        device=device,
                        record_tape=False,
                    )
                    wp.launch(
                        self._ordered(_taped_accumulate_torsion_wrenches_from_impulses),
                        dim=o.dense_slot_contact.shape,
                        inputs=[
                            c.row_count,
                            c.row_type,
                            c.row_parent,
                            c.impulses[-1],
                            o.torsion_row_axis,
                            o.dense_slot_contact,
                            0,
                            c.count,
                            c.capacity,
                            c.world,
                            c.slot,
                            c.path,
                            c.shape0,
                            c.shape1,
                            model.shape_body,
                            inv_dt,
                        ],
                        outputs=[o.contact_wrench, None],
                        device=device,
                    )
            prescale = None
            if stage_qd is not state_in.joint_qd:
                # The dynamics start from the prescaled velocities; the acceleration is measured from the input.
                wp.launch(
                    _taped_subtract_arrays,
                    dim=model.joint_dof_count,
                    inputs=[state_in.joint_qd, stage_qd],
                    outputs=[o.prescale],
                    device=device,
                )
                prescale = o.prescale
            wp.launch(
                _taped_eval_post_solve_parent_wrenches,
                dim=model.articulation_count,
                inputs=[
                    model.articulation_start,
                    solver._articulation_joint_end,
                    model.joint_parent,
                    model.joint_child,
                    model.joint_qd_start,
                    model.joint_dof_dim,
                    b.joint_S_s,
                    b.joint_qdd_out,
                    prescale,
                    inv_dt,
                    b.body_f_s,
                    state_in.body_f if state_in.body_count else None,
                    o.contact_wrench,
                    model.body_flags,
                    b.body_q,
                    model.body_com,
                    None,
                    model.body_mass,
                    model.body_inertia,
                    b.articulation_origin,
                    solver._dynamics_art_active,
                    o.body_a_s,
                    o.body_ft_s,
                ],
                outputs=[body_parent_f],
                device=device,
            )
            wp.launch(
                _taped_zero_unattached_parent_wrenches,
                dim=model.body_count,
                inputs=[solver._body_to_articulation],
                outputs=[body_parent_f],
                device=device,
            )

    def finish_friction_patches(self, b: _StepBuffers, state_out: State, contacts: Contacts | None, dt: float) -> None:
        """Cache the solved patch friction and the poses for the next step's history, as the default step does."""
        solver = self.solver
        if not solver._friction_anchors_enabled:
            return
        if self.production_forward:
            # The default step finished and stored the patches.
            self._patch_history_buffers = None if contacts is None else b
            return
        if contacts is None:
            solver._friction_patches.previous.valid.zero_()
            self._patch_history_buffers = None
            return
        c = b.contacts
        model = solver.model
        for route in (0, 1):
            wp.launch(
                finish_patch_impulses,
                dim=c.capacity,
                inputs=[
                    c.count,
                    solver._friction_patches.current,
                    c.patch_q0,
                    state_out.body_q,
                    state_out.body_qd,
                    model.body_com,
                    solver._body_to_articulation,
                    contacts.rigid_contact_surface_velocity,
                    c.world,
                    c.slot,
                    c.path,
                    c.slots_needed,
                    route,
                    c.row_parent,
                    c.row_mu,
                    c.impulses[-1],
                    dt,
                ],
                device=model.device,
                record_tape=False,
            )
        with _untaped():
            solver._friction_patches.store(_PoseView(c.patch_q0))
        self._patch_history_buffers = b

    def _reserve_rigid_velocity_limit_rows(self, c: _ContactBuffers, v_hat: wp.array) -> None:
        """The free bodies' velocity-limit rows, which the matrix-free route reserves after its contact rows."""
        solver = self.solver
        model = solver.model
        is_free_rigid = solver._dummy_is_free_rigid if solver._is_free_rigid is None else solver._is_free_rigid

        def launch(mode):
            wp.launch(
                allocate_rigid_velocity_limit_slots,
                dim=solver._free_rigid_body_count,
                inputs=[
                    solver._free_rigid_body_indices,
                    solver._body_to_articulation,
                    solver._art_to_world,
                    is_free_rigid,
                    model.body_flags,
                    solver._rigid_body_max_linear_velocity,
                    solver._rigid_body_max_angular_velocity,
                    solver._articulation_root_dof_start,
                    v_hat,
                    solver._free_root_anchor,
                    solver._velocity_limit_activation_fraction,
                    c.max_rows,
                    solver._constraint_art_active,
                ],
                outputs=[
                    solver._rigid_velocity_limit_slot,
                    solver._rigid_velocity_limit_sign,
                    c.row_count,
                    mode,
                    solver._row_cursor,
                ],
                device=model.device,
                record_tape=False,
            )

        self._reserve_rows(launch, c.row_count, solver._rigid_velocity_limit_world_index)
        wp.launch(
            _rigid_velocity_limit_rows,
            dim=solver._free_rigid_body_count,
            inputs=[
                solver._free_rigid_body_indices,
                solver._body_to_articulation,
                solver._art_to_world,
                solver._art_group_idx,
                solver._free_root_anchor,
                solver._rigid_body_max_linear_velocity,
                solver._rigid_body_max_angular_velocity,
                solver._rigid_velocity_limit_slot,
                solver._rigid_velocity_limit_sign,
            ],
            outputs=[
                c.J[6],
                c.row_type,
                c.row_parent,
                c.row_mu,
                c.phi,
                c.target_velocity,
            ],
            device=model.device,
            record_tape=False,
        )
        wp.launch(
            _clamp_row_count,
            dim=solver._world_count,
            inputs=[c.max_rows],
            outputs=[c.row_count, self.status.row_dropped_dense],
            device=model.device,
            record_tape=False,
        )

    def _assign_slots_by_world(self, c: _ContactBuffers, contacts: Contacts) -> None:
        """_assign_contact_slots_by_world on this step's routes: rows reserved in contact order."""
        solver = self.solver
        device = solver.model.device
        count = contacts.rigid_contact_max
        segment_count = solver._contact_segment_count
        slots_needed = solver._sorted_contact_slots_needed[: count + 1]
        slot_offsets = solver._sorted_contact_slot_offsets[: count + 1]
        segment_start, segment_end = solver._contact_segments[0], solver._contact_segments[1]
        wp.launch(
            fill_contact_family_sort_keys,
            dim=count,
            inputs=[c.count, c.path, c.world, segment_count, count],
            outputs=[solver._contact_sort_keys, solver._contact_sort_values, solver._contact_slot_scan_length],
            device=device,
            record_tape=False,
        )
        wp.utils.radix_sort_pairs(
            solver._contact_sort_keys, solver._contact_sort_values, count, end_bit=solver._contact_sort_end_bit
        )
        solver._contact_segments.zero_()
        wp.launch(
            find_contact_family_segments,
            dim=count + 1,
            inputs=[solver._contact_sort_keys, solver._contact_sort_values, c.slots_needed, count, segment_count],
            outputs=[segment_start, segment_end, slots_needed],
            device=device,
            record_tape=False,
        )
        scan_with_total(
            slots_needed,
            slot_offsets,
            solver._contact_slot_scan_length,
            solver._ordered_scan_total,
            solver._ordered_scan_scratch,
        )
        wp.launch(
            assign_world_contact_slots,
            dim=count,
            inputs=[
                solver._contact_sort_keys,
                solver._contact_sort_values,
                segment_start,
                segment_end,
                slot_offsets,
                c.slots_needed,
                segment_count,
                solver._articulation_constraint_max,
                solver._free_body_constraint_max,
                solver._propagation_max_constraints,
                c.slot_counter,
                c.mf_slot_counter,
                c.propagation_slot_counter,
            ],
            outputs=[
                c.path,
                c.slot,
                c.dense_world_flag,
                self.status.row_dropped_dense,
                self.status.row_dropped_mf,
                self.status.row_dropped_propagation,
                self.status.dense_first_rejected_slot,
                c.mf_first_rejected,
                c.propagation_first_rejected,
            ],
            device=device,
            record_tape=False,
        )
        wp.launch(
            advance_world_contact_counters,
            dim=segment_count,
            inputs=[segment_start, segment_end, slot_offsets],
            outputs=[c.slot_counter, c.mf_slot_counter, c.propagation_slot_counter],
            device=device,
            record_tape=False,
        )

    def _contact_rows(
        self, b: _StepBuffers, c: _ContactBuffers, contacts: Contacts | None, route: _ContactRoute, patches: bool
    ) -> None:
        """Row metadata and Jacobians of the contacts ``route`` assigns rows; the contact normal is stop-gradient."""
        solver = self.solver
        model = solver.model
        device = model.device
        if self.contact_geometry_derivatives and contacts is not None:
            wp.launch(
                _prepare_contact_geometry,
                dim=c.capacity,
                inputs=[
                    c.count,
                    c.point0,
                    c.point1,
                    c.normal,
                    c.shape0,
                    c.shape1,
                    c.margin0,
                    c.margin1,
                    route.path,
                    route.slot,
                    model.shape_body,
                    model.shape_type,
                    model.shape_scale,
                    model.shape_transform,
                    b.body_q,
                ],
                outputs=[
                    c.geom_kind,
                    c.geom_seg0,
                    c.geom_seg1,
                    c.geom_delta_p0,
                    c.geom_delta_p1,
                    c.geom_delta_n,
                ],
                device=device,
                record_tape=False,
            )
            wp.launch(
                self._ordered(_taped_contact_geometry_eval),
                dim=c.capacity,
                inputs=[
                    c.count,
                    c.shape0,
                    c.shape1,
                    c.margin0,
                    c.margin1,
                    c.geom_kind,
                    c.geom_seg0,
                    c.geom_seg1,
                    c.geom_delta_p0,
                    c.geom_delta_p1,
                    c.geom_delta_n,
                    c.point0,
                    c.point1,
                    c.normal,
                    model.shape_body,
                    model.shape_scale,
                    model.shape_transform,
                    b.body_q,
                ],
                outputs=[c.geom_point0, c.geom_point1, c.geom_normal],
                device=device,
            )
            pt0, pt1, nrm = c.geom_point0, c.geom_point1, c.geom_normal
        else:
            pt0, pt1, nrm = c.point0, c.point1, c.normal
        routes = [
            c.count,
            pt0,
            pt1,
            nrm,
            c.shape0,
            c.shape1,
            c.margin0,
            c.margin1,
            route.world,
            route.slot,
        ]
        wp.launch(
            _dense_contact_row_kinds,
            dim=c.capacity,
            inputs=[
                c.count,
                c.normal,
                c.shape0,
                c.shape1,
                route.world,
                route.slot,
                route.path,
                route.slots_needed,
                solver._shape_mu,
                model.shape_material_friction_mode,
                solver._friction_combine_id,
                free_rigid_friction_modes(solver),
                solver._free_rigid_mu_torsional,
                solver._free_rigid_mu_rolling,
            ],
            outputs=[c.row_type, c.row_parent, c.row_mu],
            device=device,
            record_tape=False,
        )
        tape = wp._src.context.runtime.tape
        mu_grad = model.shape_material_mu.grad if model.shape_material_mu is not None else None
        if self.friction_gradients and tape is not None and mu_grad is not None:
            scatter_inputs = [
                c.count,
                c.normal,
                c.shape0,
                c.shape1,
                route.world,
                route.slot,
                route.path,
                route.slots_needed,
                solver._shape_mu,
                model.shape_material_friction_mode,
                solver._friction_combine_id,
                float(solver._contact_friction_scale),
                c.row_mu,
                c.row_mu.grad,
                int(solver._contact_torsion_enabled),
                c.torsion_group,
                c.row_parent,
            ]
            deferred = self._deferred_mu_scatter
            if deferred is not None:
                # Runs after the leaving world-adjoint check (_record_deferred_mu_scatter), which flags the worlds
                # whose step it rejects; their coefficient adjoints are dropped with their other input adjoints.
                scatter_inputs += [b.diagnostics().flags, self._rejected_world_flags()]
            else:
                scatter_inputs += [None, 0]

            def scatter_row_mu_grad():
                wp.launch(
                    _scatter_contact_row_mu_grad,
                    dim=c.capacity,
                    inputs=scatter_inputs,
                    outputs=[mu_grad],
                    device=device,
                )

            if deferred is not None:
                deferred.append(scatter_row_mu_grad)
            else:
                tape.record_func(scatter_row_mu_grad, [model.shape_material_mu])
        wp.launch(
            self._ordered(_dense_contact_rows),
            dim=c.capacity,
            inputs=[
                *routes,
                route.art_a,
                route.art_b,
                route.path,
                model.shape_body,
                b.body_q,
                b.body_v_s,
                None if contacts is None else contacts.rigid_contact_surface_velocity,
                solver._contact_surface_normal_velocity,
                solver._prescribed_articulation,
                b.articulation_origin,
                solver._shape_restitution,
                solver._restitution_combine_id,
                solver._rebound_velocity_threshold,
                int(solver._contact_shared_anchor),
                solver._rigid_body_max_depenetration_velocity,
            ],
            outputs=[c.phi, c.target_velocity, c.row_rebound_velocity, c.row_max_depenetration],
            device=device,
        )
        wp.launch(
            self._ordered(_dense_contact_friction_rows),
            dim=c.capacity,
            inputs=[
                *routes,
                route.art_a,
                route.art_b,
                route.path,
                route.slots_needed,
                model.shape_body,
                b.body_q,
                b.body_v_s,
                None if contacts is None else contacts.rigid_contact_surface_velocity,
                solver._prescribed_articulation,
                b.articulation_origin,
                int(solver._contact_shared_anchor),
                free_rigid_friction_modes(solver),
                solver._free_rigid_mu_torsional,
                solver._free_rigid_mu_rolling,
                int(solver._contact_friction_shared_anchor),
                int(patches),
                c.patch_view.point_a if patches else c.patch_local_a,
                c.patch_view.phi if patches else c.patch_phi_unused,
                c.patch_source if patches else route.slot,
                c.patch_delta_row if patches else c.patch_local_a,
                c.patch_local_a,
                c.patch_local_b,
                c.patch_q0,
            ],
            outputs=[c.phi, c.target_velocity],
            device=device,
        )
        for size in solver._size_groups:
            use_custom_j_adj = (
                not solver._ordered_rows
                and not self.contact_geometry_derivatives
                and wp._src.context.runtime.tape is not None
            )
            wp.launch(
                self._ordered(_dense_contact_jacobian),
                dim=(c.capacity, size),
                inputs=[
                    c.count,
                    pt0,
                    pt1,
                    nrm,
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
                    self.body_dof_chain,
                    b.joint_S_s,
                    model.shape_body,
                    b.body_q,
                    int(solver._contact_shared_anchor),
                    free_rigid_friction_modes(solver),
                    solver._free_rigid_mu_torsional,
                    solver._free_rigid_mu_rolling,
                    int(solver._contact_friction_shared_anchor),
                    int(patches),
                    c.patch_view.point_a if patches else c.patch_local_a,
                    c.patch_view.point_b if patches else c.patch_local_b,
                    c.patch_local_a,
                    c.patch_local_b,
                    c.patch_q0,
                ],
                outputs=[c.J[size]],
                device=device,
                record_tape=not use_custom_j_adj,
            )
            if use_custom_j_adj:
                self._record_dense_contact_jacobian_adjoint(b, c, route, pt0, pt1, nrm, size, patches)

    def _append_band_rows(self, b: _StepBuffers, c: _ContactBuffers, contacts: Contacts) -> wp.array:
        """Rows of backward-only contacts after every world's forward rows; returns the per-world total row count.

        Band contacts are the ones the forward gated out with a gap of at most ``backward_contact_band``. Each takes a
        normal and two friction rows that the PGS never sweeps, so their forward impulse stays zero.
        """
        solver = self.solver
        model = solver.model
        device = model.device
        gate = solver.contact_gap_gate
        if gate is None or not gate < self.backward_contact_band:
            raise ValueError(
                f"backward_contact_band={self.backward_contact_band} needs a smaller contact_gap_gate, got {gate}"
            )
        wp.launch(
            _band_contact_candidates,
            dim=c.capacity,
            inputs=[
                c.count,
                c.point0,
                c.point1,
                c.normal,
                c.shape0,
                c.shape1,
                c.margin0,
                c.margin1,
                c.path,
                model.shape_body,
                b.body_q,
                solver._body_to_articulation,
                solver._art_to_world,
                solver._articulation_response_dof_count,
                model.body_flags,
                solver._body_has_response_dofs,
                float(gate),
                float(self.backward_contact_band),
            ],
            outputs=[c.band_world, c.band_slot, c.band_art_a, c.band_art_b, c.band_path, c.band_slots_needed],
            device=device,
            record_tape=False,
        )
        wp.launch(
            _assign_band_rows,
            dim=solver._world_count,
            inputs=[c.count, c.capacity, c.band_world, c.row_count, self.band_rows],
            outputs=[
                c.band_slot,
                c.band_path,
                c.band_slots_needed,
                c.total_row_count,
                c.band_count,
                c.band_dropped,
                self.barrier_status,
            ],
            device=device,
            record_tape=False,
        )
        if self.world_diagnostics:
            diagnostics = b.diagnostics()
            wp.copy(diagnostics.band_rows, c.band_count)
            wp.copy(diagnostics.band_dropped, c.band_dropped)
        self._contact_rows(b, c, contacts, c.band_route, False)
        return c.total_row_count

    def _gather_torsion_rows(self, b: _StepBuffers, c: _ContactBuffers) -> None:
        """Append the default step's spin rows, in its order, from its device grouping; capturable.

        Each contact of a default-step group points its normal row at the group's spin row; the group's lead
        writes the row (coefficient, radius, target) and its Jacobian follows the lead normal on the tape.
        """
        solver = self.solver
        device = solver.model.device
        worlds = solver._world_count
        flags = b.diagnostics().flags if self.world_diagnostics else b.layout_flags()
        if self._torsion_gather_scratch is None or self._torsion_gather_scratch[1].shape[0] != c.capacity:
            self._torsion_gather_scratch = (
                wp.zeros((worlds, 2), dtype=wp.int32, device=device),
                wp.zeros((c.capacity, 5), dtype=wp.int32, device=device),
                wp.zeros(c.capacity, dtype=wp.vec3, device=device),
            )
        bases, entries, normals = self._torsion_gather_scratch
        c.torsion_group.fill_(-1)
        wp.launch(
            _torsion_row_bases,
            dim=worlds,
            inputs=[solver._constraint_count, solver._row_type, c.rows],
            outputs=[bases, c.row_count, c.slot_counter, flags, self.status.row_dropped_dense],
            device=device,
            record_tape=False,
        )
        wp.launch(
            _gather_torsion_groups,
            dim=c.capacity,
            inputs=[
                c.count,
                c.world,
                c.slot,
                c.normal,
                c.shape0,
                c.shape1,
                solver.model.shape_body,
                solver._contact_path,
                solver._contact_slot,
                solver._contact_torsion_group,
                solver._row_type,
                solver._row_parent,
                solver._row_mu,
                solver._target_velocity,
                solver._torsion_row_radius,
                bases,
                c.rows,
            ],
            outputs=[
                c.torsion_group,
                c.row_type,
                c.row_parent,
                c.row_mu,
                c.phi,
                c.target_velocity,
                c.row_rebound_velocity,
                c.row_max_depenetration,
                c.torsion_radius,
                entries,
                normals,
            ],
            device=device,
            record_tape=False,
        )
        for size in solver._size_groups:
            wp.launch(
                self._ordered(_torsion_jacobian),
                dim=(c.capacity, size),
                inputs=[
                    entries,
                    normals,
                    size,
                    solver._body_to_articulation,
                    solver._articulation_response_dof_count,
                    solver._art_group_idx,
                    solver._articulation_dof_start,
                    self.body_dof_chain,
                    b.joint_S_s,
                ],
                outputs=[c.J[size]],
                device=device,
            )

    def _append_torsion_rows(self, b: _StepBuffers, c: _ContactBuffers, contacts: Contacts) -> None:
        """Append one spin row per touching contact group, as the default host torsion preparation does.

        The groups, rows and radii are frozen topology, built on the host off the tape; the spin rows' Jacobian
        follows the step's motion subspaces on the tape.
        """
        solver = self.solver
        device = solver.model.device
        if wp.get_stream(device).is_capturing:
            raise RuntimeError("differentiable=True contact torsion groups contacts on the host; step eagerly")
        view = _TorsionGroupingView(solver, c)
        c.torsion_group.fill_(-1)
        groups = _contact_groups(view, b, contacts)
        if not groups:
            return
        count = c.row_count.numpy()
        requested = count.copy()
        membership = np.full(c.torsion_group.shape, -1, dtype=np.int32)
        row_mu = c.row_mu.numpy()
        shape_radius = solver._contact_torsion_shape_radius.numpy()
        entries = []
        for group in groups:
            world = group[0].world
            budget = _group_budget(view, group, row_mu)
            if budget is None:
                continue
            coefficient, _anchors, touching = budget
            lead = touching[0]
            requested[world] += 1
            row = int(count[world])
            # Groups past the capacity get no row; their world is flagged below.
            if row >= solver._articulation_constraint_max:
                continue
            count[world] += 1
            radius = float(max(max(shape_radius[w.shape_a], shape_radius[w.shape_b]) for w in group))
            for witness in group:
                membership[world, witness.slot] = row
            entries.append((world, row, lead.slot, lead.body_a, lead.body_b, coefficient, radius, lead.normal))
        _flag_torsion_overflow(solver, requested, count)
        if not entries:
            return
        rows = wp.array(np.array([e[:5] for e in entries], dtype=np.int32), dtype=wp.int32, device=device)
        coefficients = wp.array(np.array([e[5:7] for e in entries], dtype=np.float32), dtype=wp.float32, device=device)
        normals = wp.array(np.array([e[7] for e in entries], dtype=np.float32), dtype=wp.vec3, device=device)
        c.torsion_group.assign(membership)
        c.row_count.assign(count)
        c.slot_counter.assign(count)
        wp.launch(
            _write_torsion_rows,
            dim=len(entries),
            inputs=[rows, coefficients],
            outputs=[
                c.row_type,
                c.row_parent,
                c.row_mu,
                c.phi,
                c.target_velocity,
                c.row_rebound_velocity,
                c.row_max_depenetration,
                c.torsion_radius,
            ],
            device=device,
            record_tape=False,
        )
        for size in solver._size_groups:
            wp.launch(
                self._ordered(_torsion_jacobian),
                dim=(len(entries), size),
                inputs=[
                    rows,
                    normals,
                    size,
                    solver._body_to_articulation,
                    solver._articulation_response_dof_count,
                    solver._art_group_idx,
                    solver._articulation_dof_start,
                    self.body_dof_chain,
                    b.joint_S_s,
                ],
                outputs=[c.J[size]],
                device=device,
            )


class _RowStatus:
    """The row-loss arrays the step's slot allocation writes: the solver's, or copies of them."""

    def __init__(self, solver: SolverSteel, own: bool):
        if own:
            self.row_dropped_all = wp.zeros_like(solver._row_dropped_all)
            self.dense_first_rejected_slot = wp.zeros_like(solver._dense_first_rejected_slot)
            self.cross_world_contacts = wp.zeros_like(solver._cross_world_contacts)
        else:
            self.row_dropped_all = solver._row_dropped_all
            self.dense_first_rejected_slot = solver._dense_first_rejected_slot
            self.cross_world_contacts = solver._cross_world_contacts
        self.row_dropped_dense = self.row_dropped_all[0]
        self.row_dropped_mf = self.row_dropped_all[1]
        self.row_dropped_propagation = self.row_dropped_all[2]


class _TorsionGroupingView:
    """The solver attributes the default torsion grouping reads, backed by one differentiable step's rows."""

    def __init__(self, solver: SolverSteel, c: _ContactBuffers):
        self.model = solver.model
        self._contact_torsion_shape_radius = solver._contact_torsion_shape_radius
        self._friction_anchors_enabled = solver._friction_anchors_enabled
        self._friction_patches = solver._friction_patches
        self._row_dropped_dense = solver._row_dropped_dense
        self._contact_path = c.path
        self._contact_slot = c.slot
        self._contact_world = c.world
        self._contact_slots_needed = c.slots_needed
        self._row_type = c.row_type
        self._row_parent = c.row_parent
        self._constraint_count = c.row_count


class _StepBuffers:
    """Intermediates of one differentiable step, kept alive with its output state."""

    def __init__(self, plan: DifferentiableStep):
        self.owner = plan
        self.written = True
        solver = plan.solver
        model = solver.model
        device = model.device

        self.gradients = _GradientPool(device)

        def zeros(shape, dtype=wp.float32):
            return self.gradients.array(shape, dtype)

        bodies, dofs = model.body_count, model.joint_dof_count
        self.body_q = zeros(bodies, wp.transform)
        self.body_q_com = zeros(bodies, wp.transform)
        self.articulation_origin = zeros(model.articulation_count, wp.vec3)
        self.joint_S_s = zeros(dofs, wp.spatial_vector)
        joints = max(model.joint_count, 1)
        self.joint_parent_q = zeros(joints, wp.transform)
        self.joint_origin = zeros(joints, wp.vec3)
        self.joint_v_j = zeros(joints, wp.spatial_vector)
        self.joint_c_app = zeros(joints, wp.spatial_vector)
        self.body_I_s = zeros(bodies, wp.spatial_matrix)
        self.body_I_c = zeros(bodies, wp.spatial_matrix)
        self.body_v_s = zeros(bodies, wp.spatial_vector)
        self.body_f_s = zeros(bodies, wp.spatial_vector)
        self.body_a_s = zeros(bodies, wp.spatial_vector)
        self.body_ft_s = zeros(bodies, wp.spatial_vector)
        self.body_fnet_s = zeros(bodies, wp.spatial_vector)
        self.tau_rigid = zeros(dofs)
        self.tau = zeros(dofs)
        self.drive_K = zeros(dofs)
        self.joint_qdd = zeros(dofs)
        self.joint_qdd_out = zeros(dofs)
        self.v_hat = zeros(dofs)
        self.qd_prescaled = zeros(dofs)
        self.velocity_limit_ratio = zeros(max(model.articulation_count, 1))
        self.velocity_limit_dof = wp.zeros(max(model.articulation_count, 1), dtype=wp.int32, device=device)
        self.solve_tmp = zeros(dofs)
        self.v_gyro = zeros(dofs)
        self.gyro_iterates = zeros((max(solver._free_root_joint_count, 1), _GYRO_MAX_MICROSTEPS + 1), wp.vec3)
        self.contacts = None
        self.observables = None
        self._diagnostics = None
        self._adjoint_snapshots = None
        self._forward = None
        self._layout_flags = None
        self.H = {}
        self.L = {}
        self.factor_tmp = {}
        for size in solver._size_groups:
            n_arts = solver._n_arts_by_size[size]
            self.H[size] = zeros((n_arts, size, size))
            self.L[size] = zeros((n_arts, size, size))
            self.factor_tmp[size] = zeros((n_arts, 2, size, size))
        self.gradients.allocate()

    def diagnostics(self) -> DifferentiableDiagnostics:
        if self._diagnostics is None:
            model = self.owner.solver.model
            worlds = max(model.world_count, 1)
            self._diagnostics = DifferentiableDiagnostics(
                adjoint_out=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                adjoint_in=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                flags=wp.zeros(worlds, dtype=wp.int32, device=model.device),
                barrier_residual=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                forward_residual=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                forward_mismatch=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                implicit_error=wp.zeros(worlds, dtype=wp.float32, device=model.device),
                band_rows=wp.zeros(worlds, dtype=wp.int32, device=model.device),
                band_dropped=wp.zeros(worlds, dtype=wp.int32, device=model.device),
            )
        return self._diagnostics

    def keep_forward(self, state_out: State) -> None:
        """Copy the production forward's output state, which the linearization graph then overwrites."""
        if self._forward is None:

            def like(array):
                return wp.empty_like(array, requires_grad=False)

            self._forward = (
                like(state_out.joint_q),
                like(state_out.joint_qd),
                like(state_out.body_q),
                like(state_out.body_qd),
                wp.zeros_like(state_out.joint_q, requires_grad=True),
                wp.zeros_like(state_out.joint_qd, requires_grad=True),
            )
        for target, source in zip(
            self._forward[:4], (state_out.joint_q, state_out.joint_qd, state_out.body_q, state_out.body_qd), strict=True
        ):
            wp.copy(target, source)
        for shadow in self._forward[4:]:
            shadow.grad.zero_()

    @property
    def forward_joint_q(self) -> wp.array:
        return self._forward[0]

    @property
    def forward_joint_qd(self) -> wp.array:
        return self._forward[1]

    @property
    def forward_body_q(self) -> wp.array:
        return self._forward[2]

    @property
    def forward_body_qd(self) -> wp.array:
        return self._forward[3]

    @property
    def shadow_q(self) -> wp.array:
        return self._forward[4]

    @property
    def shadow_qd(self) -> wp.array:
        return self._forward[5]

    def layout_flags(self) -> wp.array:
        """Per-world FORWARD_LAYOUT bits when world diagnostics are off."""
        if self._layout_flags is None:
            model = self.owner.solver.model
            self._layout_flags = wp.zeros(max(model.world_count, 1), dtype=wp.int32, device=model.device)
        return self._layout_flags

    def adjoint_snapshots(self, inputs: tuple) -> tuple:
        """Per-step copies of the input-state and control adjoints, taken before this step's backward."""
        # An output state may be reused on a new tape with different gradient-enabled inputs.
        if self._adjoint_snapshots is None:
            self._adjoint_snapshots = [None] * len(inputs)
        snapshots = []
        for i, array in enumerate(inputs):
            if array is None or array.grad is None:
                snapshots.append(None)
                continue
            if self._adjoint_snapshots[i] is None:
                self._adjoint_snapshots[i] = wp.empty_like(array.grad, requires_grad=False)
            snapshots.append(self._adjoint_snapshots[i])
        return tuple(snapshots)

    def observable_buffers(self) -> _ObservableBuffers:
        if self.observables is None:
            self.observables = _ObservableBuffers(self.owner.solver)
        return self.observables

    def contact_buffers(self, contacts: Contacts | None) -> _ContactBuffers:
        has_contacts = contacts is not None
        capacity = 1 if not has_contacts else contacts.rigid_contact_max
        owner = self.owner
        max_rows = owner.solver._articulation_constraint_max if has_contacts else max(owner._non_contact_max_rows(), 1)
        band = owner.backward_contact_band is not None and has_contacts
        band_rows = owner.band_rows if has_contacts else 0
        if self.contacts is None or self.contacts.capacity != capacity or self.contacts.rows != max_rows + band_rows:
            self.contacts = _ContactBuffers(
                owner.solver,
                capacity,
                band,
                band_rows,
                owner.stored_sweeps,
                max_rows=max_rows,
                skip_dense_C=owner._skip_dense_C,
                c_requires_grad=not owner._matrix_free_implicit,
                owner=owner if (owner.production_forward and owner._skip_dense_C) else None,
            )
        return self.contacts


@dataclass(frozen=True)
class _ContactRoute:
    """Per-contact solve world, first row, articulations, path and row count, as the row kernels read them."""

    world: wp.array
    slot: wp.array
    art_a: wp.array
    art_b: wp.array
    path: wp.array
    slots_needed: wp.array


class _ContactBuffers:
    """One step's contact snapshot, frozen topology, dense rows and stored PGS iterates."""

    def __init__(
        self,
        solver: SolverSteel,
        capacity: int,
        band: bool,
        band_rows: int,
        sweeps: int,
        *,
        max_rows: int | None = None,
        skip_dense_C: bool = False,
        c_requires_grad: bool = True,
        owner: DifferentiableStep | None = None,
    ):
        """``sweeps`` is the number of PGS sweeps whose iterates are stored; ``impulses[-1]`` holds the final ones."""
        device = solver.model.device
        self.capacity = capacity
        # Forward rows, then the backward-only band rows of each world.
        self.max_rows = solver._articulation_constraint_max if max_rows is None else max_rows
        worlds, rows = solver._world_count, self.max_rows + band_rows
        self.rows = rows
        self.prev_row_count = wp.zeros(worlds, dtype=wp.int32, device=device)

        self.gradients = _GradientPool(device)
        row_2d_arrays: list[wp.array] = []
        share_rows = owner is not None

        def zeros(shape, dtype=wp.float32, requires_grad=True):
            if requires_grad:
                if share_rows and shape == (worlds, rows) and dtype == wp.float32:
                    arr = wp.zeros(shape, dtype=dtype, device=device)
                    row_2d_arrays.append(arr)
                    return arr
                return self.gradients.array(shape, dtype)
            return wp.zeros(shape, dtype=dtype, device=device)

        self.count = zeros(1, wp.int32, False)
        self.point0 = zeros(capacity, wp.vec3, False)
        self.point1 = zeros(capacity, wp.vec3, False)
        self.normal = zeros(capacity, wp.vec3, False)
        self.geom_kind = zeros(capacity, wp.int32, False)
        self.geom_seg0 = zeros(capacity, wp.vec3, False)
        self.geom_seg1 = zeros(capacity, wp.vec3, False)
        self.geom_delta_p0 = zeros(capacity, wp.vec3, False)
        self.geom_delta_p1 = zeros(capacity, wp.vec3, False)
        self.geom_delta_n = zeros(capacity, wp.vec3, False)
        self.geom_point0 = zeros(capacity, wp.vec3, True)
        self.geom_point1 = zeros(capacity, wp.vec3, True)
        self.geom_normal = zeros(capacity, wp.vec3, True)
        self.shape0 = zeros(capacity, wp.int32, False)
        self.shape1 = zeros(capacity, wp.int32, False)
        self.margin0 = zeros(capacity, wp.float32, False)
        self.margin1 = zeros(capacity, wp.float32, False)
        for name in ("world", "slot", "art_a", "art_b", "path", "slots_needed"):
            setattr(self, name, zeros(capacity, wp.int32, False))
        # Routes of backward-only band contacts: path 0 and a slot after the world's forward rows, else -1.
        band_capacity = capacity if band else 1
        for name in ("world", "slot", "art_a", "art_b", "path", "slots_needed"):
            setattr(self, f"band_{name}", zeros(band_capacity, wp.int32, False))
        self.forward_route = _ContactRoute(self.world, self.slot, self.art_a, self.art_b, self.path, self.slots_needed)
        self.band_route = _ContactRoute(
            self.band_world,
            self.band_slot,
            self.band_art_a,
            self.band_art_b,
            self.band_path,
            self.band_slots_needed,
        )
        self.total_row_count = zeros(worlds, wp.int32, False)
        self.band_count = zeros(worlds, wp.int32, False)
        self.band_dropped = zeros(worlds, wp.int32, False)
        self.slot_counter = zeros(worlds, wp.int32, False)
        self.mf_slot_counter = zeros(worlds, wp.int32, False)
        self.mf_first_rejected = zeros(worlds, wp.int32, False)
        self.mf_row_count = zeros(worlds, wp.int32, False)
        self.appended_first_rejected = zeros(worlds, wp.int32, False)
        self.propagation_slot_counter = zeros(worlds, wp.int32, False)
        self.propagation_first_rejected = zeros(worlds, wp.int32, False)
        self.dense_world_flag = zeros(worlds, wp.int32, False)
        self.row_count = zeros(worlds, wp.int32, False)
        self.row_type = zeros((worlds, rows), wp.int32, False)
        self.row_parent = zeros((worlds, rows), wp.int32, False)
        self.row_mu = zeros((worlds, rows))
        self.row_w = zeros((worlds, rows))
        self.row_w_restituted = zeros((worlds, rows))
        self.phi = zeros((worlds, rows))
        self.target_velocity = zeros((worlds, rows))
        self.rhs = zeros((worlds, rows))
        # The bias before J v_hat, and each size group's partial sums but the last (dense C ones for ordered rows).
        ordered = solver._ordered_rows
        partial_groups = len(solver._size_groups) - 1
        diag_chain_groups = partial_groups if (ordered or skip_dense_C) else 0
        self.rhs_bias = zeros((worlds, rows))
        self.rhs_chain = [zeros((worlds, rows)) for _ in range(partial_groups)]
        self.C_chain = (
            []
            if skip_dense_C or not ordered
            else [zeros((worlds, rows, rows), requires_grad=c_requires_grad) for _ in range(partial_groups)]
        )
        self.diag_chain = [zeros((worlds, rows)) for _ in range(diag_chain_groups)]
        self.rhs_restituted = zeros((worlds, rows))
        self.row_rebound_velocity = zeros((worlds, rows))
        self.row_max_depenetration = zeros((worlds, rows))
        self.diag = zeros((worlds, rows))
        self.diag_raw = zeros((worlds, rows), wp.float32, False)
        self.C = (
            zeros((1, 1, 1), wp.float32, False)
            if skip_dense_C
            else zeros((worlds, rows, rows), requires_grad=c_requires_grad)
        )
        self.impulses = [zeros((worlds, rows)) for _ in range(sweeps + 1)]
        # Contact torsion: the spin rows of each sweep read the contact rows' impulses after their own sweep.
        torsion_iterations = sweeps if solver._contact_torsion_enabled else 0
        torsion_shape = (worlds, rows) if solver._contact_torsion_enabled else (1, 1)
        self.torsion_group = wp.full(torsion_shape, -1, dtype=wp.int32, device=device)
        self.torsion_radius = zeros(torsion_shape, wp.float32, False)
        self.torsion_input = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.torsion_load = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.torsion_sliding = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.torsion_scale = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.torsion_scaled_sliding = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.torsion_residuals = [zeros((worlds, rows)) for _ in range(torsion_iterations)]
        self.limit_coordinate = zeros((worlds, rows), wp.int32, False)
        # Friction patches: the build's poses, the anchors' body-frame points and each normal row's region.
        self.patch_q0 = zeros(max(solver.model.body_count, 1), wp.transform, False)
        self.patch_local_a = zeros(capacity, wp.vec3, False)
        self.patch_local_b = zeros(capacity, wp.vec3, False)
        self.patch_phi_unused = zeros(capacity, wp.vec2, False)
        # Region labels on normal rows; under the ellipsoid, _ellipsoid_partners' marks on first tangent rows.
        self.ring = zeros((worlds, rows), wp.int32, False)
        # Coupled patches: each lower anchor's partner rows (upper anchors -2, else -1).
        ellipsoid_shape = (worlds, rows) if solver._friction_patch_ellipsoid else (1, 1)
        self.ellipsoid_partner = wp.full(ellipsoid_shape, -1, dtype=wp.int32, device=device)
        patch_view = solver._friction_patches.view
        self.patch_view = FrictionPatches()
        self.patch_view.enabled = patch_view.enabled
        for name in ("weight", "next_contact", "point_a", "point_b", "phi"):
            setattr(self.patch_view, name, wp.empty_like(getattr(patch_view, name), requires_grad=False))
        patch_capacity = patch_view.point_a.shape[0]
        self.patch_source = zeros(patch_capacity, wp.int32, False)
        # Carried displacement: zero-valued, differentiable canonical (a - b) and row-oriented deltas per anchor.
        self.patch_delta = zeros(patch_capacity, wp.vec3)
        self.patch_delta_row = zeros(patch_capacity, wp.vec3)
        self.patch_history_zero = zeros(patch_capacity, wp.vec3, False)
        self.patch_history_previous_q = zeros(max(solver.model.body_count, 1), wp.transform, False)
        self.patch_history_source = zeros(patch_capacity, wp.int32, False)
        self.patch_history_partner = zeros(patch_capacity, wp.int32, False)
        self.patch_history_carry = zeros(patch_capacity, wp.mat33, False)
        self.patch_history_carry_partner = zeros(patch_capacity, wp.mat33, False)
        self.patch_history_normal = zeros(patch_capacity, wp.vec3, False)
        self.patch_history_bodies = zeros(patch_capacity, wp.vec3i, False)
        patch_iterations = sweeps if solver._friction_anchors_enabled else 0
        self.pair_load = [zeros((worlds, rows)) for _ in range(patch_iterations)]
        self.pair_load_dummy = zeros((1, 1))
        self.limit_dof = zeros((worlds, rows), wp.int32, False)
        # Loop closures: the step's slots, the taped raw rows and errors, and the rows' constant basis. The taped
        # arrays take their own gradients, never the shared row banks.
        closure_count = max(solver._connect_count, 1)
        closure_dofs = max(solver._connect_sizes, default=1) if solver._connect_count else 1
        taped = self.gradients.array
        self.closure_slot = zeros(closure_count, wp.int32, False)
        self.closure_midpoint = zeros(closure_count, wp.int32, False)
        self.closure_lever = taped((closure_count, 2), wp.vec3)
        self.closure_phi_raw = taped((closure_count, 6), wp.float32)
        self.closure_target_raw = taped((closure_count, 6), wp.float32)
        self.closure_dir_raw = taped((closure_count, 6), wp.vec3)
        self.closure_J_raw = taped((closure_count, 6, closure_dofs), wp.float32)
        self.closure_basis = zeros((closure_count, 2), wp.mat33, False)
        self.closure_live = zeros((closure_count, 6), wp.int32, False)
        self.closure_norm_sq = taped((closure_count, 6), wp.float32)
        self.closure_inv_norm = taped((closure_count, 6), wp.float32)
        self.closure_phi_scaled = taped((closure_count, 6), wp.float32)
        drive_shape = (worlds, rows) if solver._has_drive_rows else (1, 1)
        self.drive_slot = zeros(max(solver.model.joint_dof_count, 1), wp.int32, False)
        self.drive_velocity_limit_rows = zeros((1, 1))
        for name in (
            "drive_stiffness",
            "drive_damping",
            "drive_geom_error",
            "drive_max_force",
            "drive_bias",
            "drive_velocity_scale",
            "drive_impulse_scale",
            "drive_max_impulse",
        ):
            setattr(self, name, zeros(drive_shape))
        velocity_limits = solver._enable_joint_velocity_limits or solver._has_rigid_body_velocity_limits
        limit_iterations = sweeps if velocity_limits else 0
        self.velocity_limit_input = [zeros((worlds, rows)) for _ in range(limit_iterations)]
        self.velocity_limit_residuals = [zeros((worlds, rows)) for _ in range(limit_iterations)]
        self.residuals = [zeros((worlds, rows)) for _ in range(sweeps)]
        self.v_out = zeros(solver.model.joint_dof_count)
        self.J, self.Y = {}, {}
        if share_rows:
            pool = owner._ensure_shared_row_grad_pool(rows, len(row_2d_arrays))
            for idx, arr in enumerate(row_2d_arrays):
                arr.grad = pool.bank_2d[idx]
            for size in solver._size_groups:
                n_arts = solver._n_arts_by_size[size]
                arr = wp.zeros((n_arts, rows, size), dtype=wp.float32, device=device)
                arr.grad = pool.J_grad[size]
                self.J[size] = arr
            if not owner.retain_y_per_step:
                self.Y = owner._ensure_shared_Y(rows, pool)
                self.y_is_shared = True
            else:
                for size in solver._size_groups:
                    n_arts = solver._n_arts_by_size[size]
                    y_arr = wp.zeros((n_arts, rows, size), dtype=wp.float32, device=device)
                    y_arr.grad = pool.Y_grad[size]
                    self.Y[size] = y_arr
                self.y_is_shared = False
            self.shared_row_grad_pool = pool
        else:
            for size in solver._size_groups:
                n_arts = solver._n_arts_by_size[size]
                self.J[size] = zeros((n_arts, rows, size))
                self.Y[size] = zeros((n_arts, rows, size))
            self.y_is_shared = False
            self.shared_row_grad_pool = None
        self.gradients.allocate()


class _SharedRowGradPool:
    """One shared row-gradient pool across steps, zeroed per step only for active rows."""

    def __init__(self, solver: SolverSteel, rows: int, num_2d: int):
        device = solver.model.device
        worlds = solver._world_count
        self.rows = rows
        self.num_2d = num_2d
        self.prev_row_count = wp.zeros(worlds, dtype=wp.int32, device=device)
        self.bank_2d = wp.zeros((max(num_2d, 1), worlds, rows), dtype=wp.float32, device=device)
        self.J_grad = {
            size: wp.zeros((solver._n_arts_by_size[size], rows, size), dtype=wp.float32, device=device)
            for size in solver._size_groups
        }
        self.Y_grad = {
            size: wp.zeros((solver._n_arts_by_size[size], rows, size), dtype=wp.float32, device=device)
            for size in solver._size_groups
        }

    def zero_active(self, solver: SolverSteel) -> None:
        device = solver.model.device
        if self.num_2d > 0:
            wp.launch(
                implicit_mf.mf_zero_active_row_bank,
                dim=(solver._world_count, self.rows),
                inputs=[self.prev_row_count, self.bank_2d, self.num_2d],
                device=device,
                record_tape=False,
            )
        for size in solver._size_groups:
            wp.launch(
                implicit_mf.mf_zero_active_art_rows_pair,
                dim=(solver._n_arts_by_size[size], self.rows),
                inputs=[
                    self.prev_row_count,
                    solver._group_to_art[size],
                    solver._art_to_world,
                    size,
                    self.J_grad[size],
                    self.Y_grad[size],
                ],
                device=device,
                record_tape=False,
            )


class _GradientPool:
    """One allocation backing the gradients of a buffer set's arrays, so one memset zeroes them all."""

    _ALIGN = 256

    def __init__(self, device):
        self.device = device
        self.arrays = []
        self.buffer = None

    def array(self, shape, dtype) -> wp.array:
        array = wp.zeros(shape, dtype=dtype, device=self.device)
        self.arrays.append(array)
        return array

    def allocate(self) -> None:
        """Give every array requested so far a gradient view into one zeroed buffer."""
        offsets, total = [], 0
        for array in self.arrays:
            offsets.append(total)
            total += -(-array.capacity // self._ALIGN) * self._ALIGN
        # 128-byte elements keep the element count of multi-GB pools inside Warp's 32-bit array shapes.
        self.buffer = wp.zeros(max(total // self._ALIGN * 2, 1), dtype=wp.mat44d, device=self.device)
        for array, offset in zip(self.arrays, offsets, strict=True):
            array.grad = wp.array(
                ptr=self.buffer.ptr + offset,
                dtype=array.dtype,
                shape=array.shape,
                capacity=array.capacity,
                device=self.device,
            )
            # A tape can hold an array past its buffer set; its gradient view then keeps the pool's storage alive.
            array.grad._ref = self.buffer

    def zero(self) -> None:
        self.buffer.zero_()


@wp.kernel
def _contact_f_with_angular_torques(
    contact_count: wp.array[wp.int32],
    rigid_contact_max: int,
    contact_world: wp.array[wp.int32],
    contact_slot: wp.array[wp.int32],
    contact_path: wp.array[wp.int32],
    contact_slots_needed: wp.array[wp.int32],
    contact_normal: wp.array[wp.vec3],
    row_count: wp.array[wp.int32],
    row_type: wp.array2d[int],
    impulses: wp.array2d[wp.float32],
    inv_dt: float,
    contact_force: wp.array[wp.spatial_vector],
    # outputs
    contact_f: wp.array[wp.spatial_vector],
):
    """``add_free_rigid_angular_torques_to_contact_f`` out of place, with every row in the dense arrays."""
    c = wp.tid()
    force = contact_force[c]
    if c >= wp.min(contact_count[0], rigid_contact_max):
        contact_f[c] = force
        return
    torque = free_rigid_angular_contact_torque(
        c,
        contact_world,
        contact_slot,
        contact_path,
        contact_slots_needed,
        contact_normal,
        row_count,
        row_type,
        impulses,
        row_count,
        row_type,
        impulses,
        row_count,
        row_type,
        impulses,
        inv_dt,
    )
    contact_f[c] = wp.spatial_vector(wp.spatial_top(force), torque)


@wp.kernel
def _world_diag_cfm(
    world_constraint_count: wp.array[int],
    world_row_type: wp.array2d[int],
    pgs_cfm: float,
    # in/out
    world_diag: wp.array2d[float],
):
    """Add ``pgs_cfm`` to every active row's diagonal except drive rows, as ``prepare_world_dense_rows`` does."""
    world = wp.tid()
    for i in range(world_constraint_count[world]):
        if world_row_type[world, i] != PGS_CONSTRAINT_TYPE_JOINT_TARGET:
            world_diag[world, i] += pgs_cfm


@wp.kernel
def _world_row_bias(
    world_constraint_count: wp.array[int],
    world_phi: wp.array2d[float],
    world_row_type: wp.array2d[int],
    world_target_velocity: wp.array2d[float],
    pgs_beta: float,
    friction_anchor_beta: float,
    contact_speculative_scale: float,
    contact_w: float,
    dt: float,
    # outputs
    world_rhs: wp.array2d[float],
    world_row_w: wp.array2d[float],
):
    """Write each active row's unbounded bias and weight, as ``prepare_world_dense_rows`` does.

    ``_dense_contact_restitution`` applies the depenetration bound afterwards.
    """
    world = wp.tid()
    inv_dt = 1.0 / dt
    for i in range(world_constraint_count[world]):
        phi = world_phi[world, i]
        row_type = world_row_type[world, i]
        rhs = -world_target_velocity[world, i]
        row_w = float(1.0)
        if row_type == PGS_CONSTRAINT_TYPE_CONTACT:
            if phi <= 0.0:
                rhs += pgs_beta * phi * inv_dt
                row_w = contact_w
            else:
                rhs += contact_speculative_scale * phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_FRICTION:
            rhs += friction_anchor_beta * phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_JOINT_LIMIT:
            if phi < 0.0:
                rhs += pgs_beta * phi * inv_dt
            else:
                rhs += phi * inv_dt
        elif row_type == PGS_CONSTRAINT_TYPE_MIMIC or row_type == PGS_CONSTRAINT_TYPE_CONNECT:
            rhs += pgs_beta * phi * inv_dt
        world_rhs[world, i] = rhs
        if contact_w < 1.0:
            world_row_w[world, i] = row_w


@wp.kernel
def _eval_fk_poses(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_X_com: wp.array[wp.transform],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    # outputs
    body_q: wp.array[wp.transform],
    body_q_com: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
):
    """The joint-chain pose pass of eval_rigid_fk_id, one articulation per thread, and its solve origin.

    The pass runs over the tree joints only: a loop-closing joint in the articulation's range is a closure row.
    """
    index = wp.tid()
    start = articulation_start[index]
    end = articulation_joint_end[index]
    for i in range(start, end):
        compute_link_transform(
            i,
            joint_type,
            joint_parent,
            joint_child,
            joint_q_start,
            joint_qd_start,
            joint_q,
            joint_X_p,
            joint_X_c,
            body_X_com,
            joint_axis,
            joint_dof_dim,
            body_q,
            body_q_com,
        )
    origin = wp.vec3()
    if start < end:
        root_body = joint_child[start]
        if root_body >= 0:
            origin = wp.transform_point(body_q[root_body], body_com[root_body])
    articulation_origin[index] = origin


@wp.kernel
def _gather_joint_frames(
    joint_parent: wp.array[int],
    joint_articulation: wp.array[int],
    body_q: wp.array[wp.transform],
    articulation_origin: wp.array[wp.vec3],
    # outputs
    parent_q: wp.array[wp.transform],
    joint_origin: wp.array[wp.vec3],
):
    """Copy each joint's parent pose and solve origin into its own slot, so the motion pass shares no reads."""
    i = wp.tid()
    parent = joint_parent[i]
    if parent >= 0:
        parent_q[i] = body_q[parent]
    else:
        parent_q[i] = wp.transform_identity()
    art = joint_articulation[i]
    if art >= 0:
        joint_origin[i] = articulation_origin[art]


@wp.kernel
def _gather_joint_frames_adjoint(
    body_child_start: wp.array[int],
    body_child_joints: wp.array[int],
    articulation_start: wp.array[int],
    parent_q_bar: wp.array[wp.transform],
    joint_origin_bar: wp.array[wp.vec3],
    body_count: int,
    articulation_count: int,
    # outputs, accumulated
    body_q_bar: wp.array[wp.transform],
    articulation_origin_bar: wp.array[wp.vec3],
):
    """Each body sums its child joints' parent-pose adjoints, and each articulation its joints' origin adjoints."""
    tid = wp.tid()
    if tid < body_count:
        total = wp.transform(wp.vec3(0.0), wp.quat(0.0, 0.0, 0.0, 0.0))
        for k in range(body_child_start[tid], body_child_start[tid + 1]):
            total = total + parent_q_bar[body_child_joints[k]]
        body_q_bar[tid] = body_q_bar[tid] + total
    if tid < articulation_count:
        origin = wp.vec3(0.0)
        for i in range(articulation_start[tid], articulation_start[tid + 1]):
            origin = origin + joint_origin_bar[i]
        articulation_origin_bar[tid] = articulation_origin_bar[tid] + origin


@wp.kernel
def _eval_joint_motion(
    joint_articulation: wp.array[int],
    articulation_start: wp.array[int],
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    joint_X_p: wp.array[wp.transform],
    parent_q: wp.array[wp.transform],
    joint_origin: wp.array[wp.vec3],
    body_q_com: wp.array[wp.transform],
    # outputs
    joint_S_s: wp.array[wp.spatial_vector],
    joint_v_j: wp.array[wp.spatial_vector],
    joint_c_app: wp.array[wp.spatial_vector],
):
    """One joint's motion subspace, twist and apparent acceleration from its gathered parent pose."""
    i = wp.tid()
    art = joint_articulation[i]
    if art < 0:
        return
    # The gathered parent pose sits at the joint's own index.
    parent = int(-1)
    if joint_parent[i] >= 0:
        parent = i
    v_j_s, c_app_s = link_joint_motion(
        i,
        parent,
        joint_child[i],
        joint_origin[i],
        articulation_start[art],
        joint_type,
        joint_q_start,
        joint_qd_start,
        joint_q,
        joint_qd,
        joint_axis,
        joint_dof_dim,
        parent_q,
        body_q_com,
        joint_X_p,
        joint_S_s,
    )
    joint_v_j[i] = v_j_s
    joint_c_app[i] = c_app_s


@wp.kernel
def _eval_link_velocities(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_v_j: wp.array[wp.spatial_vector],
    joint_c_app: wp.array[wp.spatial_vector],
    # outputs
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """Body velocities and velocity-product accelerations down each articulation's joint chain."""
    index = wp.tid()
    for i in range(articulation_start[index], articulation_joint_end[index]):
        parent = joint_parent[i]
        parent_v_s = wp.spatial_vector()
        parent_a_s = wp.spatial_vector()
        if parent >= 0:
            parent_v_s = body_v_s[parent]
            parent_a_s = body_a_s[parent]
        v_j_s = joint_v_j[i]
        v_s = parent_v_s + v_j_s
        a_s = parent_a_s + spatial_cross(v_s, v_j_s) + joint_c_app[i]
        child = joint_child[i]
        body_v_s[child] = v_s
        body_a_s[child] = a_s


@wp.kernel
def _body_dynamics(
    body_to_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_q_com: wp.array[wp.transform],
    body_mass: wp.array[float],
    body_inertia: wp.array[wp.mat33],
    body_world: wp.array[int],
    body_disable_gravity: wp.array[bool],
    gravity: wp.array[wp.vec3],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
    body_inertia_terms: wp.array2d[float],
    # outputs
    body_I_s: wp.array[wp.spatial_matrix],
    body_f_s: wp.array[wp.spatial_vector],
):
    """The per-joint tail of eval_rigid_fk_id, one articulated body per thread: spatial inertia and bias wrench."""
    body = wp.tid()
    articulation = body_to_articulation[body]
    if articulation < 0:
        return
    gravity_s = wp.vec3()
    if not body_disable_gravity[body]:
        gravity_s = gravity[body_world[body]]
    write_body_dynamics(
        body,
        articulation_origin[articulation],
        gravity_s,
        body_q_com[body],
        body_mass[body],
        body_inertia[body],
        body_v_s[body],
        body_a_s[body],
        1,
        0,
        body_I_s,
        body_inertia_terms,
        body_f_s,
    )


@wp.kernel
def _accumulate_body_wrenches(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_articulation: wp.array[int],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_flags: wp.array[wp.int32],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    articulation_origin: wp.array[wp.vec3],
    # outputs
    body_ft_s: wp.array[wp.spatial_vector],
    body_fnet_s: wp.array[wp.spatial_vector],
):
    """The wrench recursion of accumulate_articulation_tau over the tree joints, storing each joint's net wrench."""
    index = wp.tid()
    start = articulation_start[index]
    end = articulation_joint_end[index]
    for offset in range(end - start):
        i = end - offset - 1
        parent = joint_parent[i]
        child = joint_child[i]
        articulation = joint_articulation[i]
        origin = wp.vec3()
        if articulation >= 0:
            origin = articulation_origin[articulation]
        f_s = _compute_body_net_wrench(
            child, body_ft_s[child], origin, body_fb_s, body_f_ext, body_flags, body_q, body_com
        )
        body_fnet_s[child] = f_s
        if parent >= 0:
            body_ft_s[parent] = body_ft_s[parent] + f_s


@wp.kernel
def _project_joint_tau(
    dof_joint: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_f: wp.array[float],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_spring_stiffness: wp.array[float],
    joint_rest_q: wp.array[float],
    joint_damping: wp.array[float],
    joint_S_s: wp.array[wp.spatial_vector],
    body_fnet_s: wp.array[wp.spatial_vector],
    # outputs
    tau: wp.array[float],
):
    """Per-DOF form of jcalc_tau with the same arithmetic."""
    dof = wp.tid()
    joint = dof_joint[dof]
    type = joint_type[joint]
    value = -wp.dot(joint_S_s[dof], body_fnet_s[joint_child[joint]]) + joint_f[dof]
    if type == JointType.BALL:
        value = value - joint_damping[dof] * joint_qd[dof]
    elif type == JointType.PRISMATIC or type == JointType.REVOLUTE or type == JointType.D6:
        coord = joint_q_start[joint] + dof - joint_qd_start[joint]
        passive_f = joint_spring_stiffness[dof] * (joint_rest_q[coord] - joint_q[coord])
        passive_f -= joint_damping[dof] * joint_qd[dof]
        value = value + passive_f
    tau[dof] = value


_GYRO_MAX_MICROSTEPS = 32


@wp.kernel
def _free_rigid_gyroscopic_update(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_child: wp.array[int],
    body_to_articulation: wp.array[int],
    is_free_rigid: wp.array[int],
    art_group_index: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    body_q: wp.array[wp.transform],
    body_inertia: wp.array[wp.mat33],
    cholesky: wp.array3d[float],
    joint_qd: wp.array[float],
    v_hat: wp.array[float],
    dt: float,
    # outputs
    iterates: wp.array2d[wp.vec3],
    v_out: wp.array[float],
):
    """The gyroscopic update of apply_free_root_velocity_corrections with every microstep stored once.

    The fixed-point iterations are unrolled without ``break`` and the microstep loop carries its state
    only through ``iterates``, so the reverse pass differentiates exactly the executed iterations.
    """
    root_index = wp.tid()
    joint = free_root_joint_indices[root_index]
    d = joint_qd_start[joint]
    body = joint_child[joint]
    art = body_to_articulation[body]
    if is_free_rigid[art] == 0:
        return
    w0 = wp.vec3(joint_qd[d + 3], joint_qd[d + 4], joint_qd[d + 5])
    predicted_world = wp.vec3(v_hat[d + 3], v_hat[d + 4], v_hat[d + 5])
    # The default's exits: the update is the identity at rest and for isotropic inertia, as is its derivative.
    if (
        w0[0] == 0.0
        and w0[1] == 0.0
        and w0[2] == 0.0
        and predicted_world[0] == 0.0
        and predicted_world[1] == 0.0
        and predicted_world[2] == 0.0
    ):
        return
    inertia = body_inertia[body]
    if (
        inertia[0, 0] == inertia[1, 1]
        and inertia[1, 1] == inertia[2, 2]
        and inertia[0, 1] == 0.0
        and inertia[0, 2] == 0.0
        and inertia[1, 0] == 0.0
        and inertia[1, 2] == 0.0
        and inertia[2, 0] == 0.0
        and inertia[2, 1] == 0.0
    ):
        return
    group = art_group_index[art]
    # Constructed whole: component assignment into a local matrix has no adjoint.
    lower = wp.mat33(
        cholesky[group, 3, 3],
        0.0,
        0.0,
        cholesky[group, 4, 3],
        cholesky[group, 4, 4],
        0.0,
        cholesky[group, 5, 3],
        cholesky[group, 5, 4],
        cholesky[group, 5, 5],
    )
    # compute_free_root_rotation: the body relative to its parent anchor, the frame of its joint_qd.
    rotation = wp.transform_get_rotation(body_q[body])
    anchor = free_root_anchor[art]
    if not _is_identity_rotation(anchor):
        rotation = wp.quat_inverse(anchor) * rotation
    basis = wp.quat_to_matrix(rotation)
    effective = wp.transpose(basis) * (lower * wp.transpose(lower)) * basis
    omega = wp.quat_rotate_inv(rotation, w0)
    predicted = wp.quat_rotate_inv(rotation, predicted_world)

    scale = wp.max(effective[0, 0], wp.max(effective[1, 1], effective[2, 2]))
    a = effective / scale
    physical = inertia / scale
    inverse = wp.inverse(a)
    u0 = predicted + dt * (inverse * wp.cross(omega, physical * omega))
    speed_bound = wp.sqrt(wp.max(wp.dot(u0, a * u0) * wp.trace(inverse), 0.0))
    microsteps = wp.int32(wp.clamp(wp.ceil(2.0 * wp.abs(dt) * speed_bound), 1.0, float(_GYRO_MAX_MICROSTEPS)))
    h = dt / float(microsteps)
    iterates[root_index, 0] = u0
    for m in range(microsteps):
        u = iterates[root_index, m]
        w = u
        energy = wp.dot(u, a * u)
        active = int(1)
        for _iteration in range(8):
            if active != 0:
                s = (0.5 * h) * _gyro_skew(physical * (0.5 * (u + w)))
                candidate = wp.inverse(a - s) * ((a + s) * u)
                delta = candidate - w
                w = candidate
                if wp.dot(delta, a * delta) <= 1.0e-12 * energy:
                    active = 0
        iterates[root_index, m + 1] = w
    corrected = wp.quat_rotate(rotation, iterates[root_index, microsteps])
    for k in range(3):
        v_out[d + 3 + k] = corrected[k]


@wp.kernel
def _augmented_drives_by_dof(
    dof_joint: wp.array[int],
    joint_type: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    joint_target_ke: wp.array[float],
    joint_target_kd: wp.array[float],
    joint_target_pos: wp.array[float],
    joint_target_vel: wp.array[float],
    joint_effort_limit: wp.array[float],
    joint_damping: wp.array[float],
    tau_in: wp.array[float],
    dt: float,
    stiffness_theta: float,
    augmented: int,
    # outputs
    tau_out: wp.array[float],
    drive_K: wp.array[float],
):
    """Per-DOF form of prepare_articulation_augmented_drives with the same arithmetic.

    Drive rows leave only the implicit passive damping on the diagonal.
    """
    dof = wp.tid()
    joint = dof_joint[dof]
    type = joint_type[joint]
    value = tau_in[dof]
    K = float(0.0)
    hinge = type == JointType.PRISMATIC or type == JointType.REVOLUTE or type == JointType.D6
    if augmented != 0 and hinge:
        ke = joint_target_ke[dof]
        kd = joint_target_kd[dof]
        # Activity uses the backward-Euler diagonal, as in prepare_articulation_augmented_drives.
        if (ke > 0.0 or kd > 0.0) and ke * dt * dt + kd * dt > 0.0:
            K_drive = stiffness_theta * ke * dt * dt + kd * dt
            axis = dof - joint_qd_start[joint]
            q = joint_q[joint_q_start[joint] + axis]
            qd = joint_qd[dof]
            target_pos = joint_target_pos[joint_target_q_start[joint] + axis]
            u0 = -(ke * (q - target_pos + stiffness_theta * dt * qd) + kd * (qd - joint_target_vel[dof]))
            effort_limit = joint_effort_limit[dof]
            if effort_limit > 0.0:
                u0 = wp.clamp(u0, -effort_limit, effort_limit)
            value = value + u0
            K = K_drive
    if hinge or type == JointType.BALL:
        K += wp.max(joint_damping[dof], 0.0) * dt
    tau_out[dof] = value
    drive_K[dof] = K


@wp.kernel
def _crba_dense(
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    crba_body: wp.array3d[int],
    crba_dofs: wp.array3d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_I_c: wp.array[wp.spatial_matrix],
    drive_K: wp.array[float],
    # outputs
    H_group: wp.array3d[float],
):
    """One generalized-mass entry per thread, as crba_fill_par_dof forms it."""
    group, row, col = wp.tid()
    body = crba_body[group, row, col]
    value = float(0.0)
    if body >= 0:
        S_ancestor = joint_S_s[crba_dofs[group, row, 2 * col]]
        S_descendant = joint_S_s[crba_dofs[group, row, 2 * col + 1]]
        value = wp.dot(S_ancestor, body_I_c[body] * S_descendant)
        if row == col:
            K = drive_K[articulation_dof_start[group_to_art[group]] + row]
            if K > 0.0:
                value += K
    H_group[group, row, col] = value


@wp.func
def _cholesky_lower(
    H: wp.array3d[float], R: wp.array2d[float], g: int, n: int, tmp: wp.array4d[float], L: wp.array3d[float]
):
    """cholesky_loop's factorization of H + diag(R) for one articulation."""
    for j in range(n):
        s = H[g, j, j] + R[g, j]
        for k in range(j):
            r = L[g, j, k]
            s -= r * r
        s = wp.sqrt(s)
        inv_s = 1.0 / s
        L[g, j, j] = s
        for i in range(j + 1, n):
            s = H[g, i, j]
            for k in range(j):
                s -= L[g, i, k] * L[g, j, k]
            L[g, i, j] = s * inv_s


@wp.func_grad(_cholesky_lower)
def _adj_cholesky_lower(
    H: wp.array3d[float], R: wp.array2d[float], g: int, n: int, tmp: wp.array4d[float], L: wp.array3d[float]
):
    # A_bar = L^-T Phi(L^T L_bar) L^-1, accumulated on the lower triangle H reads.
    if not wp.adjoint[H] or not wp.adjoint[L]:
        return
    # tmp[g, 0] = Phi(L^T L_bar): lower triangle, halved diagonal.
    for i in range(n):
        for j in range(n):
            value = float(0.0)
            if j <= i:
                for k in range(i, n):
                    value += L[g, k, i] * wp.adjoint[L][g, k, j]
                if i == j:
                    value *= 0.5
            tmp[g, 0, i, j] = value
    # tmp[g, 1] = L^-T tmp[g, 0] (back substitution down each column).
    for j in range(n):
        for ii in range(n):
            i = n - 1 - ii
            value = tmp[g, 0, i, j]
            for k in range(i + 1, n):
                value -= L[g, k, i] * tmp[g, 1, k, j]
            tmp[g, 1, i, j] = value / L[g, i, i]
    # tmp[g, 0] = tmp[g, 1] L^-1, solving S L = X row by row from the right.
    for i in range(n):
        for jj in range(n):
            j = n - 1 - jj
            value = tmp[g, 1, i, j]
            for k in range(j + 1, n):
                value -= tmp[g, 0, i, k] * L[g, k, j]
            tmp[g, 0, i, j] = value / L[g, j, j]
    for i in range(n):
        wp.adjoint[H][g, i, i] += tmp[g, 0, i, i]
        for j in range(i):
            wp.adjoint[H][g, i, j] += tmp[g, 0, i, j] + tmp[g, 0, j, i]
        for j in range(i + 1):
            wp.adjoint[L][g, i, j] = 0.0


@wp.kernel
def _factor_dense(H: wp.array3d[float], R: wp.array2d[float], n: int, tmp: wp.array4d[float], L: wp.array3d[float]):
    _cholesky_lower(H, R, wp.tid(), n, tmp, L)


@wp.func
def _cholesky_solve(
    L: wp.array3d[float],
    g: int,
    dof_start: int,
    n: int,
    tau: wp.array[float],
    tmp: wp.array[float],
    qdd: wp.array[float],
):
    """trisolve_loop's L L^T qdd = tau for one articulation."""
    for i in range(n):
        value = tau[dof_start + i]
        for k in range(i):
            value -= L[g, i, k] * qdd[dof_start + k]
        L_ii = L[g, i, i]
        if L_ii != 0.0:
            qdd[dof_start + i] = value / L_ii
        else:
            qdd[dof_start + i] = 0.0
    for i_rev in range(n):
        i = n - 1 - i_rev
        value = qdd[dof_start + i]
        for k in range(i + 1, n):
            value -= L[g, k, i] * qdd[dof_start + k]
        L_ii = L[g, i, i]
        if L_ii != 0.0:
            qdd[dof_start + i] = value / L_ii
        else:
            qdd[dof_start + i] = 0.0


@wp.func_grad(_cholesky_solve)
def _adj_cholesky_solve(
    L: wp.array3d[float],
    g: int,
    dof_start: int,
    n: int,
    tau: wp.array[float],
    tmp: wp.array[float],
    qdd: wp.array[float],
):
    # t = (L L^T)^-1 qdd_bar; tau_bar += t; L_bar -= t (L^T qdd)^T + qdd (L^T t)^T on the lower triangle.
    if not wp.adjoint[qdd]:
        return
    for i in range(n):
        value = wp.adjoint[qdd][dof_start + i]
        for k in range(i):
            value -= L[g, i, k] * tmp[dof_start + k]
        tmp[dof_start + i] = value / L[g, i, i]
    for i_rev in range(n):
        i = n - 1 - i_rev
        value = tmp[dof_start + i]
        for k in range(i + 1, n):
            value -= L[g, k, i] * tmp[dof_start + k]
        tmp[dof_start + i] = value / L[g, i, i]
    if wp.adjoint[tau]:
        for i in range(n):
            wp.adjoint[tau][dof_start + i] += tmp[dof_start + i]
    if wp.adjoint[L]:
        for j in range(n):
            y_j = float(0.0)
            u_j = float(0.0)
            for k in range(j, n):
                y_j += L[g, k, j] * qdd[dof_start + k]
                u_j += L[g, k, j] * tmp[dof_start + k]
            for i in range(j, n):
                wp.adjoint[L][g, i, j] -= tmp[dof_start + i] * y_j + qdd[dof_start + i] * u_j
    for i in range(n):
        wp.adjoint[qdd][dof_start + i] = 0.0


@wp.kernel
def _solve_dense(
    L: wp.array3d[float],
    group_to_art: wp.array[int],
    articulation_dof_start: wp.array[int],
    n: int,
    tau: wp.array[float],
    tmp: wp.array[float],
    qdd: wp.array[float],
):
    g = wp.tid()
    _cholesky_solve(L, g, articulation_dof_start[group_to_art[g]], n, tau, tmp, qdd)


@wp.func
def _free_rigid_angular_row(
    row_offset: int, torsional: float, rolling: float, t0: wp.vec3, t1: wp.vec3, normal: wp.vec3
):
    """The type, coefficient [m] and axis of a free-body contact's angular row ``row_offset`` (3 to 5)."""
    if rolling > 0.0 and row_offset < 5:
        if row_offset == 4:
            return PGS_CONSTRAINT_TYPE_CONTACT_ROLLING, rolling, t1
        return PGS_CONSTRAINT_TYPE_CONTACT_ROLLING, rolling, t0
    return PGS_CONSTRAINT_TYPE_CONTACT_SPIN, torsional, normal


_GEO_PLANE = wp.constant(1)
_GEO_SPHERE = wp.constant(3)
_GEO_CAPSULE = wp.constant(4)
_GEO_BOX = wp.constant(7)
_GEO_CONVEX_MESH = wp.constant(10)
# Sine margin by which one box face must be closer to the contact normal than the other to own the normal. Faces
# within about 0.06 deg of each other tie: the collider's choice between them is not stable, and turning the normal
# with either one grows the damped backward of a held pinch.
_BOX_FACE_OWNER_SIN_MARGIN = wp.constant(1.0e-3)


def _model_supports_contact_geometry(model: Model) -> bool:
    """Return True if ``model`` can form a shape pair with analytic contact-geometry derivatives."""
    if model.shape_count == 0 or model.shape_type is None:
        return False
    types = model.shape_type.numpy()
    if np.any((types == int(_GEO_SPHERE)) | (types == int(_GEO_CAPSULE))):
        return True
    box_mask = types == int(_GEO_BOX)
    if not np.any(box_mask):
        return False
    if np.any(types == int(_GEO_CONVEX_MESH)):
        return True
    if model.shape_world is None:
        return int(np.count_nonzero(box_mask)) >= 2
    box_worlds = model.shape_world.numpy()[box_mask]
    global_boxes = int(np.count_nonzero(box_worlds < 0))
    if global_boxes >= 2 or (global_boxes == 1 and len(box_worlds) >= 2):
        return True
    local_boxes = box_worlds[box_worlds >= 0]
    if local_boxes.size < 2:
        return False
    _, counts = np.unique(local_boxes, return_counts=True)
    return bool(np.any(counts >= 2))


@wp.func
def _body_xform(body: int, body_q: wp.array[wp.transform]) -> wp.transform:
    if body >= 0:
        return body_q[body]
    return wp.transform_identity()


@wp.func
def _box_face_normal_local(
    body_id: int,
    s: int,
    contact_normal: wp.vec3,
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
):
    """Return (aligned, unit face normal in body frame) when contact_normal matches a box face."""
    X = _body_xform(body_id, body_q)
    S = shape_transform[s]
    q_w = wp.mul(wp.transform_get_rotation(X), wp.transform_get_rotation(S))
    n_box = wp.quat_rotate_inv(q_w, contact_normal)
    ax = wp.abs(n_box[0])
    ay = wp.abs(n_box[1])
    az = wp.abs(n_box[2])
    best = wp.max(ax, wp.max(ay, az))
    if best <= 0.999:
        return int(0), wp.vec3(0.0, 0.0, 0.0)
    if ax >= ay and ax >= az:
        n_face = wp.vec3(1.0 if n_box[0] >= 0.0 else -1.0, 0.0, 0.0)
    elif ay >= az:
        n_face = wp.vec3(0.0, 1.0 if n_box[1] >= 0.0 else -1.0, 0.0)
    else:
        n_face = wp.vec3(0.0, 0.0, 1.0 if n_box[2] >= 0.0 else -1.0)
    return int(1), wp.quat_rotate(wp.transform_get_rotation(S), n_face)


@wp.func
def _eval_analytic_contact_geom(
    kind: int,
    body_a: int,
    body_b: int,
    s0: int,
    s1: int,
    m0: float,
    m1: float,
    seg0: wp.vec3,
    seg1: wp.vec3,
    p0_ref_loc: wp.vec3,
    p1_ref_loc: wp.vec3,
    body_q: wp.array[wp.transform],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
):
    """Analytic (point0_loc, point1_loc, contact_normal) for sphere/capsule and box-face contacts."""
    Xa = _body_xform(body_a, body_q)
    Xb = _body_xform(body_b, body_q)
    p0_out = wp.vec3(0.0, 0.0, 0.0)
    p1_out = wp.vec3(0.0, 0.0, 0.0)
    n_out = wp.vec3(0.0, 0.0, 0.0)
    if kind == 1:
        # Round-round (sphere/capsule vs sphere/capsule): turning normal + rolling witnesses.
        p0_w = wp.transform_point(Xa, seg0)
        p1_w = wp.transform_point(Xb, seg1)
        d = p1_w - p0_w
        dist = wp.length(d)
        if dist > 1.0e-6:
            n_out = d / dist
            r0 = wp.max(shape_scale[s0][0] - m0, 0.0)
            r1 = wp.max(shape_scale[s1][0] - m1, 0.0)
            p0_out = seg0 + r0 * wp.quat_rotate_inv(wp.transform_get_rotation(Xa), n_out)
            p1_out = seg1 - r1 * wp.quat_rotate_inv(wp.transform_get_rotation(Xb), n_out)
    elif kind == 2:
        # Round 0 vs Plane 1: seg1 holds signed plane normal in body_b frame.
        n_out = wp.quat_rotate(wp.transform_get_rotation(Xb), seg1)
        r0 = wp.max(shape_scale[s0][0] - m0, 0.0)
        p0_out = seg0 + r0 * wp.quat_rotate_inv(wp.transform_get_rotation(Xa), n_out)
        p0_w = wp.transform_point(Xa, p0_out) + m0 * n_out
        plane_p = wp.transform_point(Xb, wp.transform_get_translation(shape_transform[s1]))
        p1_w = p0_w - wp.dot(p0_w - plane_p, n_out) * n_out
        p1_out = wp.transform_point(wp.transform_inverse(Xb), p1_w)
    elif kind == 3:
        # Plane 0 vs Round 1: seg0 holds signed plane normal in body_a frame.
        n_out = wp.quat_rotate(wp.transform_get_rotation(Xa), seg0)
        r1 = wp.max(shape_scale[s1][0] - m1, 0.0)
        p1_out = seg1 - r1 * wp.quat_rotate_inv(wp.transform_get_rotation(Xb), n_out)
        p1_w = wp.transform_point(Xb, p1_out) - m1 * n_out
        plane_p = wp.transform_point(Xa, wp.transform_get_translation(shape_transform[s0]))
        p0_w = p1_w - wp.dot(p1_w - plane_p, n_out) * n_out
        p0_out = wp.transform_point(wp.transform_inverse(Xa), p0_w)
    elif kind == 4:
        # Round 0 vs Box 1 (face / edge / vertex via box-local clamp).
        S1 = shape_transform[s1]
        W1 = wp.transform_multiply(Xb, S1)
        p0_w = wp.transform_point(Xa, seg0)
        q_loc = wp.transform_point(wp.transform_inverse(W1), p0_w)
        hb = shape_scale[s1]
        c_loc = wp.vec3(
            wp.clamp(q_loc[0], -hb[0], hb[0]),
            wp.clamp(q_loc[1], -hb[1], hb[1]),
            wp.clamp(q_loc[2], -hb[2], hb[2]),
        )
        p1_w = wp.transform_point(W1, c_loc)
        d = p1_w - p0_w
        dist = wp.length(d)
        if dist > 1.0e-6:
            n_out = d / dist
            r0 = wp.max(shape_scale[s0][0] - m0, 0.0)
            p0_out = seg0 + r0 * wp.quat_rotate_inv(wp.transform_get_rotation(Xa), n_out)
            p1_out = wp.transform_point(S1, c_loc)
    elif kind == 5:
        # Box 0 vs Round 1 (face / edge / vertex via box-local clamp).
        S0 = shape_transform[s0]
        W0 = wp.transform_multiply(Xa, S0)
        p1_w = wp.transform_point(Xb, seg1)
        q_loc = wp.transform_point(wp.transform_inverse(W0), p1_w)
        hb = shape_scale[s0]
        c_loc = wp.vec3(
            wp.clamp(q_loc[0], -hb[0], hb[0]),
            wp.clamp(q_loc[1], -hb[1], hb[1]),
            wp.clamp(q_loc[2], -hb[2], hb[2]),
        )
        p0_w = wp.transform_point(W0, c_loc)
        d = p1_w - p0_w
        dist = wp.length(d)
        if dist > 1.0e-6:
            n_out = d / dist
            r1 = wp.max(shape_scale[s1][0] - m1, 0.0)
            p0_out = wp.transform_point(S0, c_loc)
            p1_out = seg1 - r1 * wp.quat_rotate_inv(wp.transform_get_rotation(Xb), n_out)
    elif kind == 6:
        # Box face on body_a (seg0 = unit face normal in body_a frame), material witness on body_b.
        n_out = wp.quat_rotate(wp.transform_get_rotation(Xa), seg0)
        p1_out = p1_ref_loc
        p1_w = wp.transform_point(Xb, p1_out) + m1 * n_out
        face_w = wp.transform_point(Xa, p0_ref_loc) - m0 * n_out
        p0_w = p1_w - wp.dot(p1_w - face_w, n_out) * n_out + m0 * n_out
        p0_out = wp.transform_point(wp.transform_inverse(Xa), p0_w)
    elif kind == 7:
        # Material witness on body_a, box face on body_b (seg1 = unit face normal in body_b frame).
        n_out = wp.quat_rotate(wp.transform_get_rotation(Xb), seg1)
        p0_out = p0_ref_loc
        p0_w = wp.transform_point(Xa, p0_out) - m0 * n_out
        face_w = wp.transform_point(Xb, p1_ref_loc) + m1 * n_out
        p1_w = p0_w - wp.dot(p0_w - face_w, n_out) * n_out - m1 * n_out
        p1_out = wp.transform_point(wp.transform_inverse(Xb), p1_w)
    elif kind == 8:
        # Capsule 0 vs Sphere 1: differentiate closest point along capsule axis on-tape.
        S0 = shape_transform[s0]
        c0 = wp.transform_get_translation(S0)
        ax0 = wp.quat_rotate(wp.transform_get_rotation(S0), wp.vec3(0.0, 0.0, 1.0))
        hh0 = shape_scale[s0][1]
        p1_w = wp.transform_point(Xb, seg1)
        q0_a = wp.transform_point(wp.transform_inverse(Xa), p1_w)
        p0_seg = c0 + wp.clamp(wp.dot(q0_a - c0, ax0), -hh0, hh0) * ax0
        p0_w = wp.transform_point(Xa, p0_seg)
        d = p1_w - p0_w
        dist = wp.length(d)
        if dist > 1.0e-6:
            n_out = d / dist
            r0 = wp.max(shape_scale[s0][0] - m0, 0.0)
            r1 = wp.max(shape_scale[s1][0] - m1, 0.0)
            p0_out = p0_seg + r0 * wp.quat_rotate_inv(wp.transform_get_rotation(Xa), n_out)
            p1_out = seg1 - r1 * wp.quat_rotate_inv(wp.transform_get_rotation(Xb), n_out)
    elif kind == 9:
        # Sphere 0 vs Capsule 1: differentiate closest point along capsule axis on-tape.
        S1 = shape_transform[s1]
        c1 = wp.transform_get_translation(S1)
        ax1 = wp.quat_rotate(wp.transform_get_rotation(S1), wp.vec3(0.0, 0.0, 1.0))
        hh1 = shape_scale[s1][1]
        p0_w = wp.transform_point(Xa, seg0)
        q1_b = wp.transform_point(wp.transform_inverse(Xb), p0_w)
        p1_seg = c1 + wp.clamp(wp.dot(q1_b - c1, ax1), -hh1, hh1) * ax1
        p1_w = wp.transform_point(Xb, p1_seg)
        d = p1_w - p0_w
        dist = wp.length(d)
        if dist > 1.0e-6:
            n_out = d / dist
            r0 = wp.max(shape_scale[s0][0] - m0, 0.0)
            r1 = wp.max(shape_scale[s1][0] - m1, 0.0)
            p0_out = seg0 + r0 * wp.quat_rotate_inv(wp.transform_get_rotation(Xa), n_out)
            p1_out = p1_seg - r1 * wp.quat_rotate_inv(wp.transform_get_rotation(Xb), n_out)
    return p0_out, p1_out, n_out


@wp.kernel
def _prepare_contact_geometry(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_path: wp.array[int],
    contact_slot: wp.array[int],
    shape_body: wp.array[int],
    shape_type: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    # outputs
    geom_kind: wp.array[int],
    geom_seg0: wp.array[wp.vec3],
    geom_seg1: wp.array[wp.vec3],
    geom_delta_p0: wp.array[wp.vec3],
    geom_delta_p1: wp.array[wp.vec3],
    geom_delta_n: wp.array[wp.vec3],
):
    """Classify analytic contact geometry and compute value-preserving offsets off-tape."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], point0.shape[0]):
        geom_kind[c] = 0
        return
    if contact_path[c] < 0 or contact_path[c] > 1 or contact_slot[c] < 0:
        geom_kind[c] = 0
        return
    s0 = shape0[c]
    s1 = shape1[c]
    if s0 < 0 or s1 < 0:
        geom_kind[c] = 0
        return
    t0 = shape_type[s0]
    t1 = shape_type[s1]
    round0 = t0 == _GEO_SPHERE or t0 == _GEO_CAPSULE
    round1 = t1 == _GEO_SPHERE or t1 == _GEO_CAPSULE
    kind = int(0)
    if round0 and round1:
        if t0 == _GEO_CAPSULE and t1 == _GEO_SPHERE:
            kind = 8
        elif t0 == _GEO_SPHERE and t1 == _GEO_CAPSULE:
            kind = 9
        else:
            kind = 1
    elif round0 and t1 == _GEO_PLANE:
        kind = 2
    elif t0 == _GEO_PLANE and round1:
        kind = 3
    elif round0 and t1 == _GEO_BOX:
        kind = 4
    elif t0 == _GEO_BOX and round1:
        kind = 5
    body_a = shape_body[s0]
    body_b = shape_body[s1]
    seg0 = wp.vec3(0.0, 0.0, 0.0)
    seg1 = wp.vec3(0.0, 0.0, 0.0)
    box_pair = (t0 == _GEO_BOX and (t1 == _GEO_BOX or t1 == _GEO_CONVEX_MESH)) or (
        t1 == _GEO_BOX and (t0 == _GEO_BOX or t0 == _GEO_CONVEX_MESH)
    )
    if kind == 0 and box_pair:
        a0 = int(0)
        a1 = int(0)
        n_loc0 = wp.vec3(0.0, 0.0, 0.0)
        n_loc1 = wp.vec3(0.0, 0.0, 0.0)
        if t0 == _GEO_BOX:
            a0, n_loc0 = _box_face_normal_local(body_a, s0, contact_normal[c], body_q, shape_transform)
        if t1 == _GEO_BOX:
            a1, n_loc1 = _box_face_normal_local(body_b, s1, contact_normal[c], body_q, shape_transform)
        if a0 != 0 and a1 == 0:
            kind = 6
            seg0 = n_loc0
        elif a1 != 0 and a0 == 0:
            kind = 7
            seg1 = n_loc1
        elif a0 != 0 and a1 != 0:
            if body_a < 0 and body_b >= 0:
                kind = 6
                seg0 = n_loc0
            elif body_b < 0 and body_a >= 0:
                kind = 7
                seg1 = n_loc1
            elif body_a >= 0 and body_b >= 0:
                # Turn the normal with the face the collider used: the one whose world normal is closest to
                # contact_normal. On a tie (nearly parallel faces) the normal is a max over two faces, so it is not
                # differentiated.
                rot_a = wp.transform_get_rotation(_body_xform(body_a, body_q))
                rot_b = wp.transform_get_rotation(_body_xform(body_b, body_q))
                sin0 = wp.length(wp.cross(wp.quat_rotate(rot_a, n_loc0), contact_normal[c]))
                sin1 = wp.length(wp.cross(wp.quat_rotate(rot_b, n_loc1), contact_normal[c]))
                if sin0 < sin1 - _BOX_FACE_OWNER_SIN_MARGIN:
                    kind = 6
                    seg0 = n_loc0
                elif sin1 < sin0 - _BOX_FACE_OWNER_SIN_MARGIN:
                    kind = 7
                    seg1 = n_loc1
    if kind == 0:
        geom_kind[c] = 0
        return

    if round0:
        S0 = shape_transform[s0]
        c0 = wp.transform_get_translation(S0)
        if t0 == _GEO_CAPSULE:
            ax0 = wp.quat_rotate(wp.transform_get_rotation(S0), wp.vec3(0.0, 0.0, 1.0))
            hh0 = shape_scale[s0][1]
            if kind == 1 or kind == 4:
                Xa = _body_xform(body_a, body_q)
                n_loc0 = wp.quat_rotate_inv(wp.transform_get_rotation(Xa), contact_normal[c])
                p0_surf = point0[c] + margin0[c] * n_loc0
                proj0_surf = wp.dot(p0_surf - c0, ax0)
                if wp.abs(proj0_surf) <= hh0 + 1.0e-4 * wp.max(shape_scale[s0][0], hh0):
                    geom_kind[c] = 0
                    return
                seg0 = c0 + wp.clamp(proj0_surf, -hh0, hh0) * ax0
            else:
                proj0 = wp.dot(point0[c] - c0, ax0)
                seg0 = c0 + wp.clamp(proj0, -hh0, hh0) * ax0
        else:
            seg0 = c0
    elif t0 == _GEO_PLANE:
        S0 = shape_transform[s0]
        n_loc = wp.quat_rotate(wp.transform_get_rotation(S0), wp.vec3(0.0, 0.0, 1.0))
        Xa = _body_xform(body_a, body_q)
        n_w = wp.quat_rotate(wp.transform_get_rotation(Xa), n_loc)
        seg0 = n_loc if wp.dot(n_w, contact_normal[c]) >= 0.0 else -n_loc

    if round1:
        S1 = shape_transform[s1]
        c1 = wp.transform_get_translation(S1)
        if t1 == _GEO_CAPSULE:
            ax1 = wp.quat_rotate(wp.transform_get_rotation(S1), wp.vec3(0.0, 0.0, 1.0))
            hh1 = shape_scale[s1][1]
            if kind == 1 or kind == 5:
                Xb = _body_xform(body_b, body_q)
                n_loc1 = wp.quat_rotate_inv(wp.transform_get_rotation(Xb), contact_normal[c])
                p1_surf = point1[c] - margin1[c] * n_loc1
                proj1_surf = wp.dot(p1_surf - c1, ax1)
                if wp.abs(proj1_surf) <= hh1 + 1.0e-4 * wp.max(shape_scale[s1][0], hh1):
                    geom_kind[c] = 0
                    return
                seg1 = c1 + wp.clamp(proj1_surf, -hh1, hh1) * ax1
            else:
                proj1 = wp.dot(point1[c] - c1, ax1)
                seg1 = c1 + wp.clamp(proj1, -hh1, hh1) * ax1
        else:
            seg1 = c1
    elif t1 == _GEO_PLANE:
        S1 = shape_transform[s1]
        n_loc = wp.quat_rotate(wp.transform_get_rotation(S1), wp.vec3(0.0, 0.0, 1.0))
        Xb = _body_xform(body_b, body_q)
        n_w = wp.quat_rotate(wp.transform_get_rotation(Xb), n_loc)
        seg1 = n_loc if wp.dot(n_w, contact_normal[c]) >= 0.0 else -n_loc

    p0_ref, p1_ref, n_ref = _eval_analytic_contact_geom(
        kind,
        body_a,
        body_b,
        s0,
        s1,
        margin0[c],
        margin1[c],
        seg0,
        seg1,
        point0[c],
        point1[c],
        body_q,
        shape_scale,
        shape_transform,
    )
    if wp.dot(n_ref, contact_normal[c]) < 0.95:
        geom_kind[c] = 0
        return
    geom_kind[c] = kind
    geom_seg0[c] = seg0
    geom_seg1[c] = seg1
    geom_delta_p0[c] = point0[c] - p0_ref
    geom_delta_p1[c] = point1[c] - p1_ref
    geom_delta_n[c] = contact_normal[c] - n_ref


@wp.kernel
def _taped_contact_geometry_eval(
    contact_count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    geom_kind: wp.array[int],
    geom_seg0: wp.array[wp.vec3],
    geom_seg1: wp.array[wp.vec3],
    geom_delta_p0: wp.array[wp.vec3],
    geom_delta_p1: wp.array[wp.vec3],
    geom_delta_n: wp.array[wp.vec3],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape_body: wp.array[int],
    shape_scale: wp.array[wp.vec3],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    # outputs
    geom_point0: wp.array[wp.vec3],
    geom_point1: wp.array[wp.vec3],
    geom_normal: wp.array[wp.vec3],
):
    """Differentiable analytic contact witnesses and normals anchored to the collision pipeline values."""
    c = wp.tid()
    if c < wp.min(contact_count[0], point0.shape[0]):
        kind = geom_kind[c]
        if kind > 0:
            s0 = shape0[c]
            s1 = shape1[c]
            p0_calc, p1_calc, n_calc = _eval_analytic_contact_geom(
                kind,
                shape_body[s0],
                shape_body[s1],
                s0,
                s1,
                margin0[c],
                margin1[c],
                geom_seg0[c],
                geom_seg1[c],
                point0[c],
                point1[c],
                body_q,
                shape_scale,
                shape_transform,
            )
            geom_point0[c] = p0_calc + geom_delta_p0[c]
            geom_point1[c] = p1_calc + geom_delta_p1[c]
            geom_normal[c] = n_calc + geom_delta_n[c]
        else:
            geom_point0[c] = point0[c]
            geom_point1[c] = point1[c]
            geom_normal[c] = contact_normal[c]


@wp.func
def _contact_world_points(
    c: int,
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    normal: wp.vec3,
    body_a: int,
    body_b: int,
    margin0: wp.array[float],
    margin1: wp.array[float],
    body_q: wp.array[wp.transform],
):
    """World witness points as _populate_world_J_for_size_contact forms them."""
    point_a = point0[c] - margin0[c] * normal
    if body_a >= 0:
        point_a = wp.transform_point(body_q[body_a], point0[c]) - margin0[c] * normal
    point_b = point1[c] + margin1[c] * normal
    if body_b >= 0:
        point_b = wp.transform_point(body_q[body_b], point1[c]) + margin1[c] * normal
    return point_a, point_b


@wp.kernel
def _dense_contact_row_kinds(
    contact_count: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    slots_needed: wp.array[int],
    shape_material_mu: wp.array[float],
    contact_friction_mode: wp.array[wp.int32],
    friction_combine: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    # outputs
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
):
    """Type, parent and friction coefficient of each contact row of _populate_world_J_for_size_contact."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], contact_normal.shape[0]):
        return
    slot = contact_slot[c]
    if contact_path[c] < 0 or contact_path[c] > 1 or slot < 0:
        return
    world = contact_world[c]
    mu = _contact_mu(shape0[c], shape1[c], shape_material_mu, contact_friction_mode, friction_combine)
    row_type[world, slot] = PGS_CONSTRAINT_TYPE_CONTACT
    row_parent[world, slot] = -1
    row_mu[world, slot] = mu
    if slots_needed[c] < 3:
        return
    for k in range(2):
        row_type[world, slot + 1 + k] = PGS_CONSTRAINT_TYPE_FRICTION
        row_parent[world, slot + 1 + k] = slot
        row_mu[world, slot + 1 + k] = mu
    normal = -contact_normal[c]
    t0, t1 = contact_tangent_basis(normal)
    torsional, rolling = free_rigid_angular_friction_coefficients(
        shape0[c], shape1[c], shape_material_friction_mode, free_rigid_mu_torsional, free_rigid_mu_rolling
    )
    for row_offset in range(3, slots_needed[c]):
        angular_type, angular_mu, _axis = _free_rigid_angular_row(row_offset, torsional, rolling, t0, t1, normal)
        row_type[world, slot + row_offset] = angular_type
        row_parent[world, slot + row_offset] = slot
        row_mu[world, slot + row_offset] = angular_mu


@wp.func
def _combine_partial(value: float, other: float, has_other: bool, combine: int) -> float:
    """d/d value of ``combine_coefficient_pair(value, True, other, has_other, combine)``; ties split evenly."""
    if not has_other:
        return 1.0
    if combine == MATERIAL_COMBINE_MIN or combine == MATERIAL_COMBINE_MAX:
        if value == other:
            return 0.5
        if (value < other) == (combine == MATERIAL_COMBINE_MIN):
            return 1.0
        return 0.0
    if combine == MATERIAL_COMBINE_MULTIPLY:
        return other
    return 0.5


@wp.kernel
def _scatter_contact_row_mu_grad(
    contact_count: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_path: wp.array[int],
    slots_needed: wp.array[int],
    shape_mu: wp.array[float],
    shape_material_friction_mode: wp.array[wp.int32],
    friction_combine: int,
    friction_scale: float,
    row_mu: wp.array2d[float],
    row_mu_grad: wp.array2d[float],
    torsion: int,
    torsion_group: wp.array2d[int],
    row_parent: wp.array2d[int],
    world_flags: wp.array[int],
    rejected_flags: int,
    # outputs, accumulated
    shape_material_mu_grad: wp.array[float],
):
    """Chain each contact's row coefficient adjoints to its shapes' ``shape_material_mu`` (_dense_contact_row_kinds).

    A contact's normal and two tangent rows hold its pair coefficient ``mu`` times a constant: one, or a friction
    patch anchor's share of the region's budget (link_patch_rows), so ``d row_mu / d mu = row_mu / mu``. A pair with
    ``mu = 0`` takes a factor of one. ``shape_mu`` is the solver's scaled copy, ``friction_scale *
    shape_material_mu``; a shape whose scaled coefficient was not finite holds zero there and gets no gradient.
    A contact-torsion spin row carries its group's coefficient; the group's lead contact (the row's parent) adds it.
    A world with a ``rejected_flags`` bit in ``world_flags`` adds nothing: its step was rejected
    (``zero_nonfinite_adjoints`` or ``forward_residual_policy``), as for its input-state and control adjoints.
    """
    c = wp.tid()
    if c >= wp.min(contact_count[0], contact_normal.shape[0]):
        return
    slot = contact_slot[c]
    if contact_path[c] < 0 or contact_path[c] > 1 or slot < 0:
        return
    if world_flags:
        if (world_flags[contact_world[c]] & rejected_flags) != 0:
            return
    a = shape0[c]
    b = shape1[c]
    if contact_friction_mode(shape_material_friction_mode, a, b) == int(ShapeFrictionMode.NONE):
        return
    world = contact_world[c]
    value_a = float(0.0)
    value_b = float(0.0)
    if a >= 0:
        value_a = shape_mu[a]
    if b >= 0:
        value_b = shape_mu[b]
    mu = combine_coefficient_pair(value_a, a >= 0, value_b, b >= 0, friction_combine)
    rows = int(1)
    if slots_needed[c] >= 3:
        rows = 3
    g = float(0.0)
    for t in range(rows):
        if mu > 0.0:
            g += row_mu_grad[world, slot + t] * (row_mu[world, slot + t] / mu)
        else:
            g += row_mu_grad[world, slot + t]
    if torsion != 0:
        spin = torsion_group[world, slot]
        if spin >= 0 and row_parent[world, spin] == slot:
            if mu > 0.0:
                g += row_mu_grad[world, spin] * (row_mu[world, spin] / mu)
            else:
                g += row_mu_grad[world, spin]
    if g == 0.0:
        return
    if a >= 0:
        wp.atomic_add(
            shape_material_mu_grad, a, g * friction_scale * _combine_partial(value_a, value_b, b >= 0, friction_combine)
        )
    if b >= 0:
        wp.atomic_add(
            shape_material_mu_grad, b, g * friction_scale * _combine_partial(value_b, value_a, a >= 0, friction_combine)
        )


# The taped row kernels stay apart: one kernel's adjoint would pass more than the 4 KB of launch parameters that a
# CUDA graph capture takes on older drivers.
@wp.kernel
def _dense_contact_rows(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    contact_surface_normal_velocity: bool,
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    shape_material_restitution: wp.array[float],
    restitution_combine: int,
    restitution_velocity_threshold: float,
    contact_shared_anchor: int,
    max_depenetration_velocity: wp.array[float],
    # outputs
    row_phi: wp.array2d[float],
    row_target_velocity: wp.array2d[float],
    row_rebound_velocity: wp.array2d[float],
    row_max_depenetration: wp.array2d[float],
):
    """Gap, target, rebound and depenetration bound of each contact's normal row, one thread per contact.

    One thread per contact slot: Warp's reverse of an empty strided range replays one iteration.
    """
    c = wp.tid()
    if c < wp.min(contact_count[0], point0.shape[0]):
        slot = contact_slot[c]
        if contact_path[c] >= 0 and contact_path[c] <= 1 and slot >= 0:
            world = contact_world[c]
            normal = -contact_normal[c]
            body_a = int(-1)
            body_b = int(-1)
            if shape0[c] >= 0:
                body_a = shape_body[shape0[c]]
            if shape1[c] >= 0:
                body_b = shape_body[shape1[c]]
            point_a, point_b = _contact_world_points(
                c, point0, point1, normal, body_a, body_b, margin0, margin1, body_q
            )
            target_a = point_a
            target_b = point_b
            if contact_shared_anchor != 0:
                anchor = 0.5 * (point_a + point_b)
                target_a = anchor
                target_b = anchor
            restitution = mixed_contact_restitution(
                shape0[c], shape1[c], shape_material_restitution, restitution_combine
            )
            normal_target = (
                surface_contact_target(contact_surface_velocity, c, normal) if contact_surface_normal_velocity else 0.0
            )
            row_rebound_velocity[world, slot] = contact_rebound_velocity(
                restitution,
                body_a,
                contact_art_a[c],
                body_b,
                contact_art_b[c],
                target_a,
                target_b,
                normal,
                articulation_origin,
                body_v_s,
                restitution_velocity_threshold,
                normal_target,
            )
            row_max_depenetration[world, slot] = contact_max_depenetration_velocity(
                body_a, body_b, max_depenetration_velocity
            )
            row_phi[world, slot] = wp.dot(normal, point_a - point_b)
            row_target_velocity[world, slot] = normal_target + prescribed_relative_contact_target(
                body_a,
                contact_art_a[c],
                body_b,
                contact_art_b[c],
                target_a,
                target_b,
                normal,
                prescribed_articulation,
                articulation_origin,
                body_v_s,
            )


@wp.kernel
def _dense_contact_friction_rows(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    slots_needed: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_v_s: wp.array[wp.spatial_vector],
    contact_surface_velocity: wp.array[wp.vec3],
    prescribed_articulation: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    contact_shared_anchor: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    contact_friction_shared_anchor: int,
    patches: int,
    patch_point: wp.array[wp.vec3],
    patch_phi: wp.array[wp.vec2],
    patch_source: wp.array[int],
    patch_delta_row: wp.array[wp.vec3],
    patch_local_a: wp.array[wp.vec3],
    patch_local_b: wp.array[wp.vec3],
    patch_q0: wp.array[wp.transform],
    # outputs
    row_phi: wp.array2d[float],
    row_target_velocity: wp.array2d[float],
):
    """Anchor displacement and target of each contact's sliding pair and free-body angular rows."""
    c = wp.tid()
    if c < wp.min(contact_count[0], point0.shape[0]):
        slot = contact_slot[c]
        if contact_path[c] >= 0 and contact_path[c] <= 1 and slot >= 0 and slots_needed[c] >= 3:
            world = contact_world[c]
            normal = -contact_normal[c]
            body_a = int(-1)
            body_b = int(-1)
            if shape0[c] >= 0:
                body_a = shape_body[shape0[c]]
            if shape1[c] >= 0:
                body_b = shape_body[shape1[c]]
            point_a, point_b = _contact_world_points(
                c, point0, point1, normal, body_a, body_b, margin0, margin1, body_q
            )
            anchor = 0.5 * (point_a + point_b)
            t0, t1 = contact_tangent_basis(normal)
            friction_a = point_a
            friction_b = point_b
            if contact_shared_anchor != 0 or contact_friction_shared_anchor != 0:
                friction_a = anchor
                friction_b = anchor
            spring = wp.vec2(0.0)
            if patches != 0:
                friction_a = _patch_point(body_q, patch_q0, body_a, patch_point[c], patch_local_a[c])
                friction_b = _patch_point(body_q, patch_q0, body_b, patch_point[c], patch_local_b[c])
                spring = patch_phi[c]
                if patch_source[c] >= 0:
                    # Zero-valued; carries the carried displacement's derivative (_patch_history_delta).
                    delta = patch_delta_row[c]
                    spring += wp.vec2(wp.dot(t0, delta), wp.dot(t1, delta))
            for k in range(2):
                tangent = t0
                if k == 1:
                    tangent = t1
                row = slot + 1 + k
                row_phi[world, row] = spring[k]
                row_target_velocity[world, row] = prescribed_relative_contact_target(
                    body_a,
                    contact_art_a[c],
                    body_b,
                    contact_art_b[c],
                    friction_a,
                    friction_b,
                    tangent,
                    prescribed_articulation,
                    articulation_origin,
                    body_v_s,
                ) + surface_contact_target(contact_surface_velocity, c, tangent)
            # build_mf_angular_friction_rows: free-rigid rolling pair and spin rows after the sliding pair.
            torsional, rolling = free_rigid_angular_friction_coefficients(
                shape0[c], shape1[c], shape_material_friction_mode, free_rigid_mu_torsional, free_rigid_mu_rolling
            )
            for row_offset in range(3, slots_needed[c]):
                _angular_type, _angular_mu, axis = _free_rigid_angular_row(
                    row_offset, torsional, rolling, t0, t1, normal
                )
                row = slot + row_offset
                row_phi[world, row] = 0.0
                # A prescribed side's angular rate moves into the target, as in build_mf_angular_friction_rows.
                known = float(0.0)
                if body_a >= 0 and contact_art_a[c] >= 0 and prescribed_articulation[contact_art_a[c]] != 0:
                    known += wp.dot(axis, wp.spatial_bottom(body_v_s[body_a]))
                if body_b >= 0 and contact_art_b[c] >= 0 and prescribed_articulation[contact_art_b[c]] != 0:
                    known -= wp.dot(axis, wp.spatial_bottom(body_v_s[body_b]))
                row_target_velocity[world, row] = -known


@wp.func
def _angular_jacobian_entry(
    body: int,
    art: int,
    sign: float,
    axis: wp.vec3,
    local_dof: int,
    articulation_dof_start: wp.array[int],
    body_dof_chain: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
):
    """One DOF's projection of the body's angular velocity on ``axis``."""
    value = float(0.0)
    if body >= 0 and body_dof_chain[body, local_dof] != 0:
        S = joint_S_s[articulation_dof_start[art] + local_dof]
        value = sign * wp.dot(axis, wp.vec3(S[3], S[4], S[5]))
    return value


@wp.func
def _contact_jacobian_entry(
    body: int,
    art: int,
    sign: float,
    point_world: wp.vec3,
    direction: wp.vec3,
    local_dof: int,
    articulation_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_dof_chain: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
):
    """accumulate_jacobian_row_world's contribution of one DOF, from the chain table."""
    value = float(0.0)
    if body >= 0 and body_dof_chain[body, local_dof] != 0:
        S = joint_S_s[articulation_dof_start[art] + local_dof]
        lin = wp.vec3(S[0], S[1], S[2])
        ang = wp.vec3(S[3], S[4], S[5])
        v = lin + wp.cross(ang, point_world - articulation_origin[art])
        value = sign * wp.dot(direction, v)
    return value


@wp.kernel
def _dense_contact_jacobian(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_dof_chain: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    contact_shared_anchor: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    contact_friction_shared_anchor: int,
    patches: int,
    patch_point_a: wp.array[wp.vec3],
    patch_point_b: wp.array[wp.vec3],
    patch_local_a: wp.array[wp.vec3],
    patch_local_b: wp.array[wp.vec3],
    patch_q0: wp.array[wp.transform],
    # outputs
    J_group: wp.array3d[float],
):
    """Normal, point-friction and free-rigid angular Jacobian entries per (contact, DOF).

    Linear rows sum in populate_world_J_for_size's order; angular rows are pure angular, as in
    build_mf_angular_friction_rows.
    """
    c, dof = wp.tid()
    if c < wp.min(contact_count[0], point0.shape[0]):
        slot = contact_slot[c]
        if contact_path[c] >= 0 and contact_path[c] <= 1 and slot >= 0:
            normal = -contact_normal[c]
            body_a = int(-1)
            body_b = int(-1)
            if shape0[c] >= 0:
                body_a = shape_body[shape0[c]]
            if shape1[c] >= 0:
                body_b = shape_body[shape1[c]]
            point_a, point_b = _contact_world_points(
                c, point0, point1, normal, body_a, body_b, margin0, margin1, body_q
            )
            anchor = 0.5 * (point_a + point_b)
            friction_a = point_a
            friction_b = point_b
            if contact_shared_anchor != 0:
                point_a = anchor
                point_b = anchor
            if contact_shared_anchor != 0 or contact_friction_shared_anchor != 0:
                friction_a = anchor
                friction_b = anchor
            if patches != 0:
                friction_a = _patch_point(body_q, patch_q0, body_a, patch_point_a[c], patch_local_a[c])
                friction_b = _patch_point(body_q, patch_q0, body_b, patch_point_b[c], patch_local_b[c])
            art_a = contact_art_a[c]
            art_b = contact_art_b[c]
            a_matches = art_a >= 0 and articulation_response_dof_count[art_a] == target_size
            b_matches = art_b >= 0 and articulation_response_dof_count[art_b] == target_size
            row_total = 1
            t0, t1 = contact_tangent_basis(normal)
            if slots_needed[c] >= 3:
                row_total = 3
            torsional, rolling = free_rigid_angular_friction_coefficients(
                shape0[c], shape1[c], shape_material_friction_mode, free_rigid_mu_torsional, free_rigid_mu_rolling
            )
            for row_offset in range(3, slots_needed[c]):
                _angular_type, _angular_mu, axis = _free_rigid_angular_row(
                    row_offset, torsional, rolling, t0, t1, normal
                )
                if a_matches:
                    value_a = _angular_jacobian_entry(
                        body_a, art_a, 1.0, axis, dof, articulation_dof_start, body_dof_chain, joint_S_s
                    )
                    if b_matches and art_b == art_a:
                        value_a += _angular_jacobian_entry(
                            body_b, art_b, -1.0, axis, dof, articulation_dof_start, body_dof_chain, joint_S_s
                        )
                    J_group[art_group_idx[art_a], slot + row_offset, dof] = value_a
                if b_matches and art_b != art_a:
                    value_b = _angular_jacobian_entry(
                        body_b, art_b, -1.0, axis, dof, articulation_dof_start, body_dof_chain, joint_S_s
                    )
                    J_group[art_group_idx[art_b], slot + row_offset, dof] = value_b
            for k in range(row_total):
                direction = normal
                if k == 1:
                    direction = t0
                elif k == 2:
                    direction = t1
                row_a = point_a
                row_b = point_b
                if k > 0:
                    row_a = friction_a
                    row_b = friction_b
                if a_matches:
                    value = float(0.0)
                    value += _contact_jacobian_entry(
                        body_a,
                        art_a,
                        1.0,
                        row_a,
                        direction,
                        dof,
                        articulation_dof_start,
                        articulation_origin,
                        body_dof_chain,
                        joint_S_s,
                    )
                    if b_matches and art_b == art_a:
                        value += _contact_jacobian_entry(
                            body_b,
                            art_b,
                            -1.0,
                            row_b,
                            direction,
                            dof,
                            articulation_dof_start,
                            articulation_origin,
                            body_dof_chain,
                            joint_S_s,
                        )
                    J_group[art_group_idx[art_a], slot + k, dof] = value
                if b_matches and art_b != art_a:
                    value = float(0.0)
                    value += _contact_jacobian_entry(
                        body_b,
                        art_b,
                        -1.0,
                        row_b,
                        direction,
                        dof,
                        articulation_dof_start,
                        articulation_origin,
                        body_dof_chain,
                        joint_S_s,
                    )
                    J_group[art_group_idx[art_b], slot + k, dof] = value


@wp.func
def _transform_point_adj(xform: wp.transform, v: wp.vec3, d_out: wp.vec3) -> wp.transform:
    """Adjoint of Warp's wp.transform_point(xform, v) with respect to xform."""
    q = wp.transform_get_rotation(xform)
    qv = wp.vec3(q[0], q[1], q[2])
    qw = q[3]
    d_qw = 4.0 * qw * wp.dot(v, d_out) + 2.0 * wp.dot(d_out, wp.cross(qv, v))
    d_qv = 2.0 * wp.dot(qv, d_out) * v + 2.0 * wp.dot(qv, v) * d_out + 2.0 * qw * wp.cross(v, d_out)
    return wp.transform(d_out, wp.quat(d_qv[0], d_qv[1], d_qv[2], d_qw))


@wp.kernel(enable_backward=False)
def _dense_contact_jacobian_adj(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_slot: wp.array[int],
    contact_art_a: wp.array[int],
    contact_art_b: wp.array[int],
    contact_path: wp.array[int],
    slots_needed: wp.array[int],
    target_size: int,
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    articulation_dof_start: wp.array[int],
    articulation_origin: wp.array[wp.vec3],
    body_dof_chain: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    contact_shared_anchor: int,
    shape_material_friction_mode: wp.array[wp.int32],
    free_rigid_mu_torsional: wp.array[float],
    free_rigid_mu_rolling: wp.array[float],
    contact_friction_shared_anchor: int,
    patches: int,
    patch_point_a: wp.array[wp.vec3],
    patch_point_b: wp.array[wp.vec3],
    patch_local_a: wp.array[wp.vec3],
    patch_local_b: wp.array[wp.vec3],
    patch_q0: wp.array[wp.transform],
    J_bar: wp.array3d[float],
    # outputs, accumulated
    body_q_bar: wp.array[wp.transform],
    articulation_origin_bar: wp.array[wp.vec3],
    joint_S_s_bar: wp.array[wp.spatial_vector],
    patch_point_a_bar: wp.array[wp.vec3],
    patch_point_b_bar: wp.array[wp.vec3],
):
    """Contact-parallel early-skip adjoint of _dense_contact_jacobian (geom_deriv=False)."""
    c = wp.tid()
    if c >= wp.min(contact_count[0], point0.shape[0]):
        return
    slot = contact_slot[c]
    if contact_path[c] < 0 or contact_path[c] > 1 or slot < 0:
        return
    art_a = contact_art_a[c]
    art_b = contact_art_b[c]
    a_matches = art_a >= 0 and articulation_response_dof_count[art_a] == target_size
    b_matches = art_b >= 0 and articulation_response_dof_count[art_b] == target_size
    if not a_matches and not b_matches:
        return
    n_slots = slots_needed[c]
    g_a = art_group_idx[art_a] if a_matches else -1
    g_b = art_group_idx[art_b] if b_matches else -1

    # Early-skip inactive contacts whose Jacobian adjoints are all zero.
    any_nz = int(0)
    for r in range(n_slots):
        for dof in range(target_size):
            if a_matches and J_bar[g_a, slot + r, dof] != 0.0:
                any_nz = 1
            if b_matches and art_b != art_a and J_bar[g_b, slot + r, dof] != 0.0:
                any_nz = 1
    if any_nz == 0:
        return

    normal = -contact_normal[c]
    body_a = shape_body[shape0[c]] if shape0[c] >= 0 else -1
    body_b = shape_body[shape1[c]] if shape1[c] >= 0 else -1
    point_a, point_b = _contact_world_points(c, point0, point1, normal, body_a, body_b, margin0, margin1, body_q)
    anchor = 0.5 * (point_a + point_b)
    row_pt_a = anchor if contact_shared_anchor != 0 else point_a
    row_pt_b = anchor if contact_shared_anchor != 0 else point_b
    fric_pt_a = anchor if (contact_shared_anchor != 0 or contact_friction_shared_anchor != 0) else point_a
    fric_pt_b = anchor if (contact_shared_anchor != 0 or contact_friction_shared_anchor != 0) else point_b
    if patches != 0:
        fric_pt_a = _patch_point(body_q, patch_q0, body_a, patch_point_a[c], patch_local_a[c])
        fric_pt_b = _patch_point(body_q, patch_q0, body_b, patch_point_b[c], patch_local_b[c])

    t0, t1 = contact_tangent_basis(normal)
    row_total = 3 if n_slots >= 3 else 1
    if n_slots > 3:
        torsional, rolling = free_rigid_angular_friction_coefficients(
            shape0[c], shape1[c], shape_material_friction_mode, free_rigid_mu_torsional, free_rigid_mu_rolling
        )
        for row_offset in range(3, n_slots):
            _angular_type, _angular_mu, axis = _free_rigid_angular_row(row_offset, torsional, rolling, t0, t1, normal)
            for dof in range(target_size):
                if a_matches:
                    jb = J_bar[g_a, slot + row_offset, dof]
                    if jb != 0.0:
                        if body_a >= 0 and body_dof_chain[body_a, dof] != 0:
                            da = jb * axis
                            wp.atomic_add(
                                joint_S_s_bar,
                                articulation_dof_start[art_a] + dof,
                                wp.spatial_vector(0.0, 0.0, 0.0, da[0], da[1], da[2]),
                            )
                        if b_matches and art_b == art_a and body_b >= 0 and body_dof_chain[body_b, dof] != 0:
                            db = -jb * axis
                            wp.atomic_add(
                                joint_S_s_bar,
                                articulation_dof_start[art_b] + dof,
                                wp.spatial_vector(0.0, 0.0, 0.0, db[0], db[1], db[2]),
                            )
                if b_matches and art_b != art_a:
                    jb = J_bar[g_b, slot + row_offset, dof]
                    if jb != 0.0 and body_b >= 0 and body_dof_chain[body_b, dof] != 0:
                        db = -jb * axis
                        wp.atomic_add(
                            joint_S_s_bar,
                            articulation_dof_start[art_b] + dof,
                            wp.spatial_vector(0.0, 0.0, 0.0, db[0], db[1], db[2]),
                        )

    d_row_a = wp.vec3(0.0, 0.0, 0.0)
    d_row_b = wp.vec3(0.0, 0.0, 0.0)
    d_fric_a = wp.vec3(0.0, 0.0, 0.0)
    d_fric_b = wp.vec3(0.0, 0.0, 0.0)
    d_orig_a = wp.vec3(0.0, 0.0, 0.0)
    d_orig_b = wp.vec3(0.0, 0.0, 0.0)
    orig_a = articulation_origin[art_a] if a_matches else wp.vec3(0.0, 0.0, 0.0)
    orig_b = articulation_origin[art_b] if b_matches else wp.vec3(0.0, 0.0, 0.0)
    dof_start_a = articulation_dof_start[art_a] if a_matches else 0
    dof_start_b = articulation_dof_start[art_b] if b_matches else 0

    for k in range(row_total):
        direction = normal
        if k == 1:
            direction = t0
        elif k == 2:
            direction = t1
        ra_pt = fric_pt_a if k > 0 else row_pt_a
        rb_pt = fric_pt_b if k > 0 else row_pt_b
        r_a = ra_pt - orig_a
        r_b = rb_pt - orig_b
        for dof in range(target_size):
            if a_matches:
                jb = J_bar[g_a, slot + k, dof]
                if jb != 0.0:
                    if body_a >= 0 and body_dof_chain[body_a, dof] != 0:
                        S = joint_S_s[dof_start_a + dof]
                        ang = wp.vec3(S[3], S[4], S[5])
                        d_lin = jb * direction
                        d_ang = jb * wp.cross(r_a, direction)
                        wp.atomic_add(
                            joint_S_s_bar,
                            dof_start_a + dof,
                            wp.spatial_vector(d_lin[0], d_lin[1], d_lin[2], d_ang[0], d_ang[1], d_ang[2]),
                        )
                        d_r = jb * wp.cross(direction, ang)
                        if k > 0:
                            d_fric_a += d_r
                        else:
                            d_row_a += d_r
                        d_orig_a -= d_r
                    if b_matches and art_b == art_a and body_b >= 0 and body_dof_chain[body_b, dof] != 0:
                        S = joint_S_s[dof_start_b + dof]
                        ang = wp.vec3(S[3], S[4], S[5])
                        d_lin = -jb * direction
                        d_ang = -jb * wp.cross(r_b, direction)
                        wp.atomic_add(
                            joint_S_s_bar,
                            dof_start_b + dof,
                            wp.spatial_vector(d_lin[0], d_lin[1], d_lin[2], d_ang[0], d_ang[1], d_ang[2]),
                        )
                        d_r = -jb * wp.cross(direction, ang)
                        if k > 0:
                            d_fric_b += d_r
                        else:
                            d_row_b += d_r
                        d_orig_b -= d_r
            if b_matches and art_b != art_a:
                jb = J_bar[g_b, slot + k, dof]
                if jb != 0.0 and body_b >= 0 and body_dof_chain[body_b, dof] != 0:
                    S = joint_S_s[dof_start_b + dof]
                    ang = wp.vec3(S[3], S[4], S[5])
                    d_lin = -jb * direction
                    d_ang = -jb * wp.cross(r_b, direction)
                    wp.atomic_add(
                        joint_S_s_bar,
                        dof_start_b + dof,
                        wp.spatial_vector(d_lin[0], d_lin[1], d_lin[2], d_ang[0], d_ang[1], d_ang[2]),
                    )
                    d_r = -jb * wp.cross(direction, ang)
                    if k > 0:
                        d_fric_b += d_r
                    else:
                        d_row_b += d_r
                    d_orig_b -= d_r

    if a_matches and (d_orig_a[0] != 0.0 or d_orig_a[1] != 0.0 or d_orig_a[2] != 0.0):
        wp.atomic_add(articulation_origin_bar, art_a, d_orig_a)
    if b_matches and (d_orig_b[0] != 0.0 or d_orig_b[1] != 0.0 or d_orig_b[2] != 0.0):
        wp.atomic_add(articulation_origin_bar, art_b, d_orig_b)

    d_pt_a = 0.5 * (d_row_a + d_row_b) if contact_shared_anchor != 0 else d_row_a
    d_pt_b = 0.5 * (d_row_a + d_row_b) if contact_shared_anchor != 0 else d_row_b
    if patches != 0:
        if patch_point_a_bar and (d_fric_a[0] != 0.0 or d_fric_a[1] != 0.0 or d_fric_a[2] != 0.0):
            wp.atomic_add(patch_point_a_bar, c, d_fric_a)
        if patch_point_b_bar and (d_fric_b[0] != 0.0 or d_fric_b[1] != 0.0 or d_fric_b[2] != 0.0):
            wp.atomic_add(patch_point_b_bar, c, d_fric_b)
        if body_a >= 0 and (d_fric_a[0] != 0.0 or d_fric_a[1] != 0.0 or d_fric_a[2] != 0.0):
            wp.atomic_add(body_q_bar, body_a, _transform_point_adj(body_q[body_a], patch_local_a[c], d_fric_a))
        if body_b >= 0 and (d_fric_b[0] != 0.0 or d_fric_b[1] != 0.0 or d_fric_b[2] != 0.0):
            wp.atomic_add(body_q_bar, body_b, _transform_point_adj(body_q[body_b], patch_local_b[c], d_fric_b))
    elif contact_shared_anchor != 0 or contact_friction_shared_anchor != 0:
        d_pt_a += 0.5 * (d_fric_a + d_fric_b)
        d_pt_b += 0.5 * (d_fric_a + d_fric_b)
    else:
        d_pt_a += d_fric_a
        d_pt_b += d_fric_b

    if body_a >= 0 and (d_pt_a[0] != 0.0 or d_pt_a[1] != 0.0 or d_pt_a[2] != 0.0):
        wp.atomic_add(body_q_bar, body_a, _transform_point_adj(body_q[body_a], point0[c], d_pt_a))
    if body_b >= 0 and (d_pt_b[0] != 0.0 or d_pt_b[1] != 0.0 or d_pt_b[2] != 0.0):
        wp.atomic_add(body_q_bar, body_b, _transform_point_adj(body_q[body_b], point1[c], d_pt_b))


@wp.kernel
def _rhs_accum_world_par_row(
    world_constraint_count: wp.array[int],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    group_to_art: wp.array[int],
    art_dof_start: wp.array[int],
    v_hat: wp.array[float],
    J_group: wp.array3d[float],
    n_dofs: int,
    max_constraints: int,
    rhs_in: wp.array2d[float],
    # outputs
    world_rhs: wp.array2d[float],
):
    """``rhs_in`` plus ``J v_hat`` of one size group, a world's articulations summed in a fixed order."""
    world, c = wp.tid()
    if c >= world_constraint_count[world]:
        return
    jv = float(0.0)
    for i in range(world_group_start[world], world_group_start[world + 1]):
        group_idx = world_groups[i]
        dof_start = art_dof_start[group_to_art[group_idx]]
        for d in range(n_dofs):
            jv += J_group[group_idx, c, d] * v_hat[dof_start + d]
    world_rhs[world, c] = rhs_in[world, c] + jv


@wp.kernel
def _apply_impulses_world_par_dof(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_dof_start: wp.array[int],
    n_dofs: int,
    n_arts: int,
    world_constraint_count: wp.array[int],
    Y_group: wp.array3d[float],
    world_impulses: wp.array2d[float],
    v_hat: wp.array[float],
    # outputs
    v_out: wp.array[float],
):
    """``v_out = v_hat + Y impulses`` for one size group, one thread per articulation DOF."""
    tid = wp.tid()
    local_dof = tid % n_dofs
    idx = tid // n_dofs
    if idx >= n_arts:
        return
    art = group_to_art[idx]
    world = art_to_world[art]
    delta_v = float(0.0)
    for c in range(world_constraint_count[world]):
        delta_v += Y_group[idx, c, local_dof] * world_impulses[world, c]
    global_dof = art_dof_start[art] + local_dof
    v_out[global_dof] = v_hat[global_dof] + delta_v


@wp.kernel
def _dense_contact_restitution(
    row_count: wp.array[int],
    row_phi: wp.array2d[float],
    baumgarte: float,
    row_type: wp.array2d[int],
    row_rebound_velocity: wp.array2d[float],
    row_max_depenetration: wp.array2d[float],
    rhs: wp.array2d[float],
    row_w: wp.array2d[float],
    dt: float,
    contact_speculative_scale: float,
    # outputs
    rhs_out: wp.array2d[float],
    row_w_out: wp.array2d[float],
):
    """Depenetration clamp and restitution of the default contact RHS, into a separate array.

    Both are nonsmooth events: the clamp activating and restitution firing.
    """
    world, i = wp.tid()
    if i >= row_count[world]:
        return
    value = rhs[world, i]
    row_w_out[world, i] = row_w[world, i]
    if row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
        rhs_out[world, i] = value
        return
    phi = row_phi[world, i]
    geometric_bias = contact_speculative_scale * phi / dt
    if phi < 0.0:
        geometric_bias = baumgarte * phi / dt
        max_depenetration = row_max_depenetration[world, i]
        if max_depenetration > 0.0 and wp.isfinite(max_depenetration) and geometric_bias < -max_depenetration:
            value = value - geometric_bias - max_depenetration
            geometric_bias = -max_depenetration
    rebound_velocity = row_rebound_velocity[world, i]
    if rebound_velocity > 0.0:
        relative_incident = value - geometric_bias
        if contact_restitution_fires(phi, relative_incident, dt):
            value = relative_incident - rebound_velocity
            # A firing rebound target is solved rigid, as apply_world_contact_restitution does.
            row_w_out[world, i] = 1.0
    rhs_out[world, i] = value


@wp.kernel
def _delassus_dense(
    J_group: wp.array3d[float],
    Y_group: wp.array3d[float],
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    max_rows: int,
    n_arts: int,
    # outputs
    world_C: wp.array3d[float],
    world_diag: wp.array2d[float],
):
    """delassus_par_row_col without its nonzero gate, which the reverse pass evaluates before the loop sum."""
    idx, i, j = wp.tid()
    world = art_to_world[group_to_art[idx]]
    m = row_count[world]
    if i >= m or j >= m:
        return
    val = float(0.0)
    for k in range(n_dofs):
        val += J_group[idx, i, k] * Y_group[idx, j, k]
    wp.atomic_add(world_C, world, i, j, val)
    if i == j:
        wp.atomic_add(world_diag, world, i, val)


@wp.kernel
def _delassus_dense_ordered(
    J_group: wp.array3d[float],
    Y_group: wp.array3d[float],
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    row_count: wp.array[int],
    n_dofs: int,
    C_in: wp.array3d[float],
    diag_in: wp.array2d[float],
    # outputs
    world_C: wp.array3d[float],
    world_diag: wp.array2d[float],
):
    """_delassus_dense with each world's articulations of one size summed in their listed order, added to the
    previous size groups' ``C_in`` and ``diag_in`` (None for the first group)."""
    world, i, j = wp.tid()
    m = row_count[world]
    if i >= m or j >= m:
        return
    val = float(0.0)
    for g in range(world_group_start[world], world_group_start[world + 1]):
        group = world_groups[g]
        for k in range(n_dofs):
            val += J_group[group, i, k] * Y_group[group, j, k]
    entry = val
    if C_in:
        entry = C_in[world, i, j] + val
    world_C[world, i, j] = entry
    if i == j:
        diagonal = val
        if diag_in:
            diagonal = diag_in[world, i] + val
        world_diag[world, i] = diagonal


def _sweep_patches(solver: SolverSteel, patches: bool) -> int:
    """The dense sweeps' ``patches`` flag: 0 without patches, 1 with anchors, 2 with the patch ellipsoid."""
    if not patches:
        return 0
    return 2 if solver._friction_patch_ellipsoid else 1


@wp.kernel
def _dense_pgs_sweep(
    row_count: wp.array[int],
    diag: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    omega: float,
    skip_friction: int,
    patches: int,
    ring: wp.array2d[int],
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_max_impulse: wp.array2d[float],
    impulses_in: wp.array2d[float],
    # outputs
    residuals: wp.array2d[float],
    pair_load: wp.array2d[float],
    impulses_out: wp.array2d[float],
):
    """One pgs_solve_loop sweep for drive, limit, normal and point-friction rows; earlier rows read impulses_out.

    Residuals are stored and read back: the reverse pass replays code after a dynamic loop with the
    loop-carried sum's initial value, so projections must branch on stored values.
    """
    world = wp.tid()
    m = row_count[world]
    for i in range(m):
        kind = row_type[world, i]
        if kind == PGS_CONSTRAINT_TYPE_TORSION or kind == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            # Torsion and velocity-limit rows follow every other row of the sweep, as in the matrix-free kernel.
            impulses_out[world, i] = impulses_in[world, i]
        elif _is_friction_row(kind) and skip_friction != 0:
            impulses_out[world, i] = 0.0
        elif _coupled_first(patches, row_type, row_parent, ring, world, i) != -1:
            # A coupled patch: the lower anchor solves both anchors' rows on the patch ellipsoid, the upper one skips.
            first = _coupled_first(patches, row_type, row_parent, ring, world, i)
            if first >= 0:
                load = _ring_load(
                    row_type, ring, impulses_in, impulses_out, world, row_parent[world, i], i, m, pair_load
                )
                w_a = rhs[world, i]
                for ja in range(m):
                    impulse_a = impulses_in[world, ja]
                    if ja < i:
                        impulse_a = impulses_out[world, ja]
                    w_a += C[world, i, ja] * impulse_a
                w_a += _early_rows(
                    patches, skip_friction, row_type, row_parent, ring, C, impulses_in, impulses_out, world, i, i
                )
                residuals[world, i] = w_a
                w_b = rhs[world, i + 1]
                for jb in range(m):
                    impulse_b = impulses_in[world, jb]
                    if jb < i:
                        impulse_b = impulses_out[world, jb]
                    w_b += C[world, i + 1, jb] * impulse_b
                w_b += _early_rows(
                    patches, skip_friction, row_type, row_parent, ring, C, impulses_in, impulses_out, world, i + 1, i
                )
                residuals[world, i + 1] = w_b
                w_c = rhs[world, first]
                for jc in range(m):
                    impulse_c = impulses_in[world, jc]
                    if jc < i:
                        impulse_c = impulses_out[world, jc]
                    w_c += C[world, first, jc] * impulse_c
                w_c += _early_rows(
                    patches, skip_friction, row_type, row_parent, ring, C, impulses_in, impulses_out, world, first, i
                )
                residuals[world, first] = w_c
                w_d = rhs[world, first + 1]
                for jd in range(m):
                    impulse_d = impulses_in[world, jd]
                    if jd < i:
                        impulse_d = impulses_out[world, jd]
                    w_d += C[world, first + 1, jd] * impulse_d
                w_d += _early_rows(
                    patches,
                    skip_friction,
                    row_type,
                    row_parent,
                    ring,
                    C,
                    impulses_in,
                    impulses_out,
                    world,
                    first + 1,
                    i,
                )
                residuals[world, first + 1] = w_d
                rows = wp.vec4i(i, i + 1, first, first + 1)
                total = row_mu[world, i] + row_mu[world, first]
                share = float(0.5)
                if total > 0.0:
                    share = row_mu[world, i] / total
                solved = _patch_ellipsoid(
                    _coupled_block(C, world, rows),
                    wp.vec4(
                        residuals[world, i],
                        residuals[world, i + 1],
                        residuals[world, first],
                        residuals[world, first + 1],
                    ),
                    wp.vec4(
                        impulses_in[world, i],
                        impulses_in[world, i + 1],
                        impulses_in[world, first],
                        impulses_in[world, first + 1],
                    ),
                    share,
                    1.0 - share,
                    -row_mu[world, i + 1],
                    wp.max(total * load, 0.0),
                    omega,
                )
                impulses_out[world, i] = solved[0]
                impulses_out[world, i + 1] = solved[1]
                impulses_out[world, first] = solved[2]
                impulses_out[world, first + 1] = solved[3]
        elif not _is_pair_row(kind) or i == _pair_first_row(kind, row_parent[world, i]):
            w = rhs[world, i]
            for j in range(m):
                impulse = impulses_in[world, j]
                if j < i:
                    impulse = impulses_out[world, j]
                w += C[world, i, j] * impulse
            w += _early_rows(
                patches, skip_friction, row_type, row_parent, ring, C, impulses_in, impulses_out, world, i, i
            )
            residuals[world, i] = w
            residual = residuals[world, i]
            denom = diag[world, i]
            if kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
                # PhysX's PGS force-drive update; a drive row's rhs is J * v_hat, so the residual is J * v.
                new_impulse = impulses_in[world, i]
                if denom > 0.0:
                    max_impulse = drive_max_impulse[world, i]
                    new_impulse = wp.clamp(
                        new_impulse * drive_impulse_scale[world, i]
                        + residual * drive_velocity_scale[world, i]
                        + drive_bias[world, i],
                        -max_impulse,
                        max_impulse,
                    )
                impulses_out[world, i] = new_impulse
            elif not _is_pair_row(kind):
                new_impulse = impulses_in[world, i]
                if denom > 0.0:
                    # Contact regularization: w = 1 / (1 + g) on penetrating contact rows, else 1.
                    w = float(1.0)
                    if regularize != 0:
                        w = row_w[world, i]
                    old = impulses_in[world, i]
                    new_impulse = old + omega * (-residual / denom * w - (1.0 - w) * old)
                    unilateral = kind == PGS_CONSTRAINT_TYPE_CONTACT or kind == PGS_CONSTRAINT_TYPE_JOINT_LIMIT
                    if unilateral and new_impulse < 0.0:
                        new_impulse = 0.0
                    if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                        # A box bounded by the spin coefficient times the normal load.
                        spin_load = impulses_out[world, row_parent[world, i]]
                        if patches != 0:
                            spin_load = _ring_load(
                                row_type, ring, impulses_in, impulses_out, world, row_parent[world, i], i, m, pair_load
                            )
                        spin_radius = wp.max(row_mu[world, i] * spin_load, 0.0)
                        new_impulse = wp.clamp(new_impulse, -spin_radius, spin_radius)
                impulses_out[world, i] = new_impulse
            else:
                parent = row_parent[world, i]
                sibling = i + 1
                load = impulses_out[world, parent]
                if patches != 0:
                    # patch_normal_load: a region's anchors share the load of all its normal rows.
                    load = _ring_load(row_type, ring, impulses_in, impulses_out, world, parent, i, m, pair_load)
                radius = wp.max(row_mu[world, i] * load, 0.0)
                if radius <= 0.0:
                    impulses_out[world, i] = 0.0
                    impulses_out[world, sibling] = 0.0
                else:
                    w_sibling = rhs[world, sibling]
                    # Distinct names: two dynamic loops sharing locals in one outer iteration get a wrong adjoint.
                    for k in range(m):
                        impulse_k = impulses_in[world, k]
                        if k < i:
                            impulse_k = impulses_out[world, k]
                        w_sibling += C[world, sibling, k] * impulse_k
                    w_sibling += _early_rows(
                        patches,
                        skip_friction,
                        row_type,
                        row_parent,
                        ring,
                        C,
                        impulses_in,
                        impulses_out,
                        world,
                        sibling,
                        i,
                    )
                    residuals[world, sibling] = w_sibling
                    trial = _friction_pair(
                        denom,
                        C[world, i, sibling],
                        diag[world, sibling],
                        wp.vec2(residual, residuals[world, sibling]),
                        wp.vec2(impulses_in[world, i], impulses_in[world, sibling]),
                        radius,
                        omega,
                    )
                    a = trial[0]
                    b = trial[1]
                    magnitude = _guarded_sqrt(a * a + b * b)
                    if magnitude > radius:
                        scale = radius / magnitude
                        a *= scale
                        b *= scale
                    impulses_out[world, i] = a
                    impulses_out[world, sibling] = b


@wp.kernel(enable_backward=False)
def _dense_pgs_sweep_tiled(
    row_count: wp.array[int],
    diag: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_w: wp.array2d[float],
    regularize: int,
    omega: float,
    skip_friction: int,
    patches: int,
    ring: wp.array2d[int],
    drive_bias: wp.array2d[float],
    drive_velocity_scale: wp.array2d[float],
    drive_impulse_scale: wp.array2d[float],
    drive_max_impulse: wp.array2d[float],
    impulses_in: wp.array2d[float],
    # outputs
    residuals: wp.array2d[float],
    pair_load: wp.array2d[float],
    impulses_out: wp.array2d[float],
):
    """_dense_pgs_sweep with one warp per world: each row's dot product is split across lanes and reduced.

    Every lane computes the same projection from the reduced residual and writes the same values; impulses of
    earlier rows are read after the reduction's barrier. Untaped, and the residual sum order differs from the loop.
    """
    world, lane = wp.tid()
    m = row_count[world]
    for i in range(m):
        kind = row_type[world, i]
        if kind == PGS_CONSTRAINT_TYPE_TORSION or kind == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            # Torsion and velocity-limit rows follow every other row of the sweep, as in the matrix-free kernel.
            impulses_out[world, i] = impulses_in[world, i]
        elif _is_friction_row(kind) and skip_friction != 0:
            impulses_out[world, i] = 0.0
        elif _coupled_first(patches, row_type, row_parent, ring, world, i) != -1:
            first = _coupled_first(patches, row_type, row_parent, ring, world, i)
            if first >= 0:
                load = _ring_load(
                    row_type, ring, impulses_in, impulses_out, world, row_parent[world, i], i, m, pair_load
                )
                rows = wp.vec4i(i, i + 1, first, first + 1)
                r = wp.vec4(0.0)
                for block_row in range(4):
                    partial_a = float(0.0)
                    for ja in range(lane, m, TILE_LANES):
                        impulse_a = impulses_in[world, ja]
                        if ja < i:
                            impulse_a = impulses_out[world, ja]
                        partial_a += C[world, rows[block_row], ja] * impulse_a
                    early = _early_rows(
                        patches,
                        skip_friction,
                        row_type,
                        row_parent,
                        ring,
                        C,
                        impulses_in,
                        impulses_out,
                        world,
                        rows[block_row],
                        i,
                    )
                    r[block_row] = rhs[world, rows[block_row]] + wp.tile_extract(wp.tile_sum(wp.tile(partial_a)), 0)
                    r[block_row] = r[block_row] + early
                    residuals[world, rows[block_row]] = r[block_row]
                total = row_mu[world, i] + row_mu[world, first]
                share = float(0.5)
                if total > 0.0:
                    share = row_mu[world, i] / total
                x = wp.vec4(
                    impulses_in[world, i],
                    impulses_in[world, i + 1],
                    impulses_in[world, first],
                    impulses_in[world, first + 1],
                )
                solved = patch_ellipsoid_solve(
                    _coupled_block(C, world, rows),
                    r,
                    x,
                    share,
                    1.0 - share,
                    -row_mu[world, i + 1],
                    wp.max(total * load, 0.0),
                    omega,
                )
                for block_row in range(4):
                    impulses_out[world, rows[block_row]] = solved[block_row]
        elif not _is_pair_row(kind) or i == _pair_first_row(kind, row_parent[world, i]):
            partial = float(0.0)
            for j in range(lane, m, TILE_LANES):
                impulse = impulses_in[world, j]
                if j < i:
                    impulse = impulses_out[world, j]
                partial += C[world, i, j] * impulse
            residual = rhs[world, i] + wp.tile_extract(wp.tile_sum(wp.tile(partial)), 0)
            residual += _early_rows(
                patches, skip_friction, row_type, row_parent, ring, C, impulses_in, impulses_out, world, i, i
            )
            residuals[world, i] = residual
            denom = diag[world, i]
            if kind == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
                # PhysX's PGS force-drive update; a drive row's rhs is J * v_hat, so the residual is J * v.
                new_impulse = impulses_in[world, i]
                if denom > 0.0:
                    max_impulse = drive_max_impulse[world, i]
                    new_impulse = wp.clamp(
                        new_impulse * drive_impulse_scale[world, i]
                        + residual * drive_velocity_scale[world, i]
                        + drive_bias[world, i],
                        -max_impulse,
                        max_impulse,
                    )
                impulses_out[world, i] = new_impulse
            elif not _is_pair_row(kind):
                new_impulse = impulses_in[world, i]
                if denom > 0.0:
                    # Contact regularization: w = 1 / (1 + g) on penetrating contact rows, else 1.
                    w = float(1.0)
                    if regularize != 0:
                        w = row_w[world, i]
                    old = impulses_in[world, i]
                    new_impulse = old + omega * (-residual / denom * w - (1.0 - w) * old)
                    unilateral = kind == PGS_CONSTRAINT_TYPE_CONTACT or kind == PGS_CONSTRAINT_TYPE_JOINT_LIMIT
                    if unilateral and new_impulse < 0.0:
                        new_impulse = 0.0
                    if kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN:
                        # A box bounded by the spin coefficient times the normal load.
                        spin_load = impulses_out[world, row_parent[world, i]]
                        if patches != 0:
                            spin_load = _ring_load(
                                row_type, ring, impulses_in, impulses_out, world, row_parent[world, i], i, m, pair_load
                            )
                        spin_radius = wp.max(row_mu[world, i] * spin_load, 0.0)
                        new_impulse = wp.clamp(new_impulse, -spin_radius, spin_radius)
                impulses_out[world, i] = new_impulse
            else:
                parent = row_parent[world, i]
                sibling = i + 1
                load = impulses_out[world, parent]
                if patches != 0:
                    # patch_normal_load: a region's anchors share the load of all its normal rows.
                    load = _ring_load(row_type, ring, impulses_in, impulses_out, world, parent, i, m, pair_load)
                radius = wp.max(row_mu[world, i] * load, 0.0)
                if radius <= 0.0:
                    impulses_out[world, i] = 0.0
                    impulses_out[world, sibling] = 0.0
                else:
                    partial_sibling = float(0.0)
                    for k in range(lane, m, TILE_LANES):
                        impulse_k = impulses_in[world, k]
                        if k < i:
                            impulse_k = impulses_out[world, k]
                        partial_sibling += C[world, sibling, k] * impulse_k
                    w_sibling = rhs[world, sibling] + wp.tile_extract(wp.tile_sum(wp.tile(partial_sibling)), 0)
                    w_sibling += _early_rows(
                        patches,
                        skip_friction,
                        row_type,
                        row_parent,
                        ring,
                        C,
                        impulses_in,
                        impulses_out,
                        world,
                        sibling,
                        i,
                    )
                    residuals[world, sibling] = w_sibling
                    trial = _friction_pair(
                        denom,
                        C[world, i, sibling],
                        diag[world, sibling],
                        wp.vec2(residual, residuals[world, sibling]),
                        wp.vec2(impulses_in[world, i], impulses_in[world, sibling]),
                        radius,
                        omega,
                    )
                    a = trial[0]
                    b = trial[1]
                    magnitude = _guarded_sqrt(a * a + b * b)
                    if magnitude > radius:
                        scale = radius / magnitude
                        a *= scale
                        b *= scale
                    impulses_out[world, i] = a
                    impulses_out[world, sibling] = b


TILE_LANES = wp.constant(32)


@wp.func
def _guarded_sqrt(x: float):
    """wp.sqrt whose adjoint is zero where the root is zero."""
    return wp.sqrt(x)


@wp.func_grad(_guarded_sqrt)
def _adj_guarded_sqrt(x: float, adj_ret: float):
    root = wp.sqrt(x)
    if root > 0.0:
        wp.adjoint[x] += 0.5 / root * adj_ret


# Defined ahead of _friction_pair: its custom adjoint is built when it is declared.
_PAIR_ZERO = wp.constant(-1.0)
_PAIR_STICK = wp.constant(0.0)
_PAIR_STICK_SINGULAR = wp.constant(1.0)
_PAIR_SLIDE = wp.constant(2.0)
_PAIR_RETAINED = wp.constant(3.0)


@wp.func
def _pair_eigenbasis(a: float, c: float, d: float) -> wp.vec4:
    """Unit major axis and both eigenvalues of the normalized tangent block, as friction_pair_candidate forms them."""
    largest = 0.5 * (a + d + wp.sqrt((a - d) * (a - d) + 4.0 * c * c))
    smallest = float(0.0)
    if largest > 0.0:
        smallest = wp.max((a * d - c * c) / largest, 0.0)
    axis = wp.vec2(c, largest - a)
    if a >= d:
        axis = wp.vec2(largest - d, c)
    if wp.length(axis) > 0.0:
        axis = wp.normalize(axis)
    else:
        axis = wp.vec2(1.0, 0.0)
    return wp.vec4(axis[0], axis[1], largest, smallest)


@wp.func
def _friction_pair_solve(a: float, c: float, d: float, residual: wp.vec2, old: wp.vec2, radius: float) -> wp.vec4:
    """friction_pair_candidate's unrelaxed result with loops unrolled, as (x, alpha, mode) for the adjoint."""
    scale = wp.max(wp.max(a, d), 1.0e-20)
    a /= scale
    c /= scale
    d /= scale
    eigen = _pair_eigenbasis(a, c, d)
    axis = wp.vec2(eigen[0], eigen[1])
    largest = eigen[2]
    smallest = eigen[3]
    perpendicular = wp.vec2(-axis[1], axis[0])
    residual_rotated = wp.vec2(wp.dot(axis, residual), wp.dot(perpendicular, residual)) / scale
    result = old
    alpha = float(0.0)
    mode = float(_PAIR_STICK)
    if smallest <= 0.0:
        mode = _PAIR_STICK_SINGULAR
    sticking = bool(False)
    if largest > 0.0 and (smallest > 0.0 or residual_rotated[1] == 0.0):
        correction = (residual_rotated[0] / largest) * axis
        if smallest > 0.0:
            correction += (residual_rotated[1] / smallest) * perpendicular
        result = old - correction
        sticking = wp.length(result) <= radius
    if not sticking:
        mode = _PAIR_SLIDE
        old_norm = wp.length(old)
        residual_norm = wp.length(residual)
        cross_residual = residual[0] * old[1] - residual[1] * old[0]
        if (
            old_norm > 0.0
            and old_norm <= radius
            and radius - old_norm <= 2.0e-7 * radius
            and wp.dot(residual, old) <= 0.0
            and wp.abs(cross_residual) <= 2.0e-7 * old_norm * residual_norm
        ):
            mode = _PAIR_RETAINED
        old_rotated = wp.vec2(wp.dot(axis, old), wp.dot(perpendicular, old))
        b = wp.vec2(largest * old_rotated[0], smallest * old_rotated[1]) - residual_rotated
        solution = wp.vec2(0.0)
        lo = float(0.0)
        hi = wp.length(b) / radius
        if hi > 0.0:
            lo = wp.max(wp.max(hi - largest, wp.abs(b[1]) / radius - smallest), 0.0)
            shift = lo
            converged = bool(False)
            for _ in range(8):
                if not converged:
                    inv0 = 1.0 / (largest + shift)
                    inv1 = float(0.0)
                    if smallest + shift > 0.0:
                        inv1 = 1.0 / (smallest + shift)
                    trial = old_rotated - wp.vec2(
                        (residual_rotated[0] + shift * old_rotated[0]) * inv0,
                        (residual_rotated[1] + shift * old_rotated[1]) * inv1,
                    )
                    norm = wp.length(trial)
                    if wp.abs(norm - radius) <= 2.0e-7 * radius or (shift == 0.0 and norm <= radius):
                        solution = trial
                        alpha = shift
                        converged = True
                    else:
                        if norm > radius:
                            lo = shift
                        else:
                            hi = shift
                        slope = trial[0] * trial[0] * inv0 + trial[1] * trial[1] * inv1
                        candidate = shift
                        if slope > 0.0:
                            candidate = shift + (norm / radius - 1.0) * norm * norm / slope
                        shift = 0.5 * (lo + hi)
                        if candidate > lo and candidate < hi:
                            shift = candidate
            if not converged:
                for _ in range(24):
                    shift = 0.5 * (lo + hi)
                    trial = wp.vec2(b[0] / (largest + shift), b[1] / (smallest + shift))
                    if wp.length(trial) > radius:
                        lo = shift
                    else:
                        hi = shift
                solution = wp.vec2(b[0] / (largest + hi), b[1] / (smallest + hi))
                alpha = hi
        result = old + (solution[0] - old_rotated[0]) * axis + (solution[1] - old_rotated[1]) * perpendicular
    return wp.vec4(result[0], result[1], alpha * scale, mode)


@wp.func
def _friction_pair(
    a: float, c: float, d: float, residual: wp.vec2, old: wp.vec2, radius: float, omega: float
) -> wp.vec2:
    """friction_pair_candidate with no early exits, differentiated by the closed-form adjoint below."""
    if radius <= 0.0:
        return wp.vec2(0.0)
    solve = _friction_pair_solve(a, c, d, residual, old, radius)
    relaxed = old + omega * (wp.vec2(solve[0], solve[1]) - old)
    if solve[3] == _PAIR_RETAINED:
        return old
    return relaxed


@wp.func_grad(_friction_pair)
def _adj_friction_pair(
    a: float, c: float, d: float, residual: wp.vec2, old: wp.vec2, radius: float, omega: float, adj_ret: wp.vec2
):
    """Derivative of the pair map in the input basis, smooth where the tangent block is isotropic.

    Sticking differentiates old - K^+ r; sliding differentiates the computed root of (K + alpha I) x = K old - r,
    |x| = radius. A retained impulse substitutes the derivative of the solve it stands in for.
    """
    mode = float(_PAIR_ZERO)
    x = wp.vec2(0.0)
    alpha = float(0.0)
    if radius > 0.0:
        solve = _friction_pair_solve(a, c, d, residual, old, radius)
        x = wp.vec2(solve[0], solve[1])
        alpha = solve[2]
        mode = solve[3]
        wp.adjoint[old] += (1.0 - omega) * adj_ret
        wp.adjoint[omega] += wp.dot(adj_ret, x - old)
    adj_x = omega * adj_ret
    # Determinants of the normalized block, as in the forward, keep extreme scales finite.
    scale = wp.max(wp.max(a, d), 1.0e-20)
    a_n = a / scale
    c_n = c / scale
    d_n = d / scale
    if mode == _PAIR_STICK:
        wp.adjoint[old] += adj_x
        det = a_n * d_n - c_n * c_n
        if det > 0.0:
            inverse = wp.mat22(d_n, -c_n, -c_n, a_n) / (det * scale)
            y = inverse * adj_x
            z = inverse * residual
            wp.adjoint[residual] -= y
            wp.adjoint[a] += y[0] * z[0]
            wp.adjoint[d] += y[1] * z[1]
            wp.adjoint[c] += y[0] * z[1] + y[1] * z[0]
    elif mode == _PAIR_STICK_SINGULAR:
        # The forward applies G = u u^T / lambda on the major axis u; dG holds for rank-preserving dK.
        eigen = _pair_eigenbasis(a_n, c_n, d_n)
        u = wp.vec2(eigen[0], eigen[1])
        # Each factor is divided by lambda separately so the products stay in range at extreme scales.
        inv_lam = 1.0 / (eigen[2] * scale)
        u_h = wp.dot(u, adj_x) * inv_lam
        u_r = wp.dot(u, residual) * inv_lam
        h_perp = (adj_x - wp.dot(u, adj_x) * u) * inv_lam
        r_perp = (residual - wp.dot(u, residual) * u) * inv_lam
        wp.adjoint[old] += adj_x
        wp.adjoint[residual] -= u_h * u
        gamma = u_h * u_r * wp.outer(u, u) - u_r * wp.outer(h_perp, u) - u_h * wp.outer(u, r_perp)
        wp.adjoint[a] += gamma[0, 0]
        wp.adjoint[d] += gamma[1, 1]
        wp.adjoint[c] += gamma[0, 1] + gamma[1, 0]
    elif mode == _PAIR_SLIDE or mode == _PAIR_RETAINED:
        # [[M, x], [x^T, 0]] [p; q] = [adj_x; 0] with M = K + alpha I, normalized by its own scale.
        shift_scale = wp.max(scale, alpha)
        m00 = (a + alpha) / shift_scale
        m11 = (d + alpha) / shift_scale
        m01 = c / shift_scale
        adjugate = wp.mat22(m11, -m01, -m01, m00)
        det = m00 * m11 - m01 * m01
        u = adjugate * adj_x
        v = adjugate * x
        x_v = wp.dot(x, v)
        if det > 0.0 and x_v > 0.0:
            q = wp.dot(x, u) / x_v
            p = (u - q * v) / (det * shift_scale)
            w = old - x
            wp.adjoint[a] += p[0] * w[0]
            wp.adjoint[d] += p[1] * w[1]
            wp.adjoint[c] += p[0] * w[1] + p[1] * w[0]
            wp.adjoint[old] += wp.mat22(a, c, c, d) * p
            wp.adjoint[residual] -= p
            wp.adjoint[radius] += q * radius


@wp.func
def _coupled_first(
    patches: int, row_type: wp.array2d[int], row_parent: wp.array2d[int], ring: wp.array2d[int], world: int, i: int
):
    """Row ``i``'s coupled-patch mark when ``patches`` is 2: the partner's first tangent row on a lower anchor's first
    tangent row, -2 on an upper anchor's, else -1."""
    mark = int(-1)
    if patches == 2 and i > 0:
        if row_type[world, i] == PGS_CONSTRAINT_TYPE_FRICTION and row_parent[world, i] == i - 1:
            mark = ring[world, i]
    return mark


@wp.func
def _early_rows(
    patches: int,
    skip_friction: int,
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    ring: wp.array2d[int],
    C: wp.array3d[float],
    impulses_in: wp.array2d[float],
    impulses_out: wp.array2d[float],
    world: int,
    row: int,
    i: int,
):
    """Residual of ``row`` from upper-anchor rows after ``i`` that a coupled patch before ``i`` already wrote.

    A sweep that skips friction writes no upper-anchor rows early, so it reads none."""
    total = float(0.0)
    if patches == 2 and skip_friction == 0:
        for lower in range(i):
            upper = _coupled_first(patches, row_type, row_parent, ring, world, lower)
            if upper > i:
                total += C[world, row, upper] * (impulses_out[world, upper] - impulses_in[world, upper])
                total += C[world, row, upper + 1] * (impulses_out[world, upper + 1] - impulses_in[world, upper + 1])
    return total


@wp.func
def _coupled_block(C: wp.array3d[float], world: int, rows: wp.vec4i) -> wp.mat44:
    """The anchors' 4x4 operator from its upper triangle, as the solve forms it."""
    a00 = C[world, rows[0], rows[0]]
    a01 = C[world, rows[0], rows[1]]
    a02 = C[world, rows[0], rows[2]]
    a03 = C[world, rows[0], rows[3]]
    a11 = C[world, rows[1], rows[1]]
    a12 = C[world, rows[1], rows[2]]
    a13 = C[world, rows[1], rows[3]]
    a22 = C[world, rows[2], rows[2]]
    a23 = C[world, rows[2], rows[3]]
    a33 = C[world, rows[3], rows[3]]
    return wp.mat44(a00, a01, a02, a03, a01, a11, a12, a13, a02, a12, a22, a23, a03, a13, a23, a33)


# Defined ahead of _patch_ellipsoid: its custom adjoint is built when it is declared.
_ELLIPSOID_ZERO = wp.constant(0)
_ELLIPSOID_STICK = wp.constant(1)
_ELLIPSOID_SLIDE = wp.constant(2)


@wp.func
def _patch_ellipsoid_parts(A: wp.mat44, r: wp.vec4, x: wp.vec4, s1: float, s2: float, kappa: float, bound: float):
    """patch_ellipsoid_solve's unrelaxed root, its shift and mode, and the reduction it ran, for the adjoint."""
    if bound <= 0.0 or kappa <= 0.0:
        return wp.vec3(0.0), 0.0, _ELLIPSOID_ZERO, wp.vec2(1.0, 0.0), wp.identity(3, dtype=float), 1.0, wp.vec3(0.0)
    y, nu, slides, e, shifted, scale, y_old = patch_ellipsoid_root(A, r, x, s1, s2, kappa, bound)
    mode = _ELLIPSOID_STICK
    if slides:
        mode = _ELLIPSOID_SLIDE
    return y, nu, mode, e, shifted, scale, y_old


@wp.func
def _patch_ellipsoid(
    A: wp.mat44, r: wp.vec4, x: wp.vec4, s1: float, s2: float, kappa: float, bound: float, omega: float
) -> wp.vec4:
    """patch_ellipsoid_solve, differentiated by the closed-form adjoint below."""
    return patch_ellipsoid_solve(A, r, x, s1, s2, kappa, bound, omega)


@wp.func_grad(_patch_ellipsoid)
def _adj_patch_ellipsoid(
    A: wp.mat44,
    r: wp.vec4,
    x: wp.vec4,
    s1: float,
    s2: float,
    kappa: float,
    bound: float,
    omega: float,
    adj_ret: wp.vec4,
):
    """Derivative of the patch map with the shares and ``kappa`` held; the twist axis follows the operator.

    Sticking differentiates ``S^-1 c``; sliding the computed root of ``(S + nu I) y = c``, ``|y| = bound``, with
    ``S`` the scaled reduced operator and ``c = S y_old - r_y / scale``.
    """
    y, nu, mode, e, shifted, scale, y_old = _patch_ellipsoid_parts(A, r, x, s1, s2, kappa, bound)
    if mode != _ELLIPSOID_ZERO:
        q = 1.0 / kappa
        # out = M Q(e) y_out with y_out the relaxed root, projected on the ball.
        adj_y = wp.vec3(s1 * adj_ret[0] + s2 * adj_ret[2], s1 * adj_ret[1] + s2 * adj_ret[3], 0.0)
        adj_g = wp.vec2(adj_ret[2] - adj_ret[0], adj_ret[3] - adj_ret[1])
        adj_y[2] = q * wp.dot(e, adj_g)
        y_relaxed = y_old + omega * (y - y_old)
        y_out = y_relaxed
        relaxed_norm = wp.length(y_relaxed)
        if relaxed_norm > bound:
            y_out = y_relaxed * (bound / relaxed_norm)
        adj_e = (q * y_out[2]) * adj_g
        adj_relaxed = adj_y
        adj_bound = float(0.0)
        if relaxed_norm > bound:
            unit = y_relaxed / relaxed_norm
            adj_bound += wp.dot(unit, adj_y)
            adj_relaxed = (bound / relaxed_norm) * (adj_y - wp.dot(unit, adj_y) * unit)
        adj_old = (1.0 - omega) * adj_relaxed
        adj_root = omega * adj_relaxed
        # (S + nu I) p + y s = adj_root, y^T p = 0; s = 0 while sticking.
        K = shifted + nu * wp.identity(3, dtype=float)
        K_inv = wp.inverse(K)
        p = K_inv * adj_root
        if mode == _ELLIPSOID_SLIDE:
            v = K_inv * y
            y_v = wp.dot(y, v)
            if y_v > 0.0:
                s = wp.dot(y, p) / y_v
                p = p - s * v
                adj_bound += s * bound
        adj_c = p
        adj_shifted = -wp.outer(p, y) + wp.outer(adj_c, y_old)
        adj_old += wp.transpose(shifted) * adj_c
        # Rebuild the reduction's intermediates.
        M = wp.mat44(s1, 0.0, -1.0, 0.0, 0.0, s1, 0.0, -1.0, s2, 0.0, 1.0, 0.0, 0.0, s2, 0.0, 1.0)
        Az = wp.transpose(M) * A * M
        rz = wp.transpose(M) * r
        Q = wp.matrix(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, q * e[0], 0.0, 0.0, q * e[1], shape=(4, 3), dtype=float)
        Ay = wp.transpose(Q) * Az * Q
        ry = wp.transpose(Q) * rz
        adj_ry = -adj_c / scale
        adj_scale = wp.dot(adj_c, ry) / (scale * scale)
        adj_Ay = adj_shifted / scale
        adj_scale -= wp.ddot(adj_shifted, Ay) / (scale * scale)
        if scale == Ay[0, 0]:
            adj_Ay[0, 0] = adj_Ay[0, 0] + adj_scale
        elif scale == Ay[1, 1]:
            adj_Ay[1, 1] = adj_Ay[1, 1] + adj_scale
        elif scale == Ay[2, 2]:
            adj_Ay[2, 2] = adj_Ay[2, 2] + adj_scale
        adj_Az = Q * adj_Ay * wp.transpose(Q)
        adj_Q = Az * Q * wp.transpose(adj_Ay) + wp.transpose(Az) * Q * adj_Ay + wp.outer(rz, adj_ry)
        adj_rz = Q * adj_ry
        adj_e[0] = adj_e[0] + q * adj_Q[2, 2]
        adj_e[1] = adj_e[1] + q * adj_Q[3, 2]
        # y_old = (x0 + x2, x1 + x3, kappa e.g), g = s1 x_2 - s2 x_1 per tangent.
        g_old = wp.vec2(s1 * x[2] - s2 * x[0], s1 * x[3] - s2 * x[1])
        adj_e += (kappa * adj_old[2]) * g_old
        adj_gold = (kappa * adj_old[2]) * e
        adj_x = wp.vec4(
            adj_old[0] - s2 * adj_gold[0],
            adj_old[1] - s2 * adj_gold[1],
            adj_old[0] + s1 * adj_gold[0],
            adj_old[1] + s1 * adj_gold[1],
        )
        # The twist axis e is the top eigenvector of the couple's 2x2 block: de = e_perp (e_perp^T dG e) / gap.
        ga = Az[2, 2]
        gc = Az[2, 3]
        gd = Az[3, 3]
        gap = wp.sqrt((ga - gd) * (ga - gd) + 4.0 * gc * gc)
        if gap > 0.0:
            perp = wp.vec2(-e[1], e[0])
            h = wp.dot(adj_e, perp) / gap
            adj_Az[2, 2] = adj_Az[2, 2] + h * perp[0] * e[0]
            adj_Az[3, 3] = adj_Az[3, 3] + h * perp[1] * e[1]
            adj_Az[2, 3] = adj_Az[2, 3] + h * (perp[0] * e[1] + perp[1] * e[0])
        wp.adjoint[A] += M * adj_Az * wp.transpose(M)
        wp.adjoint[r] += M * adj_rz
        wp.adjoint[x] += adj_x
        wp.adjoint[bound] += adj_bound


@wp.kernel
def _write_torsion_rows(
    rows: wp.array2d[int],
    coefficients: wp.array2d[float],
    # outputs
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_phi: wp.array2d[float],
    row_target_velocity: wp.array2d[float],
    row_rebound_velocity: wp.array2d[float],
    row_max_depenetration: wp.array2d[float],
    torsion_radius: wp.array2d[float],
):
    """Row metadata of prepare_torsion_rows: no bias, no target, the group's coefficient and radius."""
    e = wp.tid()
    world = rows[e, 0]
    row = rows[e, 1]
    row_type[world, row] = PGS_CONSTRAINT_TYPE_TORSION
    row_parent[world, row] = rows[e, 2]
    row_mu[world, row] = coefficients[e, 0]
    row_phi[world, row] = 0.0
    row_target_velocity[world, row] = 0.0
    row_rebound_velocity[world, row] = 0.0
    row_max_depenetration[world, row] = 0.0
    torsion_radius[world, row] = coefficients[e, 1]


@wp.kernel(enable_backward=False)
def _torsion_row_bases(
    forward_count: wp.array[int],
    forward_row_type: wp.array2d[int],
    max_rows: int,
    # outputs
    bases: wp.array2d[int],
    row_count: wp.array[int],
    slot_counter: wp.array[int],
    flags: wp.array[int],
    dropped: wp.array[int],
):
    """Per world: the default step's first spin row and this layout's, and the spin rows appended after the others.

    The default step appends its spin rows after every other dense row; a world where they are not last, or do
    not fit, sets FORWARD_LAYOUT.
    """
    world = wp.tid()
    count = forward_count[world]
    first = count
    for row in range(count):
        if forward_row_type[world, row] == PGS_CONSTRAINT_TYPE_TORSION:
            first = row
            break
    for row in range(first, count):
        if forward_row_type[world, row] != PGS_CONSTRAINT_TYPE_TORSION:
            flags[world] = flags[world] | _FORWARD_LAYOUT
    base = row_count[world]
    bases[world, 0] = first
    bases[world, 1] = base
    spin = count - first
    if base + spin > max_rows:
        flags[world] = flags[world] | _FORWARD_LAYOUT
        dropped[world] = dropped[world] + base + spin - max_rows
        spin = wp.max(max_rows - base, 0)
    row_count[world] = base + spin
    slot_counter[world] = wp.max(slot_counter[world], base + spin)


@wp.kernel(enable_backward=False)
def _gather_torsion_groups(
    contact_count: wp.array[int],
    contact_world: wp.array[int],
    contact_slot: wp.array[int],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    forward_path: wp.array[int],
    forward_slot: wp.array[int],
    forward_torsion_group: wp.array2d[int],
    forward_row_type: wp.array2d[int],
    forward_row_parent: wp.array2d[int],
    forward_row_mu: wp.array2d[float],
    forward_target: wp.array2d[float],
    forward_radius: wp.array2d[float],
    bases: wp.array2d[int],
    max_rows: int,
    # outputs
    torsion_group: wp.array2d[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_phi: wp.array2d[float],
    row_target_velocity: wp.array2d[float],
    row_rebound_velocity: wp.array2d[float],
    row_max_depenetration: wp.array2d[float],
    torsion_radius: wp.array2d[float],
    entries: wp.array2d[int],
    normals: wp.array[wp.vec3],
):
    """Map each contact's default-step spin row to this layout; the group's lead writes the row and its entry."""
    c = wp.tid()
    entries[c, 1] = -1
    if c >= contact_count[0] or forward_path[c] != 0:
        return
    slot = contact_slot[c]
    source = forward_slot[c]
    if slot < 0 or source < 0:
        return
    world = contact_world[c]
    forward_spin = forward_torsion_group[world, source]
    if forward_spin < 0 or forward_row_type[world, forward_spin] != PGS_CONSTRAINT_TYPE_TORSION:
        return
    row = bases[world, 1] + forward_spin - bases[world, 0]
    if forward_spin < bases[world, 0] or row >= max_rows:
        return
    torsion_group[world, slot] = row
    if forward_row_parent[world, forward_spin] != source:
        return
    row_type[world, row] = PGS_CONSTRAINT_TYPE_TORSION
    row_parent[world, row] = slot
    row_mu[world, row] = forward_row_mu[world, forward_spin]
    row_phi[world, row] = 0.0
    row_target_velocity[world, row] = forward_target[world, forward_spin]
    row_rebound_velocity[world, row] = 0.0
    row_max_depenetration[world, row] = 0.0
    torsion_radius[world, row] = forward_radius[world, forward_spin]
    body_a = int(-1)
    body_b = int(-1)
    if shape0[c] >= 0:
        body_a = shape_body[shape0[c]]
    if shape1[c] >= 0:
        body_b = shape_body[shape1[c]]
    entries[c, 0] = world
    entries[c, 1] = row
    entries[c, 2] = slot
    entries[c, 3] = body_a
    entries[c, 4] = body_b
    normals[c] = -contact_normal[c]


@wp.kernel
def _torsion_jacobian(
    rows: wp.array2d[int],
    normals: wp.array[wp.vec3],
    target_size: int,
    body_to_articulation: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    art_group_idx: wp.array[int],
    articulation_dof_start: wp.array[int],
    body_dof_chain: wp.array2d[int],
    joint_S_s: wp.array[wp.spatial_vector],
    # outputs
    J_group: wp.array3d[float],
):
    """Spin-row Jacobian of prepare_torsion_rows: the lead normal's angular projection of each chain DOF."""
    e, dof = wp.tid()
    row = rows[e, 1]
    if row < 0:
        return
    body_a = rows[e, 3]
    body_b = rows[e, 4]
    normal = normals[e]
    art_a = int(-1)
    art_b = int(-1)
    if body_a >= 0:
        art_a = body_to_articulation[body_a]
    if body_b >= 0:
        art_b = body_to_articulation[body_b]
    a_matches = art_a >= 0 and articulation_response_dof_count[art_a] == target_size
    b_matches = art_b >= 0 and articulation_response_dof_count[art_b] == target_size
    if a_matches:
        value = float(0.0)
        if body_dof_chain[body_a, dof] != 0:
            S = joint_S_s[articulation_dof_start[art_a] + dof]
            value += wp.dot(normal, wp.vec3(S[3], S[4], S[5]))
        if b_matches and art_b == art_a and body_dof_chain[body_b, dof] != 0:
            S = joint_S_s[articulation_dof_start[art_b] + dof]
            value -= wp.dot(normal, wp.vec3(S[3], S[4], S[5]))
        J_group[art_group_idx[art_a], row, dof] = value
    if b_matches and art_b != art_a:
        value = float(0.0)
        if body_dof_chain[body_b, dof] != 0:
            S = joint_S_s[articulation_dof_start[art_b] + dof]
            value -= wp.dot(normal, wp.vec3(S[3], S[4], S[5]))
        J_group[art_group_idx[art_b], row, dof] = value


@wp.func
def _has_tangent_pair(row_type: wp.array2d[int], row_parent: wp.array2d[int], world: int, n: int, m: int):
    """Whether normal row n is followed by its own sliding pair."""
    return (
        n + 2 < m
        and row_type[world, n + 1] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_parent[world, n + 1] == n
        and row_type[world, n + 2] == PGS_CONSTRAINT_TYPE_FRICTION
        and row_parent[world, n + 2] == n
    )


@wp.kernel
def _dense_torsion_sweep(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    torsion_group: wp.array2d[int],
    torsion_radius: wp.array2d[float],
    row_mu: wp.array2d[float],
    diag: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    omega: float,
    skip_friction: int,
    impulses_in: wp.array2d[float],
    # outputs
    load: wp.array2d[float],
    sliding: wp.array2d[float],
    scale: wp.array2d[float],
    scaled_sliding: wp.array2d[float],
    residuals: wp.array2d[float],
    impulses_out: wp.array2d[float],
):
    """torque_sweep_source's spin rows, after the contact rows of the same sweep.

    Each spin row shares its group's Coulomb budget with the members' sliding pairs, rescales those pairs when
    they exceed it, and projects its impulse onto what is left. Loop sums are stored and read back, as in
    _dense_pgs_sweep, and every output element is written once.
    """
    world = wp.tid()
    m = row_count[world]
    for i in range(m):
        kind = row_type[world, i]
        member_pair = int(0)
        if kind == PGS_CONSTRAINT_TYPE_FRICTION:
            parent = row_parent[world, i]
            if torsion_group[world, parent] >= 0 and _has_tangent_pair(row_type, row_parent, world, parent, m):
                member_pair = 1
        if kind != PGS_CONSTRAINT_TYPE_TORSION and member_pair == 0:
            impulses_out[world, i] = impulses_in[world, i]
    for spin in range(m):
        if row_type[world, spin] == PGS_CONSTRAINT_TYPE_TORSION:
            load_sum = float(0.0)
            sliding_sum = float(0.0)
            for n in range(m):
                if row_type[world, n] == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, n] == spin:
                    load_sum += wp.max(impulses_in[world, n], 0.0)
                    if _has_tangent_pair(row_type, row_parent, world, n, m):
                        a = impulses_in[world, n + 1]
                        b = impulses_in[world, n + 2]
                        sliding_sum += _guarded_sqrt(a * a + b * b)
            load[world, spin] = load_sum
            sliding[world, spin] = sliding_sum
            budget = wp.max(row_mu[world, spin], 0.0) * load[world, spin]
            factor = float(1.0)
            if sliding[world, spin] > budget:
                factor = budget / sliding[world, spin]
            scale[world, spin] = factor
            rescaled_sum = float(0.0)
            for n2 in range(m):
                if row_type[world, n2] == PGS_CONSTRAINT_TYPE_CONTACT and torsion_group[world, n2] == spin:
                    if _has_tangent_pair(row_type, row_parent, world, n2, m):
                        t1 = impulses_in[world, n2 + 1] * scale[world, spin]
                        t2 = impulses_in[world, n2 + 2] * scale[world, spin]
                        impulses_out[world, n2 + 1] = t1
                        impulses_out[world, n2 + 2] = t2
                        rescaled_sum += _guarded_sqrt(t1 * t1 + t2 * t2)
            scaled_sliding[world, spin] = rescaled_sum
            used = sliding[world, spin]
            if sliding[world, spin] > budget:
                used = scaled_sliding[world, spin]
            bound = torsion_radius[world, spin] * wp.max(budget - used, 0.0)
            if skip_friction != 0:
                bound = 0.0
            w = rhs[world, spin]
            for j in range(m):
                impulse = impulses_in[world, j]
                kind_j = row_type[world, j]
                if kind_j == PGS_CONSTRAINT_TYPE_TORSION and j < spin:
                    impulse = impulses_out[world, j]
                elif kind_j == PGS_CONSTRAINT_TYPE_FRICTION:
                    parent_j = row_parent[world, j]
                    group = torsion_group[world, parent_j]
                    if group >= 0 and group <= spin and _has_tangent_pair(row_type, row_parent, world, parent_j, m):
                        impulse = impulses_in[world, j] * scale[world, group]
                w += C[world, spin, j] * impulse
            residuals[world, spin] = w
            residual = residuals[world, spin]
            trial = float(0.0)
            if diag[world, spin] > 0.0:
                trial = impulses_in[world, spin] - omega * residual / diag[world, spin]
            impulses_out[world, spin] = wp.clamp(trial, -bound, bound)


@wp.kernel
def _append_free_body_rows(
    contact_count: wp.array[int],
    contact_world: wp.array[int],
    dense_row_count: wp.array[int],
    max_rows: int,
    slots_needed: wp.array[int],
    # in/out
    contact_path: wp.array[int],
    contact_slot: wp.array[int],
    # outputs
    dense_dropped_rows: wp.array[int],
    first_rejected: wp.array[int],
):
    """Move matrix-free contact rows behind their world's articulated rows; rows past the capacity are dropped."""
    c = wp.tid()
    if c >= contact_count[0] or contact_path[c] != 1:
        return
    world = contact_world[c]
    slot = contact_slot[c]
    if slot < 0:
        return
    slot += dense_row_count[world]
    if slot + slots_needed[c] > max_rows:
        wp.atomic_min(first_rejected, world, slot)
        wp.atomic_add(dense_dropped_rows, world, slots_needed[c])
        contact_slot[c] = -1
        contact_path[c] = -1
        return
    # The rows keep path 1, so the torsion grouping still sees free-body contacts as matrix-free.
    contact_slot[c] = slot


@wp.kernel
def _finalize_appended_rows(
    mf_row_count: wp.array[int],
    first_rejected: wp.array[int],
    max_rows: int,
    # in/out
    row_count: wp.array[int],
):
    """The world's row count after its free-body rows, truncated at the first dropped one."""
    world = wp.tid()
    count = wp.min(row_count[world] + mf_row_count[world], first_rejected[world])
    row_count[world] = wp.min(count, max_rows)


@wp.kernel
def _reserve_joint_limit_rows(
    articulation_dof_start: wp.array[int],
    art_to_world: wp.array[int],
    group_to_art: wp.array[int],
    limit_q_index: wp.array[int],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    joint_q: wp.array[float],
    activation_gap: wp.array[float],
    joint_qd: wp.array[float],
    activation_speed_scale: float,
    dt: float,
    max_constraints: int,
    n_dofs: int,
    row_slot_mode: int,
    # outputs
    world_slot_counter: wp.array[int],
    J_group: wp.array3d[float],
    world_row_type: wp.array2d[int],
    world_row_parent: wp.array2d[int],
    world_row_mu: wp.array2d[float],
    world_phi: wp.array2d[float],
    world_target_velocity: wp.array2d[float],
    limit_coordinate: wp.array2d[int],
    limit_dof: wp.array2d[int],
    element_row_cursor: wp.array[int],
):
    """build_joint_limit_rows, also recording each row's coordinate and side for _joint_limit_gap."""
    group_idx = wp.tid()
    art = group_to_art[group_idx]
    world = art_to_world[art]
    dof_start = articulation_dof_start[art]
    for local_dof in range(n_dofs):
        dof = dof_start + local_dof
        q_index = limit_q_index[dof]
        if q_index < 0:
            continue
        q = joint_q[q_index]
        gap = joint_limit_effective_gap(activation_gap[dof], activation_speed_scale, dt, joint_qd[dof])
        for side in range(2):
            bound = joint_limit_lower[dof]
            active = wp.abs(bound) < MAXVAL and q <= bound + gap
            sign = 1.0
            if side == 1:
                bound = joint_limit_upper[dof]
                active = wp.abs(bound) < MAXVAL and q >= bound - gap
                sign = -1.0
            if not active:
                continue
            slot = reserve_world_rows(row_slot_mode, world_slot_counter, world, 1, element_row_cursor, art)
            if row_slot_mode == ROW_SLOTS_COUNT or slot >= max_constraints:
                continue
            J_group[group_idx, slot, local_dof] = sign
            world_row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_LIMIT
            world_row_parent[world, slot] = -1
            world_row_mu[world, slot] = 0.0
            world_phi[world, slot] = 0.0
            world_target_velocity[world, slot] = 0.0
            limit_coordinate[world, slot] = q_index
            limit_dof[world, slot] = 2 * dof + side


@wp.kernel
def _clear_drive_row_bias(row_count: wp.array[int], row_type: wp.array2d[int], rhs: wp.array2d[float]):
    """Zero the drive rows' right-hand side before ``J v_hat`` is added."""
    world, slot = wp.tid()
    if slot < row_count[world] and row_type[world, slot] == PGS_CONSTRAINT_TYPE_JOINT_TARGET:
        rhs[world, slot] = 0.0


@wp.kernel
def _joint_limit_gap(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    limit_coordinate: wp.array2d[int],
    limit_dof: wp.array2d[int],
    joint_q: wp.array[float],
    joint_limit_lower: wp.array[float],
    joint_limit_upper: wp.array[float],
    # outputs
    row_phi: wp.array2d[float],
):
    """The joint-limit rows' signed distance to their limit, from the step's start configuration."""
    world, slot = wp.tid()
    if slot >= row_count[world] or row_type[world, slot] != PGS_CONSTRAINT_TYPE_JOINT_LIMIT:
        return
    coordinate = limit_coordinate[world, slot]
    dof = limit_dof[world, slot] // 2
    if limit_dof[world, slot] % 2 == 0:
        row_phi[world, slot] = joint_q[coordinate] - joint_limit_lower[dof]
    else:
        row_phi[world, slot] = joint_limit_upper[dof] - joint_q[coordinate]


@wp.kernel
def _dense_velocity_limit_sweep(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    diag: wp.array2d[float],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    releasable: int,
    impulses_in: wp.array2d[float],
    # outputs
    residuals: wp.array2d[float],
    impulses_out: wp.array2d[float],
):
    """dense_velocity_limit_phase: each violated side applies its overshoot correction, unrelaxed.

    The default stores only the latest correction; the step's impulse is their sum, which is what this keeps.
    With ``releasable`` each row is projected onto ``lambda >= 0`` instead, as ``velocity_limit_mode="releasable"``.
    """
    world = wp.tid()
    m = row_count[world]
    for i in range(m):
        if row_type[world, i] != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            impulses_out[world, i] = impulses_in[world, i]
    for row in range(m):
        if row_type[world, row] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            w = rhs[world, row]
            for j in range(m):
                impulse = impulses_in[world, j]
                if j < row and row_type[world, j] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
                    impulse = impulses_out[world, j]
                w += C[world, row, j] * impulse
            residuals[world, row] = w
            residual = residuals[world, row]
            impulse_out = impulses_in[world, row]
            if diag[world, row] > 0.0:
                if releasable != 0:
                    impulse_out = wp.max(impulses_in[world, row] - residual / diag[world, row], 0.0)
                elif residual < 0.0:
                    impulse_out = impulses_in[world, row] - residual / diag[world, row]
            impulses_out[world, row] = impulse_out


@wp.kernel(enable_backward=False)
def _limiting_velocity_limit_dof(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_velocity_limit: wp.array[float],
    body_flags: wp.array[wp.int32],
    joint_qd: wp.array[float],
    # outputs
    limiting_dof: wp.array[int],
):
    """The DOF that sets prescale_joint_velocity_limits' ratio for each articulation, or -1 when none is limited."""
    art = wp.tid()
    smallest = float(1.0)
    limiting = int(-1)
    for j in range(articulation_start[art], articulation_joint_end[art]):
        jtype = joint_type[j]
        if (body_flags[joint_child[j]] & BodyFlags.KINEMATIC) == 0 and (
            jtype == JointType.PRISMATIC or jtype == JointType.REVOLUTE or jtype == JointType.D6
        ):
            for axis in range(joint_dof_dim[j, 0] + joint_dof_dim[j, 1]):
                dof = joint_qd_start[j] + axis
                limit = joint_velocity_limit[dof]
                qd_abs = wp.abs(joint_qd[dof])
                if limit > 0.0 and wp.isfinite(limit) and qd_abs > 0.0 and limit / qd_abs < smallest:
                    smallest = limit / qd_abs
                    limiting = dof
    limiting_dof[art] = limiting


@wp.kernel
def _prescale_joint_velocity_limits(
    articulation_start: wp.array[int],
    articulation_joint_end: wp.array[int],
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_velocity_limit: wp.array[float],
    body_flags: wp.array[wp.int32],
    limiting_dof: wp.array[int],
    joint_qd: wp.array[float],
    # outputs
    ratio_out: wp.array[float],
    joint_qd_out: wp.array[float],
):
    """prescale_joint_velocity_limits into a separate output, with the ratio stored before it is applied.

    The ratio is formed from the limiting DOF alone: a minimum carried through a loop would credit its adjoint to
    the last DOF the loop visited.
    """
    art = wp.tid()
    ratio = float(1.0)
    dof = limiting_dof[art]
    if dof >= 0:
        ratio = joint_velocity_limit[dof] / wp.abs(joint_qd[dof])
    ratio_out[art] = ratio
    for j in range(articulation_start[art], articulation_start[art + 1]):
        jtype = joint_type[j]
        # A loop-closing joint in the range keeps its velocity, as the tree joints alone are prescaled.
        scaled = (
            j < articulation_joint_end[art]
            and (body_flags[joint_child[j]] & BodyFlags.KINEMATIC) == 0
            and (jtype == JointType.PRISMATIC or jtype == JointType.REVOLUTE or jtype == JointType.D6)
        )
        for dof2 in range(joint_qd_start[j], joint_qd_start[j + 1]):
            value = joint_qd[dof2]
            if scaled and ratio < 1.0:
                value = joint_qd[dof2] * ratio
            joint_qd_out[dof2] = value


@wp.func
def _is_friction_row(kind: int):
    """Sliding, rolling and spin rows, which sweeps before the friction start iteration leave at zero."""
    return (
        kind == PGS_CONSTRAINT_TYPE_FRICTION
        or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
        or kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN
    )


@wp.func
def _is_pair_row(kind: int):
    """The sliding and rolling pairs, each solved as one disk block at its first row."""
    return kind == PGS_CONSTRAINT_TYPE_FRICTION or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING


@wp.func
def _pair_first_row(kind: int, parent: int):
    if kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING:
        return parent + 3
    return parent + 1


class _PoseView:
    """A state stand-in that carries only body poses, for the patch builder and history."""

    def __init__(self, body_q: wp.array):
        self.body_q = body_q


@wp.kernel
def _copy_transforms(source: wp.array[wp.transform], target: wp.array[wp.transform]):
    i = wp.tid()
    target[i] = source[i]


@wp.kernel
def _patch_local_points(
    contact_count: wp.array[int],
    shape0: wp.array[int],
    shape1: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    point_a: wp.array[wp.vec3],
    point_b: wp.array[wp.vec3],
    # outputs
    local_a: wp.array[wp.vec3],
    local_b: wp.array[wp.vec3],
):
    """Each anchor's point in the frame of the contact's body on that side; world points for the ground."""
    c = wp.tid()
    if c >= contact_count[0]:
        return
    a = point_a[c]
    b = point_b[c]
    if shape0[c] >= 0 and shape_body[shape0[c]] >= 0:
        a = wp.transform_point(wp.transform_inverse(body_q[shape_body[shape0[c]]]), a)
    if shape1[c] >= 0 and shape_body[shape1[c]] >= 0:
        b = wp.transform_point(wp.transform_inverse(body_q[shape_body[shape1[c]]]), b)
    local_a[c] = a
    local_b[c] = b


@wp.func
def _patch_point(
    body_q: wp.array[wp.transform], body_q0: wp.array[wp.transform], body: int, point: wp.vec3, local: wp.vec3
):
    """The anchor's world point: the built value, moving with the body for the derivative."""
    result = point
    if body >= 0:
        result = point + (wp.transform_point(body_q[body], local) - wp.transform_point(body_q0[body], local))
    return result


@wp.func
def _pose_motion_smooth(q: wp.array[wp.transform], previous_q: wp.array[wp.transform], body: int, point: wp.vec3):
    """friction_patches._pose_motion without its unchanged-pose shortcut, so the derivative exists at rest."""
    motion = wp.vec3(0.0)
    if body >= 0:
        current = q[body]
        previous = previous_q[body]
        x0 = wp.transform_get_translation(previous)
        x1 = wp.transform_get_translation(current)
        rotation = wp.transform_get_rotation(current) * wp.quat_inverse(wp.transform_get_rotation(previous))
        if rotation[3] < 0.0:
            rotation = -rotation
        vector = wp.vec3(rotation[0], rotation[1], rotation[2])
        sine = wp.length(vector)
        angular = 2.0 * vector
        translation = x1 - x0
        linear = translation
        if sine > 1.0e-6:
            half_angle = wp.atan2(sine, rotation[3])
            axis = vector / sine
            angular = (2.0 * half_angle) * axis
            scale = half_angle * rotation[3] / sine
            linear = scale * translation + (1.0 - scale) * wp.dot(axis, translation) * axis
        motion = linear + wp.cross(angular, point - 0.5 * (x0 + x1))
    return motion


@wp.func
def _carry_map(
    q: wp.array[wp.transform], previous_q: wp.array[wp.transform], body: int, old_normal: wp.vec3, normal: wp.vec3
) -> wp.mat33:
    """_carried_displacement as a matrix on the previous step's world displacement: body-a rotation, then transport."""
    rotation = wp.identity(n=3, dtype=float)
    transported = old_normal
    if body >= 0:
        current = wp.quat_to_matrix(wp.transform_get_rotation(q[body]))
        rotation = current * wp.transpose(wp.quat_to_matrix(wp.transform_get_rotation(previous_q[body])))
        transported = current * old_normal
    cosine = wp.dot(transported, normal)
    if cosine > 0.0:
        skew = wp.skew(wp.cross(transported, normal))
        rotation = (wp.identity(n=3, dtype=float) + skew + skew * skew / (1.0 + cosine)) * rotation
    return rotation


@wp.kernel(enable_backward=False)
def _copy_kept_patch_history(
    normal: wp.array[wp.vec3],
    anchor_a: wp.array[wp.vec3],
    anchor_b: wp.array[wp.vec3],
    previous_q: wp.array[wp.transform],
    # outputs
    kept_normal: wp.array[wp.vec3],
    kept_anchor_a: wp.array[wp.vec3],
    kept_anchor_b: wp.array[wp.vec3],
    kept_q: wp.array[wp.transform],
):
    i = wp.tid()
    if i < previous_q.shape[0]:
        kept_q[i] = previous_q[i]
    if i < normal.shape[0]:
        kept_normal[i] = normal[i]
        kept_anchor_a[i] = anchor_a[i]
        kept_anchor_b[i] = anchor_b[i]


@wp.kernel(enable_backward=False)
def _patch_history_coefficients(
    contact_count: wp.array[int],
    frame: _PatchFrame,
    prev: _PatchFrame,
    location: wp.array[wp.vec3],
    q: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    # outputs
    source: wp.array[int],
    partner: wp.array[int],
    carry: wp.array[wp.mat33],
    carry_partner: wp.array[wp.mat33],
    normal: wp.array[wp.vec3],
    bodies: wp.array[wp.vec3i],
):
    """Per anchor, the build's carried displacement as a linear map of the previous anchors' displacements.

    The maps hold the build's poses and normals fixed; they include the two-anchor interpolation and the projection.
    """
    c = wp.tid()
    source[c] = -1
    partner[c] = -1
    if c >= wp.min(contact_count[0], frame.source.shape[0]):
        return
    p = frame.source[c]
    if p < 0:
        return
    a = frame.body_a[c]
    b = frame.body_b[c]
    n = frame.normal[c]
    carried = _carry_map(q, previous_q, a, prev.normal[p], n)
    carried_partner = wp.mat33(0.0)
    other = frame.partner[c]
    if other >= 0:
        other_map = _carry_map(q, previous_q, a, prev.normal[other], n)
        old_center = 0.5 * (_world_point(q, a, prev.anchor_a[p]) + _world_point(q, b, prev.anchor_b[p]))
        other_center = 0.5 * (_world_point(q, a, prev.anchor_a[other]) + _world_point(q, b, prev.anchor_b[other]))
        span = other_center - old_center
        span -= n * wp.dot(span, n)
        # error = (e_c + e_p) / 2 + spin cross(n, x - mid), spin = (e_p - e_c) . cross(n, span) / |span|^2.
        lever = wp.cross(n, location[c] - 0.5 * (old_center + other_center))
        spin = wp.outer(lever, wp.cross(n, span) / wp.length_sq(span))
        carried_partner = (0.5 * wp.identity(n=3, dtype=float) + spin) * other_map
        carried = (0.5 * wp.identity(n=3, dtype=float) - spin) * carried
    projection = wp.identity(n=3, dtype=float) - wp.outer(n, n)
    source[c] = p
    partner[c] = other
    carry[c] = projection * carried
    carry_partner[c] = projection * carried_partner
    normal[c] = n
    bodies[c] = wp.vec3i(a, b, frame.flipped[c])


@wp.kernel
def _patch_history_delta(
    contact_count: wp.array[int],
    source: wp.array[int],
    partner: wp.array[int],
    carry: wp.array[wp.mat33],
    carry_partner: wp.array[wp.mat33],
    normal: wp.array[wp.vec3],
    bodies: wp.array[wp.vec3i],
    location: wp.array[wp.vec3],
    body_q: wp.array[wp.transform],
    body_q_value: wp.array[wp.transform],
    previous_q: wp.array[wp.transform],
    previous_q_value: wp.array[wp.transform],
    previous_delta: wp.array[wp.vec3],
    # outputs
    delta: wp.array[wp.vec3],
    delta_row: wp.array[wp.vec3],
):
    """Each anchor's carried displacement as a zero value with its derivative in this and the previous step's poses.

    ``body_q_value`` and ``previous_q_value`` are bitwise copies, so the motion difference is exactly zero.
    """
    c = wp.tid()
    if c >= contact_count[0] or source[c] < 0:
        return
    error = carry[c] * previous_delta[source[c]]
    if partner[c] >= 0:
        error += carry_partner[c] * previous_delta[partner[c]]
    ids = bodies[c]
    point = location[c]
    motion = _pose_motion_smooth(body_q, previous_q, ids[0], point) - _pose_motion_smooth(
        body_q, previous_q, ids[1], point
    )
    motion -= _pose_motion_smooth(body_q_value, previous_q_value, ids[0], point) - _pose_motion_smooth(
        body_q_value, previous_q_value, ids[1], point
    )
    n = normal[c]
    error += motion - n * wp.dot(motion, n)
    delta[c] = error
    if ids[2] != 0:
        error = -error
    delta_row[c] = error


@wp.kernel
def _patch_rings(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    # outputs
    ring: wp.array2d[int],
):
    """Label each normal row with the lowest row of its region's ring; a point contact is its own region."""
    world = wp.tid()
    m = row_count[world]
    for s in range(m):
        if row_type[world, s] == PGS_CONSTRAINT_TYPE_CONTACT:
            label = s
            row = row_parent[world, s]
            steps = int(0)
            while row >= 0 and row != s and steps < m:
                label = wp.min(label, row)
                row = row_parent[world, row]
                steps += 1
            ring[world, s] = label


@wp.kernel(enable_backward=False)
def _ellipsoid_partners(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    # outputs
    partner: wp.array2d[int],
    ring: wp.array2d[int],
):
    """Mark each coupled patch's lower anchor with its partner's first tangent row (coupled_patch_partner).

    The dense sweeps read the marks from the ring's friction rows, which carry no region label.
    """
    world = wp.tid()
    m = row_count[world]
    for i in range(m):
        partner[world, i] = -1
        if row_type[world, i] != PGS_CONSTRAINT_TYPE_CONTACT:
            ring[world, i] = -1
    for n in range(m):
        if row_type[world, n] == PGS_CONSTRAINT_TYPE_CONTACT and n + 2 < m:
            other = coupled_patch_partner(row_parent, row_mu, world, n)
            if other > n and other + 2 < m:
                partner[world, n + 1] = other + 1
                partner[world, other + 1] = -2
                ring[world, n + 1] = other + 1
                ring[world, other + 1] = -2


@wp.func
def _ring_load(
    row_type: wp.array2d[int],
    ring: wp.array2d[int],
    impulses_in: wp.array2d[float],
    impulses_out: wp.array2d[float],
    world: int,
    parent: int,
    row: int,
    m: int,
    pair_load: wp.array2d[float],
):
    """patch_normal_load from the sweep's current impulses, stored and read back for the reverse pass."""
    label = ring[world, parent]
    total = float(0.0)
    for normal in range(m):
        if row_type[world, normal] == PGS_CONSTRAINT_TYPE_CONTACT and ring[world, normal] == label:
            impulse = impulses_in[world, normal]
            if normal < row:
                impulse = impulses_out[world, normal]
            total += impulse
    pair_load[world, row] = total
    return pair_load[world, row]


@wp.kernel
def _rigid_velocity_limit_rows(
    free_rigid_body_indices: wp.array[int],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    art_group_idx: wp.array[int],
    free_root_anchor: wp.array[wp.quat],
    rigid_body_max_linear_velocity: wp.array[float],
    rigid_body_max_angular_velocity: wp.array[float],
    slots: wp.array[int],
    signs: wp.array[float],
    # outputs
    J_group: wp.array3d[float],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    row_mu: wp.array2d[float],
    row_phi: wp.array2d[float],
    row_target_velocity: wp.array2d[float],
):
    """populate_rigid_velocity_limit_rows as rows on the free root's DOFs: each bounds one world-axis speed."""
    candidate = wp.tid()
    body = free_rigid_body_indices[candidate]
    art = body_to_articulation[body]
    if art < 0:
        return
    world = art_to_world[art]
    group = art_group_idx[art]
    for axis in range(6):
        limit = rigid_body_max_linear_velocity[body]
        if axis >= 3:
            limit = rigid_body_max_angular_velocity[body]
        for side in range(2):
            index = 12 * candidate + 2 * axis + side
            slot = slots[index]
            if slot >= 0:
                sign = signs[index]
                block = 3 * (axis // 3)
                for dof in range(6):
                    J_group[group, slot, dof] = 0.0
                # The DOFs hold the anchor-frame velocity; the limit bounds a world-frame component.
                for k in range(3):
                    unit = wp.vec3(float(k == 0), float(k == 1), float(k == 2))
                    J_group[group, slot, block + k] = sign * _anchor_to_world(free_root_anchor[art], unit)[axis % 3]
                row_type[world, slot] = PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
                row_parent[world, slot] = -1
                row_mu[world, slot] = 0.0
                row_phi[world, slot] = 0.0
                row_target_velocity[world, slot] = -limit


@wp.kernel(enable_backward=False)
def _band_contact_candidates(
    contact_count: wp.array[int],
    point0: wp.array[wp.vec3],
    point1: wp.array[wp.vec3],
    contact_normal: wp.array[wp.vec3],
    shape0: wp.array[int],
    shape1: wp.array[int],
    margin0: wp.array[float],
    margin1: wp.array[float],
    contact_path: wp.array[int],
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    body_to_articulation: wp.array[int],
    art_to_world: wp.array[int],
    articulation_response_dof_count: wp.array[int],
    body_flags: wp.array[wp.int32],
    body_has_response_dofs: wp.array[int],
    gate: float,
    band: float,
    # outputs
    band_world: wp.array[int],
    band_slot: wp.array[int],
    band_art_a: wp.array[int],
    band_art_b: wp.array[int],
    band_path: wp.array[int],
    band_slots_needed: wp.array[int],
):
    """Solve world of each contact with a gap in ``(gate, band]`` that the forward left without rows, else -1."""
    c = wp.tid()
    band_world[c] = -1
    band_slot[c] = -1
    band_path[c] = -1
    band_slots_needed[c] = 0
    if c >= wp.min(contact_count[0], point0.shape[0]) or contact_path[c] >= 0:
        return
    body_a = int(-1)
    body_b = int(-1)
    if shape0[c] >= 0:
        body_a = shape_body[shape0[c]]
    if shape1[c] >= 0:
        body_b = shape_body[shape1[c]]
    art_a = int(-1)
    art_b = int(-1)
    if body_a >= 0:
        art_a = body_to_articulation[body_a]
    if body_b >= 0:
        art_b = body_to_articulation[body_b]
    # The routing of _allocate_world_contact_slot: responding sides pick one solve world.
    a_dofs = art_a >= 0 and articulation_response_dof_count[art_a] > 0
    b_dofs = art_b >= 0 and articulation_response_dof_count[art_b] > 0
    a_responds = a_dofs and body_has_response_dofs[body_a] != 0 and (body_flags[body_a] & BodyFlags.KINEMATIC) == 0
    b_responds = b_dofs and body_has_response_dofs[body_b] != 0 and (body_flags[body_b] & BodyFlags.KINEMATIC) == 0
    if not a_responds and not b_responds:
        return
    world = int(-1)
    if a_responds:
        world = art_to_world[art_a]
    if b_responds:
        if world >= 0 and art_to_world[art_b] != world:
            return
        world = art_to_world[art_b]
    if world < 0:
        return
    if a_dofs and not a_responds and art_to_world[art_a] != world:
        return
    if b_dofs and not b_responds and art_to_world[art_b] != world:
        return
    normal = -contact_normal[c]
    point_a, point_b = _contact_world_points(c, point0, point1, normal, body_a, body_b, margin0, margin1, body_q)
    phi = wp.dot(normal, point_a - point_b)
    if phi <= gate or phi > band:
        return
    band_world[c] = world
    band_art_a[c] = art_a
    band_art_b[c] = art_b


@wp.kernel(enable_backward=False)
def _assign_band_rows(
    contact_count: wp.array[int],
    capacity: int,
    band_world: wp.array[int],
    row_count: wp.array[int],
    budget: int,
    # outputs
    band_slot: wp.array[int],
    band_path: wp.array[int],
    band_slots_needed: wp.array[int],
    total_row_count: wp.array[int],
    band_count: wp.array[int],
    band_dropped: wp.array[int],
    status: wp.array[int],
):
    """Band rows of one world in contact order after its forward rows, up to ``budget`` rows."""
    world = wp.tid()
    start = row_count[world]
    used = int(0)
    dropped = int(0)
    for c in range(wp.min(contact_count[0], capacity)):
        if band_world[c] == world:
            if used + 3 <= budget:
                band_slot[c] = start + used
                band_path[c] = 0
                band_slots_needed[c] = 3
                used += 3
            else:
                dropped += 1
    total_row_count[world] = start + used
    band_count[world] = used
    band_dropped[world] = dropped
    if dropped > 0:
        wp.atomic_add(status, 3, dropped)
    if used > 0:
        wp.atomic_add(status, 4, used)


@wp.kernel(enable_backward=False)
def _zero_band_impulses(row_count: wp.array[int], total_row_count: wp.array[int], impulses: wp.array2d[float]):
    world, row = wp.tid()
    if row >= row_count[world] and row < total_row_count[world]:
        impulses[world, row] = 0.0


@wp.kernel(enable_backward=False)
def _label_band_rings(row_count: wp.array[int], total_row_count: wp.array[int], ring: wp.array2d[int]):
    world, row = wp.tid()
    if row >= row_count[world] and row < total_row_count[world]:
        ring[world, row] = row


@wp.kernel(enable_backward=False)
def _flag_band_drops(band_dropped: wp.array[int], flags: wp.array[int]):
    world = wp.tid()
    if band_dropped[world] > 0:
        flags[world] = flags[world] | _BARRIER_BAND_DROPPED


@wp.kernel
def _clamp_row_count(max_rows: int, row_count: wp.array[int], dropped: wp.array[int]):
    """Rows reserved past the capacity were not written: count them as dropped and stop the count at the capacity."""
    world = wp.tid()
    requested = row_count[world]
    if requested > max_rows:
        dropped[world] += requested - max_rows
        row_count[world] = max_rows


_ORDERED_KERNELS: dict[tuple[str, int], wp.Kernel] = {}


def _ordered_kernel_set(solver: SolverSteel) -> dict[wp.Kernel, wp.Kernel]:
    """Deterministic copies of the kernels whose threads share read elements, so their adjoints scatter atomically.

    Warp's deterministic mode records every atomic and reduces the records in a fixed order. The dense row kernels
    (H^-1 J^T, Delassus, rhs, impulse application) record atomic-free adjoints instead.
    """
    bounds = {
        _taped_contact_geometry_eval: 0,
        _dense_contact_rows: 0,
        _body_dynamics: 0,
        _dense_contact_friction_rows: 0,
        _dense_contact_jacobian: 0,
        _torsion_jacobian: 0,
        _joint_limit_gap: 0,
        _taped_accumulate_contact_wrenches_from_impulses: 0,
        _taped_accumulate_torsion_wrenches_from_impulses: 0,
        _taped_accumulate_free_rigid_angular_wrenches_from_impulses: 0,
        closures.closure_geometry: 0,
        closures.closure_raw_jacobian: 0,
    }
    kernels = {}
    for kernel, records in bounds.items():
        key = (kernel.key, records)
        if key not in _ORDERED_KERNELS:
            _ORDERED_KERNELS[key] = wp.kernel(
                kernel.func,
                enable_backward=True,
                module="unique",
                module_options={
                    "deterministic": wp.DeterministicMode.RUN_TO_RUN,
                    "deterministic_max_records": records,
                    "max_unroll": 32,
                },
            )
        kernels[kernel] = _ORDERED_KERNELS[key]
    return kernels


class _ObservableBuffers:
    """One step's scratch for the published joint wrenches."""

    def __init__(self, solver: SolverSteel):
        device = solver.model.device
        bodies = max(solver.model.body_count, 1)
        self.contact_wrench = wp.zeros(bodies, dtype=wp.spatial_vector, device=device, requires_grad=True)
        self.body_a_s = wp.zeros(bodies, dtype=wp.spatial_vector, device=device, requires_grad=True)
        self.body_ft_s = wp.zeros(bodies, dtype=wp.spatial_vector, device=device, requires_grad=True)
        self.prescale = wp.zeros(max(solver.model.joint_dof_count, 1), dtype=float, device=device, requires_grad=True)
        self.dense_slot_contact = wp.full(
            (solver._world_count, max(solver._articulation_constraint_max, 1)), -1, dtype=int, device=device
        )
        self.torsion_row_axis = wp.zeros(self.dense_slot_contact.shape, dtype=wp.vec3, device=device)
        self._contact_force = None

    def contact_force(self, count: int) -> wp.array:
        """Scratch for ``CONTACT_F`` before the angular rows' torques are written into it."""
        if self._contact_force is None or self._contact_force.shape[0] != count:
            self._contact_force = wp.zeros(
                count, dtype=wp.spatial_vector, device=self.contact_wrench.device, requires_grad=True
            )
        return self._contact_force


def _contact_force_inputs(c: _ContactBuffers) -> list:
    """The routes, impulses and row counts the contact-force kernels read; free-body rows live in the dense arrays."""
    impulses = c.impulses[-1]
    return [
        c.world,
        c.slot,
        c.path,
        c.slots_needed,
        impulses,
        impulses,
        impulses,
        c.row_count,
        c.row_count,
        c.row_count,
    ]


def _world_index(item_world: wp.array | None, count: int, worlds: int, device) -> tuple[wp.array, wp.array]:
    """CSR of the items (joints or bodies) of each world, in index order; global items count toward world 0."""
    owner = item_world.numpy().copy() if item_world is not None and count else np.zeros(0, dtype=np.int32)
    worlds = max(worlds, 1)
    # Steel solves global articulations with world 0's rows.
    owner[owner < 0] = 0
    items = np.flatnonzero(owner < worlds)
    order = items[np.argsort(owner[items], kind="stable")]
    start = np.zeros(worlds + 1, dtype=np.int32)
    np.cumsum(np.bincount(owner[items], minlength=worlds), out=start[1:])
    return (
        wp.array(start, dtype=wp.int32, device=device),
        wp.array(
            np.asarray(order, dtype=np.int32) if order.size else np.zeros(1, np.int32), dtype=wp.int32, device=device
        ),
    )


@wp.kernel(enable_backward=False)
def _flag_nonfinite_worlds(
    world_joint_start: wp.array[int],
    world_joints: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    keep_bits: int,
    adjoint_out: wp.array[float],
    adjoint_in: wp.array[float],
    flags: wp.array[int],
):
    """Set NONFINITE_STATE for worlds whose output state is not finite; clear the backward norms and other bits.

    ``keep_bits`` are the production forward's bits, set earlier in the same step.
    """
    world = wp.tid()
    adjoint_out[world] = 0.0
    adjoint_in[world] = 0.0
    bad = int(0)
    for k in range(world_joint_start[world], world_joint_start[world + 1]):
        joint = world_joints[k]
        for i in range(joint_q_start[joint], joint_q_start[joint + 1]):
            if not wp.isfinite(joint_q[i]):
                bad = _NONFINITE_STATE
        for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            if not wp.isfinite(joint_qd[i]):
                bad = _NONFINITE_STATE
    flags[world] = (flags[world] & keep_bits) | bad


@wp.func
def _adjoint_square(x: float, total: wp.float64, bad: int) -> tuple[wp.float64, int]:
    if not wp.isfinite(x):
        return total, 1
    return total + wp.float64(x) * wp.float64(x), bad


@wp.kernel(enable_backward=False)
def _world_adjoint_norm(
    world_joint_start: wp.array[int],
    world_joints: wp.array[int],
    world_body_start: wp.array[int],
    world_bodies: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_target_q_start: wp.array[int],
    joint_q: wp.array[float],
    joint_qd: wp.array[float],
    body_q: wp.array[wp.transform],
    body_qd: wp.array[wp.spatial_vector],
    body_f: wp.array[wp.spatial_vector],
    control_joint_f: wp.array[float],
    control_target_q: wp.array[float],
    control_target_qd: wp.array[float],
    zero_nonfinite: int,
    flag_nonfinite: int,
    zero_flags: int,
    snapshot_joint_q: wp.array[float],
    snapshot_joint_qd: wp.array[float],
    snapshot_body_f: wp.array[wp.spatial_vector],
    snapshot_joint_f: wp.array[float],
    snapshot_target_q: wp.array[float],
    snapshot_target_qd: wp.array[float],
    norm: wp.array[float],
    flags: wp.array[int],
):
    """One world: the norm of its adjoints, the NONFINITE_ADJOINT flag, and optionally rejecting the step.

    A rejected world (a ``zero_flags`` bit, or a non-finite adjoint under ``zero_nonfinite``) gets back the input and
    control adjoints snapshotted before the step's backward, which drops only this step's contribution.
    """
    world = wp.tid()
    total = wp.float64(0.0)
    bad = int(0)
    for k in range(world_joint_start[world], world_joint_start[world + 1]):
        joint = world_joints[k]
        if joint_q:
            for i in range(joint_q_start[joint], joint_q_start[joint + 1]):
                total, bad = _adjoint_square(joint_q[i], total, bad)
        if joint_qd:
            for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                total, bad = _adjoint_square(joint_qd[i], total, bad)
        if control_joint_f:
            for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                if not wp.isfinite(control_joint_f[i]):
                    bad = 1
        if control_target_qd:
            for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
                if not wp.isfinite(control_target_qd[i]):
                    bad = 1
        if control_target_q:
            for i in range(joint_target_q_start[joint], joint_target_q_start[joint + 1]):
                if not wp.isfinite(control_target_q[i]):
                    bad = 1
    for k in range(world_body_start[world], world_body_start[world + 1]):
        body = world_bodies[k]
        if body_q:
            p = wp.transform_get_translation(body_q[body])
            r = wp.transform_get_rotation(body_q[body])
            for i in range(3):
                total, bad = _adjoint_square(p[i], total, bad)
            for i in range(4):
                total, bad = _adjoint_square(r[i], total, bad)
        if body_qd:
            for i in range(6):
                total, bad = _adjoint_square(body_qd[body][i], total, bad)
        if body_f:
            for i in range(6):
                total, bad = _adjoint_square(body_f[body][i], total, bad)
    if bad != 0:
        norm[world] = wp.inf
    else:
        norm[world] = float(wp.sqrt(total))
    if flag_nonfinite != 0:
        # Keep the forward's and the barrier's bits; only the adjoint bit is this pass's.
        flags[world] = (flags[world] - (flags[world] & _NONFINITE_ADJOINT)) | bad * _NONFINITE_ADJOINT
    if (flags[world] & zero_flags) == 0 and (zero_nonfinite == 0 or bad == 0):
        return
    for k in range(world_joint_start[world], world_joint_start[world + 1]):
        joint = world_joints[k]
        if joint_q:
            for i in range(joint_q_start[joint], joint_q_start[joint + 1]):
                joint_q[i] = _kept_adjoint(snapshot_joint_q, i)
        for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            if joint_qd:
                joint_qd[i] = _kept_adjoint(snapshot_joint_qd, i)
            if control_joint_f:
                control_joint_f[i] = _kept_adjoint(snapshot_joint_f, i)
            if control_target_qd:
                control_target_qd[i] = _kept_adjoint(snapshot_target_qd, i)
        if control_target_q:
            for i in range(joint_target_q_start[joint], joint_target_q_start[joint + 1]):
                control_target_q[i] = _kept_adjoint(snapshot_target_q, i)
    if body_f:
        for k in range(world_body_start[world], world_body_start[world + 1]):
            body_f[world_bodies[k]] = _kept_adjoint(snapshot_body_f, world_bodies[k])


@wp.func
def _kept_adjoint(snapshot: wp.array[float], i: int) -> float:
    """The snapshotted adjoint, or zero when it is missing or not finite."""
    if snapshot:
        if wp.isfinite(snapshot[i]):
            return snapshot[i]
    return 0.0


@wp.func
def _kept_adjoint(snapshot: wp.array[wp.spatial_vector], i: int) -> wp.spatial_vector:
    if snapshot:
        if wp.isfinite(snapshot[i]):
            return snapshot[i]
    return wp.spatial_vector()


@wp.func
def _straight_through(shadow: float, forward: float):
    return forward


@wp.func_grad(_straight_through)
def _adj_straight_through(shadow: float, forward: float, adj_ret: float):
    wp.adjoint[shadow] += adj_ret


@wp.kernel
def _straight_through_copy(shadow: wp.array[float], forward: wp.array[float], out: wp.array[float]):
    """``out = forward`` in value, with the adjoint of ``out`` passed to ``shadow``."""
    i = wp.tid()
    out[i] = _straight_through(shadow[i], forward[i])


@wp.func
def _is_contact_family_row(kind: int):
    return (
        kind == PGS_CONSTRAINT_TYPE_CONTACT
        or kind == PGS_CONSTRAINT_TYPE_FRICTION
        or kind == PGS_CONSTRAINT_TYPE_CONTACT_ROLLING
        or kind == PGS_CONSTRAINT_TYPE_CONTACT_SPIN
        or kind == PGS_CONSTRAINT_TYPE_TORSION
    )


@wp.kernel(enable_backward=False)
def _gather_internal_rows(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    forward_row_count: wp.array[int],
    forward_row_type: wp.array2d[int],
    forward_impulses: wp.array2d[float],
    dropped_rows: wp.array[int],
    reconstructed_velocity_limits: int,
    impulses: wp.array2d[float],
    flags: wp.array[int],
):
    """Joint rows sit at the same dense slots in both layouts: copy them, and flag type mismatches and drops.

    Velocity-limit rows whose impulses are reconstructed afterwards need no counterpart; the free bodies' sit
    after the free-body contact rows, where the default step's dense family has none.
    """
    world, row = wp.tid()
    if row == 0 and dropped_rows[world] > 0:
        wp.atomic_or(flags, world, _FORWARD_LAYOUT)
    if row >= row_count[world]:
        impulses[world, row] = 0.0
        return
    kind = row_type[world, row]
    if _is_contact_family_row(kind):
        impulses[world, row] = 0.0
        return
    if row < forward_row_count[world] and forward_row_type[world, row] == kind:
        impulses[world, row] = forward_impulses[world, row]
    else:
        impulses[world, row] = 0.0
        if kind != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT or reconstructed_velocity_limits == 0:
            wp.atomic_or(flags, world, _FORWARD_LAYOUT)


@wp.kernel(enable_backward=False)
def _gather_contact_rows(
    contact_count: wp.array[int],
    world_of_contact: wp.array[int],
    slot: wp.array[int],
    slots_needed: wp.array[int],
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    forward_world: wp.array[int],
    forward_slot: wp.array[int],
    forward_path: wp.array[int],
    forward_slots_needed: wp.array[int],
    dense_impulses: wp.array2d[float],
    mf_impulses: wp.array2d[float],
    propagation_impulses: wp.array2d[float],
    dense_count: wp.array[int],
    mf_count: wp.array[int],
    propagation_count: wp.array[int],
    dense_row_type: wp.array2d[int],
    mf_row_type: wp.array2d[int],
    propagation_row_type: wp.array2d[int],
    torsion: int,
    torsion_group: wp.array2d[int],
    forward_torsion_group: wp.array2d[int],
    impulses: wp.array2d[float],
    flags: wp.array[int],
):
    """Copy each contact's solved rows from the default step's family and slot to this layout's slot.

    A contact whose rows the default step dropped keeps zero impulses, as the forward applied none. A contact in a
    torsion group also copies its group's spin row, which both layouts name per normal row.
    """
    c = wp.tid()
    if c >= contact_count[0]:
        return
    first = slot[c]
    if first < 0:
        return
    world = world_of_contact[c]
    source = forward_slot[c]
    path = forward_path[c]
    if source < 0 or path < 0:
        return
    if forward_world[c] != world or forward_slots_needed[c] != slots_needed[c]:
        wp.atomic_or(flags, world, _FORWARD_LAYOUT)
        return
    count = dense_count[world]
    if path == 1:
        count = mf_count[world]
    elif path == 2:
        count = propagation_count[world]
    for k in range(slots_needed[c]):
        row = first + k
        if row >= row_count[world] or source + k >= count:
            continue
        value = float(0.0)
        kind = int(-1)
        if path == 0:
            value = dense_impulses[world, source + k]
            kind = dense_row_type[world, source + k]
        elif path == 1:
            value = mf_impulses[world, source + k]
            kind = mf_row_type[world, source + k]
        else:
            value = propagation_impulses[world, source + k]
            kind = propagation_row_type[world, source + k]
        if kind != row_type[world, row]:
            wp.atomic_or(flags, world, _FORWARD_LAYOUT)
        impulses[world, row] = value
    if torsion == 0:
        return
    spin = torsion_group[world, first]
    if spin < 0:
        return
    forward_spin = int(-1)
    if path == 0:
        forward_spin = forward_torsion_group[world, source]
    if forward_spin < 0 or forward_spin >= count or dense_row_type[world, forward_spin] != PGS_CONSTRAINT_TYPE_TORSION:
        # A spin row the default step solved elsewhere (the propagation family) or not at all.
        wp.atomic_or(flags, world, _FORWARD_LAYOUT)
        return
    # Every member of the group writes the same value.
    impulses[world, spin] = dense_impulses[world, forward_spin]


@wp.kernel(enable_backward=False)
def _forward_row_residual(
    row_count: wp.array[int],
    C: wp.array3d[float],
    impulses: wp.array2d[float],
    swept: wp.array2d[float],
    residual: wp.array[float],
):
    """Row i's relative-velocity change ``|C (lambda' - lambda)|_i`` of one further sweep, max-reduced per world.

    Impulse shifts between redundant rows that leave the velocity unchanged do not count.
    """
    world, i = wp.tid()
    m = row_count[world]
    if i >= m:
        return
    change = float(0.0)
    for j in range(m):
        change += C[world, i, j] * (swept[world, j] - impulses[world, j])
    change = wp.abs(change)
    if not wp.isfinite(change):
        change = wp.inf
    wp.atomic_max(residual, world, change)


@wp.kernel(enable_backward=False)
def _flag_unconverged_worlds(residual: wp.array[float], tolerance: float, flags: wp.array[int]):
    """Set or clear FORWARD_UNCONVERGED from the world's residual."""
    world = wp.tid()
    bits = flags[world] - (flags[world] & _FORWARD_UNCONVERGED)
    if residual[world] > tolerance:
        bits = bits | _FORWARD_UNCONVERGED
    flags[world] = bits


@wp.kernel(enable_backward=False)
def _flag_velocity_limit_history(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    C: wp.array3d[float],
    rhs: wp.array2d[float],
    lam: wp.array2d[float],
    velocity_floor: float,
    flags: wp.array[int],
):
    """Set or clear VELOCITY_LIMIT_HISTORY: a velocity-limit row the implicit adjoint holds constant as stuck."""
    world = wp.tid()
    m = row_count[world]
    stuck = int(0)
    for i in range(m):
        if (
            row_type[world, i] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT
            and C[world, i, i] * lam[world, i] > velocity_floor
        ):
            w = rhs[world, i]
            for j in range(m):
                w += C[world, i, j] * lam[world, j]
            if w > VELOCITY_LIMIT_HELD_TOLERANCE * (wp.abs(rhs[world, i]) + C[world, i, i] * lam[world, i]):
                stuck = 1
    bits = flags[world] - (flags[world] & _VELOCITY_LIMIT_HISTORY)
    if stuck != 0:
        bits = bits | _VELOCITY_LIMIT_HISTORY
    flags[world] = bits


@wp.kernel(enable_backward=False)
def _adopt_refined_impulses(
    row_count: wp.array[int], flags: wp.array[int], refined: wp.array2d[float], impulses: wp.array2d[float]
):
    """Unconverged worlds linearize at the refined impulses."""
    world, row = wp.tid()
    if row < row_count[world] and (flags[world] & _FORWARD_UNCONVERGED) != 0:
        impulses[world, row] = refined[world, row]


@wp.kernel(enable_backward=False)
def _forward_mismatch(
    world_joint_start: wp.array[int],
    world_joints: wp.array[int],
    joint_qd_start: wp.array[int],
    shadow_qd: wp.array[float],
    forward_qd: wp.array[float],
    mismatch: wp.array[float],
):
    """Largest joint-velocity difference between the linearization and the default step, per world."""
    world = wp.tid()
    largest = float(0.0)
    for k in range(world_joint_start[world], world_joint_start[world + 1]):
        joint = world_joints[k]
        for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
            largest = wp.max(largest, wp.abs(shadow_qd[i] - forward_qd[i]))
    mismatch[world] = largest


@wp.kernel(enable_backward=False)
def _lead_contact_torsion_axis(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    row_parent: wp.array2d[int],
    dense_slot_contact: wp.array2d[int],
    contact_normal: wp.array[wp.vec3],
    # outputs
    axis: wp.array2d[wp.vec3],
):
    """Each spin row's axis, the negative normal of its lead contact; the wrench kernel checks the slot map itself."""
    world, row = wp.tid()
    axis[world, row] = wp.vec3(0.0)
    if row >= row_count[world] or row_type[world, row] != PGS_CONSTRAINT_TYPE_TORSION:
        return
    lead = row_parent[world, row]
    if lead < 0:
        return
    c = dense_slot_contact[world, lead]
    if c < 0 or c >= contact_normal.shape[0]:
        return
    axis[world, row] = -contact_normal[c]


@wp.kernel(enable_backward=False)
def _zero_rows_of_kind(row_count: wp.array[int], row_type: wp.array2d[int], kind: int, impulses: wp.array2d[float]):
    world, row = wp.tid()
    if row < row_count[world] and row_type[world, row] == kind:
        impulses[world, row] = 0.0


@wp.kernel(enable_backward=False)
def _velocity_limit_row_change(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    art_dof_start: wp.array[int],
    n_dofs: int,
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    J_group: wp.array3d[float],
    forward_qd: wp.array[float],
    partial_qd: wp.array[float],
    change: wp.array2d[float],
):
    """``J_l (qd_forward - qd_partial)`` of each velocity-limit row, summed over the world's articulations."""
    idx, row = wp.tid()
    art = group_to_art[idx]
    world = art_to_world[art]
    if world < 0 or row >= row_count[world] or row_type[world, row] != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        return
    start = art_dof_start[art]
    value = float(0.0)
    for d in range(n_dofs):
        value += J_group[idx, row, d] * (forward_qd[start + d] - partial_qd[start + d])
    if value != 0.0:
        wp.atomic_add(change, world, row, value)


@wp.kernel(enable_backward=False)
def _solve_velocity_limit_impulses(
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    C: wp.array3d[float],
    change: wp.array2d[float],
    limit_rows: wp.array2d[int],
    impulses: wp.array2d[float],
):
    """Projected Gauss-Seidel on the velocity-limit block ``C_ll lambda_l = change``; the impulses only push.

    Sweeps visit the world's velocity-limit rows only and stop once no impulse moves its row's velocity by more
    than 1e-7 of the largest change, or after 256 sweeps.
    """
    world = wp.tid()
    m = row_count[world]
    n = int(0)
    scale = float(0.0)
    for i in range(m):
        if row_type[world, i] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT and C[world, i, i] > 0.0:
            limit_rows[world, n] = i
            n += 1
            scale = wp.max(scale, wp.abs(change[world, i]))
    if n == 0:
        return
    tolerance = 1.0e-7 * scale
    for _sweep in range(256):
        moved = float(0.0)
        for a in range(n):
            i = limit_rows[world, a]
            value = change[world, i]
            for e in range(n):
                j = limit_rows[world, e]
                if j != i:
                    value -= C[world, i, j] * impulses[world, j]
            updated = wp.max(value / C[world, i, i], 0.0)
            moved = wp.max(moved, C[world, i, i] * wp.abs(updated - impulses[world, i]))
            impulses[world, i] = updated
        if moved <= tolerance:
            break


@wp.kernel(enable_backward=False)
def _undo_free_root_damping(
    free_root_joint_indices: wp.array[int],
    joint_qd_start: wp.array[int],
    kinematic_joint_mask: wp.array[int],
    joint_child: wp.array[int],
    body_angular_damping: wp.array[float],
    body_linear_damping: wp.array[float],
    dt: float,
    partial_qd: wp.array[float],
    joint_qd: wp.array[float],
):
    """Divide each active free root's velocity by the decay the integrator applied after the solve.

    A root damped to rest keeps ``partial_qd``, so its velocity-limit rows take no impulse.
    """
    root_index = wp.tid()
    joint = free_root_joint_indices[root_index]
    if kinematic_joint_mask[joint] != 0:
        return
    d = joint_qd_start[joint]
    child = joint_child[joint]
    linear_scale = wp.max(1.0 - body_linear_damping[child] * dt, 0.0)
    angular_scale = wp.max(1.0 - body_angular_damping[child] * dt, 0.0)
    for i in range(3):
        if linear_scale > 0.0:
            joint_qd[d + i] = joint_qd[d + i] / linear_scale
        else:
            joint_qd[d + i] = partial_qd[d + i]
        if angular_scale > 0.0:
            joint_qd[d + 3 + i] = joint_qd[d + 3 + i] / angular_scale
        else:
            joint_qd[d + 3 + i] = partial_qd[d + 3 + i]


@wp.kernel(enable_backward=False)
def _velocity_limit_row_change_ordered(
    world_group_start: wp.array[int],
    world_groups: wp.array[int],
    group_to_art: wp.array[int],
    art_dof_start: wp.array[int],
    n_dofs: int,
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    J_group: wp.array3d[float],
    forward_qd: wp.array[float],
    partial_qd: wp.array[float],
    change: wp.array2d[float],
):
    """_velocity_limit_row_change with each world's articulations of one size summed in their listed order."""
    world, row = wp.tid()
    if row >= row_count[world] or row_type[world, row] != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        return
    value = float(0.0)
    for e in range(world_group_start[world], world_group_start[world + 1]):
        idx = world_groups[e]
        start = art_dof_start[group_to_art[idx]]
        for d in range(n_dofs):
            value += J_group[idx, row, d] * (forward_qd[start + d] - partial_qd[start + d])
    change[world, row] = change[world, row] + value


@wp.kernel(enable_backward=False)
def _pair_opposed_velocity_limit_rows(
    group_to_art: wp.array[int],
    art_to_world: wp.array[int],
    n_dofs: int,
    row_count: wp.array[int],
    row_type: wp.array2d[int],
    J_group: wp.array3d[float],
    partner: wp.array2d[int],
):
    """Pair each velocity-limit row with the later row of the same articulation whose Jacobian is exactly its
    negative, the two sides of one limit; ``partner`` holds the other row plus one, zero for none."""
    idx, row = wp.tid()
    world = art_to_world[group_to_art[idx]]
    if world < 0:
        return
    m = row_count[world]
    if row >= m or row_type[world, row] != PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
        return
    nonzero = int(0)
    for d in range(n_dofs):
        if J_group[idx, row, d] != 0.0:
            nonzero = 1
    if nonzero == 0:
        return
    for other in range(row + 1, m):
        if row_type[world, other] == PGS_CONSTRAINT_TYPE_JOINT_VELOCITY_LIMIT:
            opposed = int(1)
            for d in range(n_dofs):
                if J_group[idx, other, d] != -J_group[idx, row, d]:
                    opposed = 0
            if opposed != 0:
                partner[world, row] = other + 1
                partner[world, other] = row + 1
                return


@wp.kernel(enable_backward=False)
def _keep_net_velocity_limit_impulses(row_count: wp.array[int], partner: wp.array2d[int], impulses: wp.array2d[float]):
    """Subtract the common part of each opposed pair's impulses, which leaves their net impulse unchanged."""
    world, row = wp.tid()
    other = partner[world, row] - 1
    if row >= row_count[world] or other <= row:
        return
    shared = wp.max(wp.min(impulses[world, row], impulses[world, other]), 0.0)
    impulses[world, row] = impulses[world, row] - shared
    impulses[world, other] = impulses[world, other] - shared


def _crba_gathers(body: np.ndarray, dofs: np.ndarray, art_dof_start: np.ndarray, body_count: int, device):
    """Static CSR lists of one size group's mass-matrix entries: per (group, local DOF) the entries naming the DOF,
    per body the entries of its composite inertia, as flat ``(group * size + row) * size + col`` indices."""
    groups, size = body.shape[0], body.shape[1]
    flat = np.arange(groups * size * size, dtype=np.int64)
    valid = body.reshape(-1) >= 0
    base = np.repeat(np.asarray(art_dof_start, dtype=np.int64), size * size)
    local_a = dofs[..., 0].reshape(-1) - base
    local_d = dofs[..., 1].reshape(-1) - base
    group = flat // (size * size)
    keys = np.concatenate([(group * size + local_a)[valid], (group * size + local_d)[valid & (local_d != local_a)]])
    items = np.concatenate([flat[valid], flat[valid & (local_d != local_a)]])
    order = np.argsort(keys, kind="stable")
    dof_start = np.concatenate(([0], np.cumsum(np.bincount(keys, minlength=groups * size)))).astype(np.int32)
    body_keys = body.reshape(-1)[valid].astype(np.int64)
    body_order = np.argsort(body_keys, kind="stable")
    body_start = np.concatenate(([0], np.cumsum(np.bincount(body_keys, minlength=body_count)))).astype(np.int32)

    def device_array(values):
        values = np.asarray(values, dtype=np.int32)
        return wp.array(values if values.size else np.zeros(1, np.int32), dtype=wp.int32, device=device)

    return (
        device_array(dof_start),
        device_array(items[order]),
        device_array(body_start),
        device_array(flat[valid][body_order]),
    )


def _composite_inertia_lists(model, articulation_joint_end: np.ndarray, device):
    """CSR lists over bodies: each articulated tree body's subtree (descendants first, itself last) and its
    ancestors (itself first), from the tree joints of every articulation."""
    joint_child = model.joint_child.numpy()
    joint_ancestor = model.joint_ancestor.numpy()
    articulation_start = model.articulation_start.numpy()
    subtrees = [[] for _ in range(max(model.body_count, 1))]
    chains = [[] for _ in range(max(model.body_count, 1))]
    for art in range(model.articulation_count):
        start = int(articulation_start[art])
        for joint in range(start, int(articulation_joint_end[art])):
            body = int(joint_child[joint])
            walk = joint
            while walk >= start:
                chains[body].append(int(joint_child[walk]))
                walk = int(joint_ancestor[walk])
        for joint in range(int(articulation_joint_end[art]) - 1, start - 1, -1):
            body = int(joint_child[joint])
            for ancestor in chains[body]:
                subtrees[ancestor].append(body)

    def csr(lists):
        counts = np.array([len(x) for x in lists], dtype=np.int64)
        start = np.concatenate(([0], np.cumsum(counts))).astype(np.int32)
        flat = np.array([v for x in lists for v in x], dtype=np.int32)
        return (
            wp.array(start, dtype=wp.int32, device=device),
            wp.array(flat if flat.size else np.zeros(1, np.int32), dtype=wp.int32, device=device),
        )

    return (*csr(subtrees), *csr(chains))
