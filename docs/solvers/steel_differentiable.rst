.. SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
.. SPDX-License-Identifier: CC-BY-4.0

.. currentmodule:: newton

Steel Differentiability
=======================

:class:`~newton.solvers.SolverSteel` has an experimental differentiable step.
Construct the solver with ``differentiable=True``. Then record its steps on a
:class:`warp.Tape` and call :meth:`warp.Tape.backward`. This page tells you
which inputs get a gradient, which features the step refuses, the known
limits and the recommended settings. The
:class:`~newton.solvers.steel.DifferentiableOptions` reference gives the full
description of each option.

.. experimental::

   ``differentiable=True``, its options and its supported combinations can
   change without prior notice.

How the step works
------------------

- By default the forward is the default Steel step (``forward="production"``).
  From the same inputs, its output is bitwise equal to the output of
  ``differentiable=False``, while no island sleeps. The differentiable step
  keeps every island awake. With ``enable_sleeping=True``, construction
  gives a :class:`~newton.NewtonWarning`.
- Without an active tape, the solver runs only the default step. Thus a finite
  difference of an untaped rollout measures the same forward that the tape
  differentiates.
- The step keeps its intermediate values in buffers of the output state.
  Record each step into a different output state, for example
  ``solver.step(states[i], states[i + 1], ...)``. An optimizer loop can use one
  solver and one list of states again for each iteration.
- Run collision detection outside the tape. The contact set, the row layout
  and the friction-patch history are constant for the derivative. The contact
  points and normals are constant (stop-gradient). The step calculates the
  gap and the Jacobians again from the poses of the step.
- ``substeps > 1`` is accepted. Each substep is one taped step.
- Memory is linear in the horizon of one tape. The contact buffers use
  approximately nine times the memory of the default step per world and step.
  :class:`~newton.solvers.steel.CheckpointedRollout` keeps only the states at
  the start of each segment and records each segment again in the backward.
  Its gradient is bitwise equal to the gradient of a full tape.
- :class:`~newton.solvers.steel.TorchRollout` wraps a taped window as a
  :class:`torch.autograd.Function`. PyTorch is optional.

Differentiable inputs
---------------------

These inputs get a gradient. The test suite compares each gradient with
central differences of the forward.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Input
     - Notes
   * - ``State.joint_q``, ``State.joint_qd``
     - Initial state and every intermediate state. For a free joint, use only
       quaternion directions that are tangent to the unit quaternion.
   * - ``State.body_f``
     - External body wrenches at each step.
   * - ``Control.joint_f``, ``Control.joint_target_q``,
       ``Control.joint_target_qd``
     - Joint forces and drive targets at each step. Use these for control
       sequences and policies.
   * - ``Model.joint_target_ke``, ``Model.joint_target_kd``
     - Drive gains.
   * - ``Model.joint_X_p``
     - Joint frames in the parent body.
   * - ``Model.joint_armature``, ``Model.joint_damping``,
       ``Model.joint_stiffness``, ``Model.joint_rest_q``
     - Armature, passive damping, passive spring stiffness and spring rest
       position. Gains and damping at zero get the derivative toward positive
       values.
   * - ``Model.body_com``
     - Center of mass of each body, also with ``substeps > 1``.
   * - ``Model.joint_velocity_limit``
     - With ``enable_joint_velocity_limits=True``. Each step reads its own
       slot map, so rows that switch on or off during the rollout get the
       correct gradient.
   * - ``Model.joint_friction``
     - With joint friction rows. These need the mirrored forward and the
       unrolled or truncated adjoint. A DOF with zero friction builds no row
       and gets a zero gradient, with one warning.
   * - ``Model.shape_material_mu``
     - On by default (``friction_gradients=None``) when the array requires a
       gradient, except with the barrier adjoint or ellipsoid friction
       patches, where the solver warns. ``False`` turns it off. Free-body
       torsional and rolling friction coefficients stay constant.
   * - ``Model.shape_material_restitution``
     - Only with ``DifferentiableOptions(restitution_gradients=True)``. Only
       contacts with a nonzero rebound target get a gradient. The barrier
       adjoint refuses this option.
   * - ``State.body_q`` of shapes in contact
     - Only with ``DifferentiableOptions(contact_geometry_derivatives=True)``
       and the implicit or unrolled adjoint. This option adds the derivative of the
       witness points and normals for some pairs of spheres, capsules, planes
       and boxes. A box-box contact turns its normal with the box face that is
       closest to the contact normal. When two parallel faces of moving boxes
       tie (within about 0.06 degrees), the normal is held.
   * - ``Model.shape_scale`` and ``Model.shape_transform``
     - Only with ``contact_geometry_derivatives=True``. Sphere and capsule
       radii (all pairs), capsule half heights, box half extents, and the
       shape offsets and rotations of spheres, capsules, boxes and planes, for
       sphere, capsule, box and plane pairs. The gradient is of the contact
       geometry only: mass and inertia stay as the model holds them. A capsule
       side on a box face uses the face as a plane. Contacts of other shapes
       (mesh, cylinder, ellipsoid and others), capsule sides on capsules and
       capsule sides on box edges keep their geometry constant. A box-box
       point where an edge of one box's face crosses an edge of the other box
       follows both edges. Another box-box contact point that a face edge
       clips, a convex mesh point, and
       a capsule side on a plane hold their in-plane coordinate. With
       ``world_diagnostics=True``, such a contact sets
       ``DifferentiableDiagnostics.CONTACT_GEOMETRY_HELD``.

Body mass, body inertia, gravity, ``Model.joint_X_c``, ``Model.joint_axis``,
effort limits and position limits also agreed with central differences in
measurements. On effort and position limits, the implicit adjoint was
approximately 3 % off. These inputs are not in the validated list of the
solver.

These inputs get **no correct gradient**.
:meth:`~newton.solvers.SolverSteel.differentiable_parameters` lists the
arrays that get one. ``DifferentiableOptions.parameter_check`` (default
``"warn"``) warns once at the first taped step when a model array with
``requires_grad`` has no gradient path; ``"raise"`` raises at construction:

- ``Model.shape_scale`` and ``Model.shape_transform``: the gradient is zero
  unless ``contact_geometry_derivatives=True``. The check names them only
  when ``checked_parameters`` lists them. The check reads the options, not
  the contacts: a contact that holds its geometry at run time (a capsule
  side on a capsule or on a box edge, a clipped box-box point) is shown only
  by the ``CONTACT_GEOMETRY_HELD`` flag with ``world_diagnostics=True``.
- ``Model.shape_material_mu`` when friction gradients are off: the gradient
  is zero.
- Mimic coefficients: the gradient is zero.
- ``shape_material_ke`` and ``shape_material_kd``: they have no effect,
  because the step refuses contact compliance.

Refused features
----------------

Construction raises :class:`ValueError` if the model or the options contain
one of these items:

- A model finalized without ``requires_grad=True``.
- Particles, rod joints, loop-closing joints or DISTANCE joint limits.
- ``contact_compliance=True``, ``steel:adhesion``, ``velocity_iterations`` other than 0, or
  ``articulated_rolling_friction=True``.
- ``row_schedule`` other than ``"interleaved"``, ``friction_mode`` other than
  ``"fixed_normal"``, ``velocity_terms_theta`` other than 0,
  ``free_rigid_rotation="midpoint"``, ``drive_mode="scaled"``,
  ``temporal_iterations=True`` or ``virtual_memory_buffers=True``.
- ``drive_effort_saturation="total"`` with ``drive_mode="augmented"``.
- Bilateral pre-elimination, fused drive velocity limits, or a
  ``response_provider`` kernel override.
- Hydroelastic shapes with contact torsion.
- ``friction_patch_limit_surface="ellipsoid"`` with the barrier adjoint, with
  contact torsion or with ``friction_gradients=True``.
- Free-body rolling friction with an articulated body under the implicit
  adjoint, unless ``implicit_regularization`` is ``1e-4`` or less. Under the
  barrier adjoint, free-body rolling friction with an articulation of four or
  more links.
- With ``forward="production"``: ``reuse_kinematics=True`` or
  ``enable_joint_friction=True``.
- With ``forward="mirrored"``: ``contact_patch_jacobi=True``, Nesterov
  momentum, or friction anchors with ``contact_warmstart=True``.
- Joint friction with the implicit or barrier adjoint, or with
  ``steel:joint_friction_load_coefficient``.

Other refusals:

- Stepping raises :class:`NotImplementedError` with virtual-memory contacts or
  mesh recovery contacts.
- Contact torsion requires CUDA. It also groups contacts on the host. A CUDA graph capture of a
  contact step with torsion raises :class:`RuntimeError`.
- ``substeps > 1`` raises on a taped step if the substeps share one contact
  batch (propagation with point friction on every contact).
- A captured ``SHAPE_PROPERTIES`` notification raises. An eager notification
  checks the model again.

Known limits
------------

Each item has a measured example. Always compare the gradient with central
differences of the forward on your own scene (see `Check a gradient`_).

Low iteration counts
   The implicit and barrier adjoints differentiate the solution of a
   converged solve. With 4 to 16 iterations, the implicit gradient had errors
   of 20 % to 200 %, sometimes with the wrong sign. The
   ``FORWARD_UNCONVERGED`` flag measures the forward, not the gradient. With ``world_diagnostics=True``,
   ``DifferentiableDiagnostics.adjoint_truncation`` estimates the gap between
   the fixed-point adjoint and the executed solve, and sets
   ``ADJOINT_TRUNCATED`` above ``adjoint_truncation_tolerance``. It is a lower
   estimate (2x to 15x below the measured error). It costs 18 further sweeps
   per step: on a 2-link arm pushing a box (1024 worlds, one 24 GB GPU) the taped
   step took 7.0 ms with it and 2.8 ms without it.
   ``adjoint_truncation_estimate=False`` skips it and keeps the other
   diagnostics, the forward and the gradients. Use the unrolled adjoint
   (see `Recommended settings`_). The propagation response
   (``articulated_contact_response="propagation"``, either ``solve_mode``)
   converges slower per iteration than the immediate one, and the unrolled
   adjoint refuses it. On two hinged boxes on a plane with 4 iterations, the
   implicit ``joint_q`` gradient was -1.04 against central differences of
   +0.43; the immediate response gave -1.04 against -1.04. Its
   ``adjoint_truncation`` also counts the executed solve's residual relative
   to the loaded rows' velocity targets (about ``0.5^k`` on that scene), which
   flags 4 iterations but not 8 (8 % error). The flag can still miss: the
   first (cold) step at 4 iterations (estimate 0.042, error 35 % to 45 % on a
   three-box scene), single steps at 8 iterations (29 % error), and steps
   with ``contact_warmstart=True`` at 8 iterations (estimate 6e-3 to 2e-2,
   error up to 4.4x). Use the immediate response, or more iterations, for
   gradients at few iterations. An
   unconverged forward is also less smooth. In the ``steel_diff_push``
   example with 8 or 12 iterations, central differences changed sign between
   steps of ``1e-2`` and ``3e-3``.

Impacts and other nonsmooth events
   Contact activation, joint limit activation, restitution and stick-slip
   changes are nonsmooth. The gradient is the derivative on one side of the
   event. Gradients across first contact and stick-slip changes can disagree
   with central differences. With ``world_diagnostics=True`` and
   ``contact_event_diagnostics=True``, the ``CONTACT_EVENT`` flag marks the
   steps in which its test finds a contact that closed or opened, and
   ``DifferentiableDiagnostics.contact_events`` counts those contacts
   (stick-slip changes and joint limits are not counted). It is opt-in,
   because contact-rich scenes set it in many steps. The test has no memory
   of the previous step: a loaded contact that stays a few micrometres above
   zero gap (for example one end of a capsule that slides and spins on the
   ground) is counted as closing in each such step, with no change of the
   contact set. Do not mask steps by this flag alone. Over a long horizon
   the hard gradient is the derivative of one piece of a piecewise smooth
   rollout, and it can change sign between nearby inputs. See
   `Smoothed gradients through impacts`_. With the default
   ``implicit_refinement=0``, the gradient for a sphere that hits the ground
   at 2 m/s was 6 % off, and small components changed sign. With
   ``implicit_refinement=2`` on the converged forward, the error was 1e-4. Bodies that do not touch get no contact
   gradient. A pusher that misses a box gets a zero gradient. To give a
   gradient before contact, use the barrier adjoint with
   ``backward_contact_band``, or add a loss term for the distance.

Implicit regularization bias
   ``implicit_regularization`` (default ``1e-2``) damps the backward system
   only. The default ``implicit_refinement=0`` keeps this bias.
   ``implicit_refinement=2`` removes most of it on a converged solve. On soft
   contact modes, such as a cable on the ground, set
   ``implicit_regularization=1e-4`` with ``implicit_refinement=2``. On an
   unconverged solve, the refinement can increase the error: with 4
   iterations the error increased from 0.61 to 0.85. It also makes the
   gradient more sensitive to small differences between forwards. Keep 0
   there, or use the unrolled adjoint.
   ``DifferentiableDiagnostics.implicit_error`` and ``implicit_force_error``
   estimate this bias only. They do not estimate the other errors on this
   page. ``implicit_gmres_residual`` gives the GMRES residual of worlds whose
   adjoint has more than 128 held rows.

Small damping on redundant rows
   Where held rows are redundant or nearly redundant, the undamped backward
   system has a direction below the rank tolerance of its factorization. An
   example is the tangent rows of two friction patches of one body on a
   plane. On a box with a heavy sphere off center and
   ``contact_regularization=0.3``, the smallest eigenvalue was ``4e-7`` of the
   largest, and ``1e-4`` of the impulse adjoint was along that direction. The
   undamped solve drops that part when the eigenvalue is below the rank
   tolerance (about ``m * 1.2e-7`` of the largest), as it was here. The damped
   solve puts about ``part / implicit_regularization`` on the direction.
   On that box, the gradient was 0.8 % off at ``1e-4``, 6 % at ``1e-5`` and
   19 % at ``1e-6`` (25 % with ``implicit_refinement=2``). At ``1e-7`` and
   ``0`` the error was ``2e-4``, because the damping is then below the rank
   tolerance and the solve drops the direction. These numbers are from CPU.
   On CUDA (the test GPU) the same box was 0.7 % off at ``1e-4``, 5.9 % at
   ``1e-5`` and ``6.6e-4`` at ``1e-6``: where the error shows depends on the
   device's float32 rank decision. Set
   ``implicit_null_projection=True`` to remove that part before the damped
   solve. Then the error on that box was at most ``5e-3`` from ``1e-3`` to
   ``1e-8``, and at most ``3.2e-4`` with ``implicit_refinement=2`` at all
   these values. It removes only directions that do not move the bodies. The
   split of the corners of a sliding box moves the box, so that split is not
   changed. The option is off by default. At ``1e-3`` without refinement it
   made the error on that box larger (``4.4e-3`` to ``5.2e-3``). It applies to
   worlds with at most 128 active rows. On CUDA the option gave at most
   ``1.2e-3`` from ``1e-4`` to ``0``.

   The option helps only when the weak direction's eigenvalue is below the
   rank tolerance. It was tested with ``contact_regularization=0.3`` only.
   On the same box with ``contact_regularization=0.5`` or ``1.0`` the
   eigenvalue was above the tolerance (``5.5e-6`` of the largest at ``1.0``),
   so the undamped solve keeps the direction. There the gradient was 35 % to
   52 % off at every damping from ``1e-5`` to ``0``, with or without the
   option (the results are bitwise equal), and ``implicit_refinement=2`` did
   not help. The cause is that the forward's sweeps do not resolve the weak
   direction. So the option does not make a small damping safe in general.
   Keep the default damping ``1e-2`` or use the unrolled adjoint where
   contacts are soft and nearly redundant.

Drive rows
   With ``drive_mode="rows"``, the implicit adjoint holds a drive row inside
   its effort bound at the fixed point of its drive update. This is a
   compliant row. A drive row at its effort bound keeps its impulse at the
   bound, so the gradient goes to the effort limit. The barrier adjoint gives
   worlds with drive rows to the implicit adjoint. The default damping acts on
   the contact rows next to the drive rows. On a driven arm that pushes a box,
   the gradients for the drive gains were 9 % to 15 % off with the default
   options. With ``implicit_refinement=2`` they were 0.2 % off. With
   ``implicit_regularization=0`` they were within ``3e-4`` of central
   differences on that scene. This does not hold in general: on a two-box
   chain on a plane with its drive held at the effort bound (redundant
   contacts), ``implicit_regularization=0`` was 40 % to 61 % off with
   ``implicit_status`` 0, while the default options were 3 % to 5 % off and
   the unrolled adjoint was exact. Without contacts, the default options
   agreed to ``6e-4``. A drive row with ``ke = kd = 0`` is held at zero, so
   the gradient with respect to the gains at exactly zero gain is dropped.
   ``implicit_error`` and ``implicit_force_error`` leave out the drive rows'
   share of the velocity adjoint, so they can be low in worlds with drive
   rows.

Friction that changes a normal load
   In the ``steel_diff_push`` example, friction between the pusher and the
   box changes the normal load of the box on the ground. The box slides, so
   its ground friction follows that load. On a converged forward (32 to 128
   iterations) the implicit gradient is 9 % to 12 % too small. The barrier
   adjoint (``barrier_energy=1e-9``) is 18 % off. The unrolled adjoint agrees
   with central differences to ``2e-4`` to ``7e-4``. Without friction between
   the pusher and the box, all adjoints agree to ``5e-5``.

   The cause is not a missing term. The vertical friction of the pusher and
   the ground's normal rows under the back of the box act on the same point,
   so the linearized solve does not set how they share the load. Each split
   gives a different ground friction budget, and so a different velocity. The
   forward's split comes from the path of its sweeps from their start, and a
   fixed-point linearization cannot see that path. The damping and
   ``implicit_refinement`` only select one split. With world diagnostics, the
   implicit adjoint sets ``DifferentiableDiagnostics.IMPLICIT_UNDETERMINED`` on
   such a world (worlds with at most 128 active rows). ``implicit_error`` is
   about ``0.07`` there, below the real error.

   ``DifferentiableOptions(redundant_split="path")`` (opt-in) takes the split
   from the path. After the first sweep from zero, in which the pusher's
   friction pair slides, the sweeps keep one linear combination of the
   impulses constant. The option tapes the first ``path_sweeps`` sweeps
   (default 1) and adds the condition that this combination keeps its value
   from their result. On one step of the example (step 15) the derivative of
   the box velocity in the pusher force is then 0.011355 with
   ``implicit_regularization=0`` or ``implicit_refinement=2`` (executed
   derivative and central differences 0.011368; the default split gives
   0.010230), and 0.011253 with the default damping. Over the example's 30
   steps the force gradient is 1.5 % to 1.8 % off central differences (the
   default split 10.8 %, the unrolled adjoint 2e-4 to 9e-4). Most of the rest
   is the forward's drift along the split at 32 iterations: at 128 iterations
   the option is 0.3 % to 0.5 % off. With a pusher force of 6 N the sweeps
   keep the combination only after about 10 to 16 sweeps: with the default
   ``path_sweeps`` such worlds keep the default split and are flagged
   ``REDUNDANT_SPLIT``; ``path_sweeps=16`` resolved 18 of 20 steps there. The
   option keeps a dense Delassus matrix with its adjoint and costs
   ``path_sweeps`` taped sweeps per step. Use the unrolled adjoint where it
   does not resolve a world. A larger ``path_sweeps`` is not better on every
   world: with the pusher raised so that the option falls back in most steps,
   ``path_sweeps=16`` with ``implicit_refinement=2`` was 11.7 % off the
   unrolled adjoint, against 10.8 % for the default split with the same
   refinement.

Friction patches between two moving bodies
   With friction anchors, a region between two moving bodies has its friction
   locations at the edges of the contact footprint. By default the derivative
   moves each location with the midpoint of the two bodies. For a small box
   that slides on a larger box, the locations move with the small box. The
   midpoint model then makes the yaw rate's derivative in the position about
   40 times too large after one step, and the ``shape_material_mu`` gradient
   about 10 % too small after 8 steps, with every adjoint.
   ``DifferentiableOptions(patch_location_derivative="face_edge")`` moves a
   location on the edge of one box face and inside the other box's face with
   the first box. ``"overlap"`` derives each location between two parallel box
   faces from the corners of the faces' overlap at its end: a corner of one
   face moves with its box, and a point where an edge of each face crosses
   follows both edges (an overhang, offset equal boxes, a box that tips onto
   the other box's edge). Locations it cannot map keep the ``"face_edge"``
   rule. Other shapes keep the midpoint.

Box stacks
   Most of the error on two-box stacks does not come from the friction
   locations. It comes from the normal rows' contact points, which stay fixed
   to each body unless ``contact_geometry_derivatives=True``: for a large box
   on a small box, the points are the small box's corners, and they do not
   move with the large box. With the unrolled adjoint,
   ``contact_geometry_derivatives=True`` and
   ``patch_location_derivative="overlap"``, the initial-velocity gradient
   after 4 steps at 60 Hz agreed with central differences to ``1.3e-3`` or
   better, and the ``shape_material_mu`` gradient to ``1.8e-3`` or better, on
   a small box sliding on a larger one, a large box on a small one, a small box
   that moves with the larger box, offset equal boxes and a small box that
   overhangs the larger box's edge. The parallel faces of these stacks tie
   as reference face. With ``"overlap"``, the face whose contact points lie
   nearer its center turns the normal, and the other box's points slide on
   it. With the held normal of the other settings, the same stacks were 2 %
   to 71 % off. Without contact geometry derivatives a
   large box on a small one, offset equal boxes and the overhang were 36 % to
   117 % off; the small box sliding on a larger one and the small box that
   moves with it were within ``6e-4`` without them. On one other scene, a small
   box turned 0.4 rad that overhangs a larger box and spins, the
   initial-velocity gradient agreed to ``4.3e-4`` and the
   ``shape_material_mu`` gradient to ``8.9e-3`` (the default and
   ``"face_edge"`` were 15 % to 116 % off). Other stacks, such as three boxes,
   were not tested. The implicit adjoint stays 1.4e-2 to
   18 % off on these stacks (redundant contacts). Three conditions remain:
   the forward must converge (at the default 12 iterations a large box on a
   small one and a small box moving with the larger one are not converged,
   and the result jumps when a tie between the footprint's corners changes
   which contact carries a friction location); a stack of aligned equal boxes
   has such ties in every step, so its central differences are not smooth;
   and once a tipping box opens and closes contacts (``CONTACT_EVENT``), the
   gradient is that of one side of the event (an overhang after 6 steps,
   about 8 %).

Barrier bias
   The barrier adjoint smooths the contacts with ``barrier_energy``. With the
   default ``1e-5`` J, the gradient was 15 % to 25 % off for mass, inertia and
   pose, up to 71 % off for a 10-link cable on the ground and up to 44 % off
   for a three-link arm that holds a part. With ``1e-9`` J, the cable and the
   grasp were within 1.3 %.

Redundant contacts
   With four coplanar contacts and point friction, the implicit adjoint was
   2.5 % to 4.4 % off and the barrier adjoint up to 27 % off. The normal loads
   of the corners are redundant, and each corner's friction bound follows its
   load, so the split that the solve returns moves the body. The
   complementarity conditions do not fix this split. The default implicit
   adjoint takes the minimum-norm derivative of the split, which is not the
   derivative of the forward.
   ``DifferentiableOptions(redundant_split="sweep")`` adds the condition that
   the serial sweeps keep. On sliding and spinning boxes it gave the gradient
   of the unrolled adjoint (relative difference 1e-6 to 5e-6). It applies to
   worlds with point friction and at most 128 active rows. A world where the
   condition does not hold (for example, a normal row that the sweeps set to
   zero and then load again) keeps the minimum-norm derivative. Set
   ``world_diagnostics=True`` to see the flags
   ``DifferentiableDiagnostics.SWEEP_SPLIT`` and
   ``DifferentiableDiagnostics.REDUNDANT_SPLIT``.
   ``redundant_split="path"`` gives the same gradients on these boxes and also
   covers friction anchors and sticking friction pairs (see "Friction that
   changes a normal load").
   The barrier adjoint does not take ``"path"``; it takes ``"sweep"``
   (below).

   ``"min_norm"`` stays the default because ``"sweep"`` is not more accurate
   on every scene. Over ten point-friction scenes at the default 12
   iterations and damping, ``"sweep"`` was much closer to central
   differences on a sliding box, a box on a slope, a yawed box and two
   worlds of boxes (for example 0.5 % against 4.4 % on the two worlds). It
   changed nothing on a resting box and a squeezed box (no sliding pair, or
   the condition does not hold). But on a lopsided box and on the slope its
   position gradient was 12 % to 14 % farther from differences than the
   minimum-norm one, on a pushed box its force gradient was 5 % farther, and
   on stacks it was the same as ``"min_norm"``. These losses come from the
   damping, which the minimum-norm split partly cancels: with
   ``implicit_refinement=2`` as well, ``"sweep"`` equalled the unrolled
   adjoint on every scene where it applied. It cost 0 % to 12 % more backward
   time (about 5 % on most scenes, CPU).
   Use ``redundant_split="sweep"`` with ``implicit_refinement=2`` for boxes
   and other flat faces that slide on point friction when the forward
   converges. Keep ``"min_norm"`` (or use the unrolled adjoint) where the
   forward stops short of its fixed point, as for a body that pushes
   another: there neither choice is close.

   The barrier adjoint takes ``redundant_split="sweep"`` too. Its own split
   is set by the small barrier terms, so its solution can carry a split
   other than the forward's (on a lopsided box 30 % to 90 % away), and its
   derivative takes the split's change from the same terms. With
   ``"sweep"`` both the barrier solve and its derivative keep the forward's
   split instead. On single boxes (sliding, on a slope, yawed, lopsided, two
   worlds) at 12 iterations, the barrier gradient went from 2.0 % to 7 % off
   the unrolled adjoint to 0.8 % to 1.8 % with the default energy, and from
   6 % to 81 % off to 0.01 % to 0.03 % with ``barrier_energy=1e-9``. On
   stacks of boxes and on a pushed box it was worse in some settings (a box
   on a box at 12 iterations: 16 % against 13 % off with the default
   energy), so the barrier keeps its own split by default.

Patch placement
   A friction patch against static geometry puts each anchor at the midpoint
   of the two surface points. When the body tilts, the build also moves the
   anchors onto the line through the center of mass and splits the friction
   budget by the lever rule. The step differentiates these placements. Before
   it did, a box that sticks was 8 % off in the height gradient after one
   step, and soft contacts with patch friction were 2 % to 9 % off with all
   adjoints. The barrier adjoint keeps the budget split constant, and so do
   all adjoints with ``friction_patch_limit_surface="ellipsoid"``. On a soft
   box (``contact_hertz=10``) that slides and turns for six steps, the
   barrier adjoint is 0.6 % off (1.7 % to 2.2 % on other soft boxes). The
   other adjoints are within 0.15 % there. With the ellipsoid, the unrolled
   adjoint was within 5e-4 on a box with an off-center mass.

Friction anchors with warm start
   With the unrolled adjoint, friction anchors (``friction_anchor_beta=0.2``)
   and ``contact_warmstart=True``, the error was 6 % to 14 %. The unrolled
   adjoint holds the seeds of the friction anchors constant.

Episode resets
   :meth:`~newton.solvers.SolverSteel.reset` does not cut the gradient. If you
   write reset coordinates into a state and record more steps on the same
   tape, the gradient goes back into the old episode. Use
   :meth:`~newton.solvers.SolverSteel.reset_state` inside the tape. It stops
   the gradient at the reset for the selected worlds.

Recommended settings
--------------------

1. Use the default options first:
   ``SolverSteel(model, differentiable=True)``. This gives the implicit
   adjoint on the production forward with ``implicit_refinement=0``. Its cost
   does not increase with the iteration count. Use enough iterations for a
   converged forward. Set ``DifferentiableOptions(world_diagnostics=True)``
   and read :meth:`~newton.solvers.SolverSteel.differentiable_diagnostics`
   to see ``forward_residual`` and the flags of each world.
2. If the iteration count is low, or if the implicit gradient disagrees with
   central differences, use the unrolled adjoint on the production forward:

   .. code-block:: python

      options = newton.solvers.steel.DifferentiableOptions(pgs_adjoint="unrolled", forward="production")
      solver = newton.solvers.SolverSteel(model, iterations=32, differentiable=True, differentiable_options=options)

   The forward stays the default step. The backward replays its sweeps from
   the same starting impulses, with the contact warm start, and
   differentiates them as executed. With 4 iterations, the error decreased
   from 0.72 to ``3.8e-3``. The cost increases with the iteration count. In
   the ``steel_diff_push`` example on CPU, one training iteration took 0.40 s,
   against 0.25 s with the implicit adjoint. This mode requires
   ``solve_mode="serial"``, ``articulated_contact_response="immediate"``,
   ``update_mass_matrix_interval=1``, ``parallel_tree=False``, no Nesterov
   momentum (the default ``None`` gives plain sweeps here), no contact torsion,
   ``velocity_limit_mode="stateless"`` with velocity limits, and
   ``forward_residual_policy="flag"``.
3. On converged solves, set ``implicit_refinement=2`` to remove the damping
   bias, for example for impacts. Keep the default 0 on unconverged solves
   if you keep the implicit adjoint.
4. ``pgs_adjoint="unrolled"`` without ``forward="production"`` selects the
   mirrored forward. It runs plain sweeps of its own and is not the default
   step. It accepts ``contact_warmstart=True`` with a contact matching
   pipeline, but not with friction anchors.
5. For many worlds, set ``world_diagnostics=True`` and
   ``zero_nonfinite_adjoints=True``. Then one diverged world does not put NaN
   into the gradients of the batch.
6. Use :meth:`~newton.solvers.SolverSteel.reset_state` for episode resets
   inside a tape.
7. Do not use the barrier adjoint for accurate gradients unless you set a
   small ``barrier_energy``, such as ``1e-9``.
8. For policy learning over long horizons with impacts, use a smoothed
   gradient (see `Smoothed gradients through impacts`_).

Recommended settings for policy learning
----------------------------------------

The defaults above are for accurate gradients on single scenes. For policy
learning through the tape (for example SHAC-style training with many
worlds), these settings gave better gradients or a faster step. The numbers
are from a 2-link arm that pushes a box (1024 worlds, one 24 GB GPU, implicit
adjoint, production forward, 16 iterations). The defaults do not change.

.. code-block:: python

   options = newton.solvers.steel.DifferentiableOptions(
       forward="production",
       pgs_adjoint="implicit",
       implicit_regularization=1.0e-3,
       contact_bias_smoothing=1.0e-4,
       world_diagnostics=True,
       zero_nonfinite_adjoints=True,
       adjoint_truncation_estimate=False,
   )
   solver = newton.solvers.SolverSteel(
       model,
       deterministic=wp.DeterministicMode.RUN_TO_RUN,
       differentiable=True,
       differentiable_options=options,
   )

- ``adjoint_truncation_estimate=False``: the truncation estimate runs 18
  further sweeps per step with ``world_diagnostics``. Without it, the taped
  forward took 2.8 ms per step instead of 7.0 ms (2.5x faster). The forward,
  the gradients and the other diagnostics do not change. Only
  ``ADJOINT_TRUNCATED`` is not set.
- ``implicit_regularization=1e-3``: with the default ``1e-2``, the largest
  per-world adjoint of a trained policy was 54. With ``1e-3`` it was 2.5,
  and the gradient of a 1024-world batch agreed better with the true
  gradient (cosine 0.05 against 0.51, no clip). Larger damping made it worse
  on this scene (``1e-1``: largest adjoint 1.2e4). A per-world clip of the
  adjoint at about 10 times the median norm of the step still helped.
- ``contact_bias_smoothing=1e-4``: resting boxes sit on the kink of the gap
  bias at zero gap (see `Check a gradient`_). Without smoothing, the
  gradient turns a height change of a resting box into a spin that the
  forward does not have. With ``1e-4`` the median relative error of the
  one-step Jacobian against central differences went from 9.7 to 0.015. The
  forward does not change.
- ``deterministic=wp.DeterministicMode.RUN_TO_RUN`` in the solver and in the
  collision pipeline: the taped production forward is then bitwise equal to
  the step with ``differentiable=False``, on every step. Without it, CUDA
  atomics change the last bits from run to run.
- ``forward="production"`` with the implicit or barrier adjoint: the forward
  is the default step, so a gradient method and a method that uses
  ``differentiable=False`` train on the same physics. On CUDA, the unrolled
  adjoint's production forward uses other kernels and is not bitwise equal
  to the default step.

Smoothed gradients through impacts
----------------------------------

A rollout with contacts is piecewise smooth in its inputs. Each impact,
release or stick-slip change starts a new piece. The step in which a pusher
reaches a box, or the corner on which a falling box lands, moves with the
inputs. Thus the loss has many small kinks and steps, and the hard gradient
(implicit, unrolled or refined) is the slope of one piece. For optimization,
the useful gradient is the gradient of the smoothed loss
``E[L(theta + sigma z)]``, with ``z`` a standard normal vector. Two opt-in
methods give a smoothed gradient. Neither changes the forward.

The barrier adjoint (one rollout, deterministic, biased)
   ``DifferentiableOptions(pgs_adjoint="barrier", barrier_energy=1e-3)``
   differentiates a log-barrier relaxation of each step's contacts in the
   backward only. A contact near its switch (closing, opening, or near the
   friction limit) gets a partial derivative of both sides. A larger
   ``barrier_energy`` smooths more and adds more bias. Add
   ``backward_contact_band`` to also give a gradient before contact (see
   :attr:`~newton.solvers.steel.DifferentiableOptions.backward_contact_band`).
   The bias is relative to the smoothed loss. The barrier smooths each step,
   not the loss, so no ``sigma`` matches it exactly.

Randomized smoothing (many rollouts, unbiased for the smoothed loss)
   :func:`~newton.solvers.steel.smoothed_gradient` samples ``theta + sigma z``
   in antithetic pairs. ``estimator="first_order"`` averages the tape
   gradients. It has low variance, but where the loss jumps inside ``sigma``
   it misses the jumps. ``estimator="zeroth_order"`` uses only the losses.
   It is unbiased for any loss, but its variance increases with the number
   of inputs and with ``1 / sigma^2``. ``estimator="both"`` gives the two
   estimates from the same samples, and ``bias_score`` tells when they
   disagree. The tape gradients of the barrier adjoint are a valid input to
   the first-order estimator: they have a lower variance and keep the
   barrier's bias.

Measured on CPU. The reference is the derivative of the Gaussian-smoothed
loss, from the forward on a fine grid. The numbers are over a sweep of
``theta`` (error: relative norm of the difference from the reference):

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Scene, input, ``sigma``
     - implicit (hard)
     - barrier ``1e-3``
     - note
   * - Pusher and box, constant force 1.2 N to 3.8 N, 0.3 N
     - correlation 0.91, error 45 %, wrong sign 15 %
     - correlation 0.996, error 17 %, wrong sign 4 %
     - 40 steps
   * - Same, 0.4 N to 1.2 N (late arrival), 0.1 N
     - error 520 %, wrong sign 21 %
     - error 135 %, wrong sign 0 %
     - barrier too large by about 2x
   * - Spinning box falls on the ground, drop height, 4 mm
     - correlation 0.12, error 250 %, wrong sign 22 %, peak 7.0
     - correlation 0.67, error 30 %, wrong sign 0 %, peak 1.3
     - 60 steps, several corner impacts
   * - Box that tips over or not, drop height, 1 cm
     - correlation 0.44
     - correlation 0.21
     - the loss jumps: use ``"zeroth_order"``
   * - Box dropped on a box, initial velocity 0.3 to 1.3 m/s, 0.05 m/s
     - correlation 0.03, peak 28
     - correlation 0.07, peak 37
     - the loss jumps; the barrier peak is larger than the hard one

The barrier adjoint does not bound the gradient in general. Its smaller peak
in the first three scenes is a measurement on those scenes.

In the pusher scene, Adam from 0.3 N (learning rate 0.1) with the implicit or
the unrolled gradient stayed near the start loss for 40 iterations (min 7.9e-3
and 8.5e-3; start 9.8e-3). With the barrier gradient the loss was below 1e-3
at iteration 21. With :func:`~newton.solvers.steel.smoothed_gradient`
(``sigma=0.1``, 4 pairs, 8 rollouts per iteration), the zeroth-order estimate
was below 1e-3 at iteration 24. The first-order estimate of the hard
gradients stayed at 7.1e-3, because the loss has small steps at each change
of the arrival step. At 0.5 N with 16 pairs, the first-order standard error
was 2.8e-3 with the implicit adjoint and 1e-4 with the barrier adjoint;
``bias_score`` was 0.1 and 5.7 (the barrier's bias).

``newton/tests/steel/test_differentiable_impact.py`` checks the
``CONTACT_EVENT`` flag, the sign of the barrier gradient in the pusher scene
and the optimization.

Example: a control sequence through contact
-------------------------------------------

The ``steel_diff_push`` example optimizes 30 pusher forces. A sphere on a
prismatic joint pushes a free box that slides on the ground. The loss is the
squared distance from the box to a target plus a small force penalty. The
gradient reaches the forces only through the contact between the pusher and
the box. Run it with:

.. code-block:: console

   python -m newton.examples steel_diff_push
   python -m newton.examples steel_diff_push --adjoint implicit

The rollout records only the control write, the solver step and the loss on
the tape. Collision detection runs outside the tape:

.. code-block:: python

   tape = wp.Tape()
   for k in range(steps):
       pipeline.collide(states[k], contacts)
       with tape:
           wp.launch(set_pusher_force, dim=1, inputs=[forces, k, controls[k].joint_f])
           solver.step(states[k], states[k + 1], controls[k], contacts, dt)
   with tape:
       wp.launch(push_loss, dim=steps, inputs=[states[-1].joint_q, forces, target_x, weight], outputs=[loss])
   tape.backward(loss)
   gradient = forces.grad.numpy()

``newton/tests/steel/test_differentiable_example.py`` runs the example on CPU
in a few seconds. It checks the gradient against central differences, the
decrease of the loss, and that the taped forward is bitwise equal to the
untaped default step.

Check a gradient
----------------

Compare the tape gradient with a central difference of an untaped rollout.
Use a direction ``d`` in the space of the inputs, for example the normalized
gradient or a random vector:

.. code-block:: python

   analytic = float(np.dot(gradient, d))
   loss_plus = rollout(inputs + eps * d)
   loss_minus = rollout(inputs - eps * d)
   fd = (loss_plus - loss_minus) / (2.0 * eps)

Use two or three values of ``eps``. If the central differences do not agree
with each other, the forward is not smooth at that point. Then the
comparison is not valid. Increase the iteration count or move away from the
contact event. A float32 rollout rounds the loss at approximately ``1e-7``
per step. Do not use an ``eps`` so small that this noise is larger than the
difference.

Two events are easy to cross with a normal ``eps`` near a resting contact.
Also compare one-sided differences, ``(rollout(inputs) - rollout(inputs -
eps * d)) / eps`` and the forward one; the gradient agrees with the side of
the nominal state:

- A contact that starts a step at zero gap. On the separated side the
  speculative contact closes the gap in that step (the normal velocity
  changes by ``-1/dt`` per metre of start height); on the overlapping side
  the position correction removes ``beta = 0.2`` of the overlap per step
  (``-beta/dt``). A central difference gives the mean of the two. The
  barrier adjoint also gives approximately the mean. Resting contacts settle
  on this kink, and the corners of a resting box end up a few nanometres on
  either side of it. The hard adjoints then give the corners different
  slopes, and the gradient turns a height change into a spin that neither
  side has (``d omega / d z`` up to 3e2 per second and metre on an 8 cm box,
  against zero for differences). ``contact_bias_smoothing=1e-4`` blends the
  two slopes over 0.1 mm of gap in the backward only, so rows on the kink get
  the mean slope; on an arm pushing a box (RL scene, 8192 world-steps) it
  brought the median relative error of the one-step Jacobian from 9.7 to
  0.015.
- A sliding contact that starts to stick, for example a ball that starts to
  roll. A change of ``3e-4`` m in the start height of a ball that slides at
  0.67 m/s changes its normal impulse enough to move the start of rolling to
  the next step. In that scene a central difference with that ``eps`` was 6
  times the gradient of a loss with respect to the start height, while
  differences with ``eps`` of ``3e-5`` or less, and the backward one-sided
  difference, agreed with it to 0.2 %.

The one-sided check is not always reliable. If the two one-sided
differences disagree with each other at every ``eps``, the nominal point
itself is on a small jump of the forward (for example, a tie in the contact
points of a box that is exactly aligned with the box under it). Then use
central differences.
