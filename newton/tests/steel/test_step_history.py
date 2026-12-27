# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import hashlib
import itertools
import unittest
import warnings
from unittest import mock

import numpy as np
import warp as wp

import newton
from newton._src.solvers.steel import step_history_worlds as _step_history_worlds
from newton._src.solvers.steel import vmm as _vmm
from newton._src.solvers.steel._testing import kernel_overrides
from newton.solvers import SolverBase, SolverSteel
from newton.tests.steel._fixtures import CONTACT_MAX, _build_four_bar, _heap
from newton.tests.steel.test_determinism import _build_contact_scene as _ant_scene
from newton.tests.unittest_utils import add_function_test, get_cuda_test_devices, get_test_devices

RUN_TO_RUN = wp.DeterministicMode.RUN_TO_RUN
DT = 0.005
WORLDS = 3

# Every row family a contact scene builds: drive, limit and velocity-limit rows beside the contact rows.
ROWS = {
    "drive_mode": "rows",
    "enable_joint_limits": True,
    "enable_joint_velocity_limits": True,
    "iterations": 8,
    "articulation_constraint_max": 256,
    "free_body_constraint_max": 256,
    "warn_constraint_overflow": False,
}
WARM = {**ROWS, "contact_warmstart": True}
LATEST = {"contact_matching": "latest"}
ARTICULATED = {"articulation_constraint_max": 256, "warn_constraint_overflow": False}
# Carried kinematics and delayed velocity terms on the world-local four-bars, so a restore can be masked.
FOUR_BAR_CARRY = {
    "iterations": 16,
    "enable_joint_limits": True,
    "friction_anchor_beta": 0.0,
    "reuse_kinematics": True,
    "velocity_terms_theta": 0.5,
    "warn_constraint_overflow": False,
}

CONTACT_CONFIGS = {
    "warm_start_anchors": ({**WARM, "velocity_iterations": 2}, {"contact_matching": "latest"}, {}),
    "sticky_torsion": (
        {**WARM, "contact_torsion_device": True, "articulation_constraint_max": 512},
        {"contact_matching": "sticky"},
        {"torsion": True, "observables": True},
    ),
    "keys_body_frame": (WARM, {"contact_matching": "latest", "contact_matching_sort": "keys"}, {}),
    "sticky_report": (
        WARM,
        {"contact_matching": "sticky", "contact_matching_body_frame": True, "contact_report": True},
        {},
    ),
    "colored_propagation": (
        {
            **WARM,
            "solve_mode": "colored",
            "articulated_contact_response": "propagation",
            "propagation_color_order": "rotating",
        },
        {"contact_matching": "latest"},
        {},
    ),
    "mass_interval": (
        {**WARM, "update_mass_matrix_interval": 3, "mass_solve": "articulated_body"},
        {"contact_matching": "latest"},
        {},
    ),
    "double_buffer": (
        {**WARM, "double_buffer": True, "update_mass_matrix_interval": 2},
        {"contact_matching": "latest"},
        {"warmup": 31},
    ),
    "compact_patches": ({**WARM, "friction_history_compact": True}, {"contact_matching": "latest"}, {}),
    "anchors_without_matching": (ROWS, {}, {}),
}


def _contact_scene(device, worlds=WORLDS, *, torsion=False, rigid_contact_max=None):
    """Per world: a driven three-link arm on the ground and free boxes dropped on it and on each other."""
    env = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(env)
    links = []
    for index in range(3):
        link = env.add_link(xform=wp.transform(wp.vec3(0.15 * index, 0.0, 0.06), wp.quat_identity()))
        env.add_shape_box(link, hx=0.07, hy=0.04, hz=0.04, cfg=newton.ModelBuilder.ShapeConfig(density=400.0))
        links.append(link)
    joints = [env.add_joint_free(links[0])]
    for parent, child in itertools.pairwise(links):
        joints.append(
            env.add_joint_revolute(
                parent,
                child,
                axis=newton.Axis.Z,
                parent_xform=wp.transform(wp.vec3(0.075, 0.0, 0.0), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(-0.075, 0.0, 0.0), wp.quat_identity()),
                limit_lower=-0.6,
                limit_upper=0.6,
                target_ke=20.0,
                target_kd=0.5,
            )
        )
    env.add_articulation(joints)
    rng = np.random.default_rng(5)
    for box in range(5):
        body = env.add_body(
            xform=wp.transform(
                wp.vec3(0.1 * (box % 3) + 0.01 * rng.standard_normal(), 0.08 * (box // 3), 0.2 + 0.11 * box),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), float(rng.uniform(0.0, 3.0))),
            )
        )
        env.add_shape_box(body, hx=0.04, hy=0.05, hz=0.04, cfg=newton.ModelBuilder.ShapeConfig(density=300.0, mu=0.7))
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    builder.replicate(env, worlds)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    if rigid_contact_max is not None:
        model.rigid_contact_max = rigid_contact_max
    model.joint_velocity_limit.fill_(8.0)
    joint_type = model.joint_type.numpy()
    revolute_coord = np.repeat(joint_type, np.diff(model.joint_q_start.numpy())) == newton.JointType.REVOLUTE
    revolute_dof = np.repeat(joint_type, np.diff(model.joint_qd_start.numpy())) == newton.JointType.REVOLUTE
    model.joint_target_q.assign(np.where(revolute_coord, 0.5, model.joint_target_q.numpy()).astype(np.float32))
    mode = np.where(revolute_dof, int(newton.JointTargetMode.POSITION), model.joint_target_mode.numpy())
    model.joint_target_mode.assign(mode.astype(np.int32))
    if torsion:
        model.steel.min_torsional_patch_radius.fill_(0.02)
        model.shape_material_friction_mode.fill_(int(newton.ShapeFrictionMode.SLIDING_TORSIONAL))
    return model


class _Sim:
    """A deterministic collide-and-step loop over two ping-pong states."""

    def __init__(self, model, solver_options, pipeline_options, *, observables=False, overrides=None, dt=DT):
        self.model = model
        self.dt = dt
        self.pipeline = (
            newton.CollisionPipeline(
                model, deterministic=RUN_TO_RUN, include_static_kinematic_pairs=True, **pipeline_options
            )
            if pipeline_options is not None
            else None
        )
        # Scenes that leave joint limits unset ignore them, and colored on CPU replays the serial sweep.
        solver_options = {"enable_joint_limits": False, **solver_options}
        with kernel_overrides(overrides or {}), warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="SolverSteel: solve_mode='colored' runs", category=newton.NewtonWarning
            )
            self.solver = SolverSteel(model, deterministic=RUN_TO_RUN, **solver_options)
        self.contacts = self.pipeline.contacts() if self.pipeline is not None else None
        self.states = [model.state(), model.state()]
        self.control = model.control()
        newton.eval_fk(model, model.joint_q, model.joint_qd, self.states[0])
        self.observables = None
        if observables:
            kinds = {SolverBase.ObservableKind.CONTACT_F, SolverBase.ObservableKind.BODY_PARENT_F}
            self.observables = self.solver.observables(kinds, contacts=self.contacts)
        self.tick = 0

    def step(self):
        state_in, state_out = self.states[self.tick % 2], self.states[(self.tick + 1) % 2]
        state_in.clear_forces()
        if self.pipeline is not None:
            self.pipeline.collide(state_in, self.contacts)
        self.solver.step(state_in, state_out, self.control, self.contacts, self.dt, observables=self.observables)
        self.tick += 1

    def digest(self):
        state = self.states[self.tick % 2]
        h = hashlib.sha256()
        for array in (state.body_q, state.body_qd, state.joint_q, state.joint_qd):
            h.update(array.numpy().tobytes())
        if self.observables is not None:
            # Slots past the contact count keep whatever an earlier step wrote.
            count = int(self.contacts.rigid_contact_count.numpy()[0])
            h.update(self.observables.contact_f.numpy()[:count].tobytes())
            h.update(self.observables.body_parent_f.numpy().tobytes())
        return h.hexdigest()

    @property
    def state_in(self):
        """The State the next step reads."""
        return self.states[self.tick % 2]

    def run(self, steps):
        digests = []
        for _ in range(steps):
            self.step()
            digests.append(self.digest())
        return digests

    def save_state(self):
        return self.tick, [
            {name: array.numpy().copy() for name, array in _state_arrays(s).items()} for s in self.states
        ]

    def load_state(self, saved):
        self.tick, values = saved
        for state, arrays in zip(self.states, values, strict=True):
            for name, array in _state_arrays(state).items():
                array.assign(arrays[name])


def _state_arrays(state):
    return {
        name: getattr(state, name)
        for name in ("body_q", "body_qd", "joint_q", "joint_qd")
        if getattr(state, name) is not None
    }


def _check_carried_buffers(test, sim, sentinel, warmup=21, steps=3):
    # After an odd step count, the first replayed step of a mass interval of 2 reads the kept factors.
    sim.run(warmup)
    history = sim.solver.step_history(sim.pipeline)
    excluded = {array.ptr for array in _reachable_arrays(sim.model, "model").values()}
    arrays = _reachable_arrays(sim.solver, "solver", excluded)
    arrays.update(_reachable_arrays(sim.pipeline._contact_matcher, "matcher", excluded))
    held = {field.name: field.live(sim.solver) for field in history._fields}
    sim.solver.save_step_history(history, state=sim.state_in)
    saved = sim.save_state()
    before = {path: array.numpy().copy() for path, array in arrays.items()}
    reference = sim.run(steps)
    after = {path: array.numpy().copy() for path, array in arrays.items()}

    def replay(stale=None):
        for path, array in arrays.items():
            array.assign(before[path])
        sim.load_state(saved)
        sim.solver.restore_step_history(history, state=sim.state_in)
        if stale is not None:
            arrays[stale].assign(after[stale])
        return sim.run(steps)

    test.assertEqual(replay(), reference)
    # The check sees a history buffer left stale.
    test.assertNotEqual(replay(next(path for path, array in arrays.items() if array is held[sentinel])), reference)
    written = [
        path
        for path, array in arrays.items()
        if before[path].tobytes() != after[path].tobytes()
        and not any(_overlaps(array, other) for other in held.values())
    ]
    test.assertTrue(written)
    carried = [path for path in written if replay(path) != reference]
    test.assertEqual(carried, [], "the steps carry these arrays, which the history does not hold")


def _reachable_arrays(root, path, excluded=frozenset()):
    """Every non-empty ``wp.array`` reachable through the newton objects, dicts and sequences under ``root``."""
    found, visited = {}, set()

    def visit(value, path):
        if isinstance(value, wp.array):
            if value.ptr and value.size and value.ptr not in excluded and all(value is not a for a in found.values()):
                found[path] = value
            return
        if id(value) in visited or isinstance(value, (newton.State, newton.Control, newton.Contacts)):
            return
        if isinstance(value, dict):
            items = list(value.items())
        elif isinstance(value, (list, tuple)):
            items = list(enumerate(value))
        elif (type(value).__module__ or "").startswith("newton") and hasattr(value, "__dict__"):
            items = list(vars(value).items())
        else:
            return
        visited.add(id(value))
        for key, item in items:
            visit(item, f"{path}.{key}")

    visit(root, path)
    return found


def _overlaps(a, b):
    return a.ptr < b.ptr + b.capacity and b.ptr < a.ptr + a.capacity


def _read_state(state):
    return {name: array.numpy().copy() for name, array in _state_arrays(state).items()}


def _outputs(sim, steps):
    """Step ``steps`` times and return each step's output state."""
    outputs = []
    for _ in range(steps):
        sim.step()
        outputs.append(_read_state(sim.state_in))
    return outputs


def _state_rows(model):
    """The world of each row of the state arrays."""
    body = model.body_world.numpy()
    coord = np.repeat(model.joint_world.numpy(), np.diff(model.joint_q_start.numpy()))
    dof = np.repeat(model.joint_world.numpy(), np.diff(model.joint_qd_start.numpy()))
    return {"body_q": body, "body_qd": body, "joint_q": coord, "joint_qd": dof}


def _check_replay(test, sim, warmup, steps, pipeline=True):
    """Save after ``warmup`` steps, run ``steps``, restore, rerun them; a run without the restore must diverge."""
    sim.run(warmup)
    history = sim.solver.step_history(sim.pipeline if pipeline else None)
    sim.solver.save_step_history(history, state=sim.state_in)
    saved = sim.save_state()
    test.assertEqual(sim.solver.step_history_mismatches(history), {})
    reference = sim.run(steps)
    test.assertTrue(sim.solver.step_history_mismatches(history))
    sim.load_state(saved)
    sim.solver.restore_step_history(history, state=sim.state_in)
    test.assertEqual(sim.solver.step_history_mismatches(history), {})
    test.assertEqual(sim.run(steps), reference)
    # The state alone does not replay: the history is what the steps carry.
    sim.load_state(saved)
    test.assertNotEqual(sim.run(steps), reference)
    return history


def test_restore_replays_contact_scenes(test, device):
    """Repeat the steps after a save bit for bit, across contact matching, warm start, patches and propagation."""
    for name, (options, pipeline_options, scene) in CONTACT_CONFIGS.items():
        with test.subTest(name):
            if scene.get("torsion") and not wp.get_device(device).is_cuda:
                test.skipTest("device contact torsion needs CUDA")
            model = _contact_scene(device, torsion=scene.get("torsion", False))
            sim = _Sim(model, options, pipeline_options, observables=scene.get("observables", False))
            _check_replay(test, sim, scene.get("warmup", 30), 6)


def test_restore_replays_sleeping_islands(test, device):
    """Replay islands falling asleep and waking, with the latched contact forces of the sleeping ones."""
    model = _heap(device, nx=3, ny=3, nz=2)
    options = {"contact_warmstart": True, "enable_sleeping": True, "sleep_quiet_time": 0.05, "iterations": 16}
    sim = _Sim(model, options, {"contact_matching": "sticky"}, observables=True)
    sim.run(150)
    asleep = sim.solver._sleeping.body_awake.numpy() == 0
    test.assertTrue(asleep.any())
    # A push wakes one world's boxes during the replayed steps.
    force = np.zeros((model.body_count, 6), dtype=np.float32)
    force[int(np.flatnonzero(asleep)[0]), 0] = 2.0
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    saved = sim.save_state()

    def run():
        digests = sim.run(3)
        sim.states[sim.tick % 2].body_f.assign(force)
        state_in, state_out = sim.states[sim.tick % 2], sim.states[(sim.tick + 1) % 2]
        sim.pipeline.collide(state_in, sim.contacts)
        sim.solver.step(state_in, state_out, sim.control, sim.contacts, DT, observables=sim.observables)
        sim.tick += 1
        return [*digests, sim.digest(), *sim.run(6)]

    reference = run()
    test.assertFalse(np.array_equal(sim.solver._sleeping.body_awake.numpy() == 0, asleep))
    sim.load_state(saved)
    sim.solver.restore_step_history(history)
    test.assertEqual(run(), reference)


def test_restore_replays_articulated_scenes(test, device):
    """Replay carried kinematics, delayed velocity terms, rod momenta and Dahl history, and loop closures."""
    latest = {"contact_matching": "latest"}
    configs = {
        "carried_kinematics": (
            _contact_scene(device),
            {"iterations": 8, "reuse_kinematics": True, "velocity_terms_theta": 0.5, "drive_stiffness_theta": 0.5},
            1.0 / 200.0,
            {},
        ),
        "rod_carried": (
            _rod(device, inextensible=True),
            {"articulated_contact_response": "propagation", "iterations": 16},
            1.0 / 240.0,
            {},
        ),
        "rod_dahl": (_rod(device, inextensible=False), {"iterations": 16}, 1.0 / 240.0, {}),
        # Warm start seeds each step's loop-closure rows with the last step's closure impulses.
        "warm_loop_closures": (
            _four_bars(device),
            {"articulated_contact_response": "propagation", "contact_warmstart": True, "iterations": 4},
            DT,
            latest,
        ),
    }
    for name, (model, options, dt, pipeline_options) in configs.items():
        with test.subTest(name):
            sim = _Sim(
                model,
                {"articulation_constraint_max": 256, "warn_constraint_overflow": False, **options},
                pipeline_options,
                dt=dt,
            )
            _check_replay(test, sim, 20, 6)


def test_restore_replays_virtual_memory_patches(test, device):
    """Replay friction patches held in virtual memory, also after the buffer grew between save and restore."""
    if not _vmm.is_vmm_supported(wp.get_device(device)):
        test.skipTest("CUDA virtual memory management is not supported on this device")
    model = _contact_scene(device, worlds=8, rigid_contact_max=400000)
    overrides = {
        "virtual_memory_min_worlds": 0,
        "virtual_memory_patch_min_worlds": 0,
        "virtual_memory_initial_rows": 16,
        "virtual_memory_row_block": 32,
    }
    options = {**WARM, "free_body_constraint_max": 512, "virtual_memory_buffers": True, "virtual_memory_growth": "sync"}
    with warnings.catch_warnings():
        # Patch virtual memory is the subject; the matrix-free rows of this small scene stay dense.
        warnings.filterwarnings("ignore", message="SolverSteel matrix-free VMM buffers", category=newton.NewtonWarning)
        sim = _Sim(model, options, {"contact_matching": "latest", "rigid_contact_max": 400000}, overrides=overrides)
    patches = sim.solver._friction_patches
    test.assertTrue(sim.solver.virtual_memory_stats()["patch_vmm_enabled"])
    test.assertLess(patches._active_capacity, patches.capacity)
    history = _check_replay(test, sim, 30, 6)
    saved = sim.save_state()
    sim.solver.save_step_history(history)
    reference = sim.run(6)
    patches.ensure_capacity(2 * patches._active_capacity)
    sim.load_state(saved)
    sim.solver.restore_step_history(history)
    test.assertEqual(sim.run(6), reference)


def test_restore_replays_under_graph_capture(test, device):
    """Save and restore from captured graphs between captured steps."""
    model = _contact_scene(device)
    sim = _Sim(model, {**WARM, "update_mass_matrix_interval": 2}, {"contact_matching": "sticky"})
    sim.run(20)
    history = sim.solver.step_history(sim.pipeline)
    with wp.ScopedCapture(device=device) as capture:
        sim.step()
        sim.step()
    steps = capture.graph
    with wp.ScopedCapture(device=device) as capture:
        sim.solver.save_step_history(history)
    save = capture.graph
    with wp.ScopedCapture(device=device) as capture:
        sim.solver.restore_step_history(history)
    restore = capture.graph
    sim.tick = 20
    wp.capture_launch(save)
    saved = sim.save_state()
    reference = []
    for _ in range(4):
        wp.capture_launch(steps)
        reference.append(sim.digest())
    sim.load_state(saved)
    wp.capture_launch(restore)
    replay = []
    for _ in range(4):
        wp.capture_launch(steps)
        replay.append(sim.digest())
    test.assertEqual(replay, reference)


def test_restore_membership_and_bindings(test, device):
    """Replay selected worlds after detaching a payload and reusing its slot."""
    env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(3):
        env.add_shape_sphere(env.add_body(), radius=0.1)
    env.add_joint_d6(0, 1, collision_filter_parent=False)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(env, 2)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model, local_d6="ordered", articulated_contact_response="propagation", friction_anchor_beta=0.0
    )
    state, out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    rows = model.joint_articulation.numpy() < 0
    pairs = np.column_stack((model.joint_parent.numpy(), model.joint_child.numpy()))
    pairs[rows, 1] += 1
    targets = wp.array(pairs, dtype=wp.vec2i, device=device)
    attached = solver.set_local_joint_endpoints(state, targets)
    test.assertTrue(attached.numpy()[rows].all())
    active = wp.ones(model.articulation_count, dtype=bool, device=device)
    bodies = solver.set_articulation_activity(state, active)
    history = solver.step_history()
    solver.save_step_history(history)
    forces = np.zeros((6, 6), dtype=np.float32)
    forces[::3, 0] = 1.0
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    original = out.body_qd.numpy().copy()
    test.assertGreater(original[2, 0], 0.0)

    active.assign(np.array([True, True, False] * 2))
    solver.set_articulation_activity(state, active)
    pairs[rows, 1] -= 1
    targets.assign(pairs)
    solver.set_local_joint_endpoints(state, targets)
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    edited = out.body_qd.numpy().copy()
    test.assertGreater(edited[4, 0], 0.0)

    mask = wp.array([True, False, False], dtype=bool, device=device)
    solver.restore_step_history(history, world_mask=mask)
    np.testing.assert_array_equal(bodies.numpy(), [1, 1, 1, 1, 1, 0])
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    test.assertEqual(out.body_qd.numpy().tobytes(), np.vstack((original[:3], edited[3:])).tobytes())
    solver.restore_step_history(history)
    test.assertEqual(solver.step_history_mismatches(history), {})
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    test.assertEqual(out.body_qd.numpy().tobytes(), original.tobytes())


def test_owned_matcher_history(test, device):
    """Save the matcher that generates the solver's own contacts."""
    model = _contact_scene(device)
    pipeline = newton.CollisionPipeline(model, deterministic=RUN_TO_RUN, **LATEST)
    sim = _Sim(model, {**WARM, "collision_pipeline": pipeline}, None)
    history = _check_replay(test, sim, 30, 6)
    test.assertIn("contact_matcher.prev_count", history.buffer_names)
    test.assertIn("warm_start.contact_art_a", history.buffer_names)
    test.assertIn("warm_start.contact_art_b", history.buffer_names)


def test_masked_restore_selects_worlds(test, device):
    """Restore one world of an articulated scene: it replays, and the other worlds keep their own trajectory."""
    model = _four_bars(device)
    rows = _state_rows(model)
    for gap in (4, 5):
        # An odd gap restores into the other ping-pong State than the one the save was given.
        with test.subTest(gap=gap):
            sim = _Sim(model, FOUR_BAR_CARRY, None)
            sim.run(10)
            history = sim.solver.step_history()
            test.assertTrue(history.world_maskable)
            sim.solver.save_step_history(history, state=sim.state_in)
            saved = _read_state(sim.state_in)
            sim.run(gap)
            continued = sim.save_state()
            following = _outputs(sim, 5)
            original = _Sim(model, FOUR_BAR_CARRY, None)
            original.run(10)
            replayed_original = _outputs(original, 5)

            sim.load_state(continued)
            for name, array in _state_arrays(sim.state_in).items():
                merged = array.numpy()
                merged[rows[name] == 0] = saved[name][rows[name] == 0]
                array.assign(merged)
            world_mask = np.zeros(WORLDS + 1, dtype=bool)
            world_mask[0] = True
            sim.solver.restore_step_history(
                history, world_mask=wp.array(world_mask, dtype=wp.bool, device=device), state=sim.state_in
            )
            for own, other, current in zip(replayed_original, following, _outputs(sim, 5), strict=True):
                for name, values in current.items():
                    selected = rows[name] == 0
                    np.testing.assert_array_equal(values[selected], own[name][selected])
                    np.testing.assert_array_equal(values[~selected], other[name][~selected])


def test_restore_carries_kinematics_into_either_state(test, device):
    """Carry the saved kinematics into either ping-pong State, alike for a full restore and an all-world mask."""
    model = _four_bars(device)
    sim = _Sim(model, FOUR_BAR_CARRY, None)
    sim.run(10)
    history = sim.solver.step_history()
    with test.assertRaisesRegex(ValueError, "state="):
        sim.solver.save_step_history(history)
    sim.solver.save_step_history(history, state=sim.state_in)
    with test.assertRaisesRegex(ValueError, "state="):
        sim.solver.restore_step_history(history)
    saved, tick = _read_state(sim.state_in), sim.tick
    test.assertTrue(history.buffers["kinematics.valid"].numpy().all())
    reference = sim.run(6)
    all_worlds = wp.ones(WORLDS + 1, dtype=wp.bool, device=device)
    restored = sim.solver.step_history()
    results = {}
    for shift, world_mask in itertools.product((0, 1), (None, all_worlds)):
        sim.run(3)
        # A shift of one writes the saved contents into the other State, which the next step then reads.
        sim.tick = tick + shift
        for name, array in _state_arrays(sim.state_in).items():
            array.assign(saved[name])
        sim.solver.restore_step_history(history, world_mask=world_mask, state=sim.state_in)
        mismatches = set(sim.solver.step_history_mismatches(history))
        test.assertEqual(mismatches, {"kinematics.published_token"} if shift else set())
        # The next step reuses the carried kinematics: its input State is the one they are published for.
        published = sim.solver._fk_id_published_token.numpy()[0]
        test.assertEqual(published, sim.solver._fk_id_state_token(sim.state_in))
        sim.solver.save_step_history(restored, state=sim.state_in)
        results.setdefault(shift, []).append({name: a.numpy().copy() for name, a in restored.buffers.items()})
        test.assertEqual(sim.run(6), reference)
    for full, masked in results.values():
        test.assertEqual(full.keys(), masked.keys())
        for name, values in full.items():
            np.testing.assert_array_equal(values, masked[name], err_msg=name)
    # A captured restore checks the saved kinematics against the State the latest save was given.
    sim.tick = 0
    sim.solver.save_step_history(history, state=sim.states[1])
    with wp.ScopedCapture(device=device) as capture:
        sim.solver.restore_step_history(history, state=sim.states[0])
    for source, carried in ((sim.states[1], True), (sim.states[0], False)):
        sim.tick = 0
        sim.run(1)
        sim.solver.save_step_history(history, state=source)
        saved_valid = history.buffers["kinematics.valid"].numpy()
        test.assertTrue(saved_valid.all())
        sim.solver._fk_id_valid.fill_(0 if carried else 1)
        wp.capture_launch(capture.graph)
        expected = saved_valid if carried else np.zeros_like(saved_valid)
        np.testing.assert_array_equal(sim.solver._fk_id_valid.numpy(), expected)


def test_masked_restore_rejects_shared_history(test, device):
    """A masked restore of mass factors kept between refreshes, which every world shares, raises."""
    options, pipeline_options, _scene = CONTACT_CONFIGS["mass_interval"]
    sim = _Sim(_contact_scene(device), options, pipeline_options)
    sim.run(5)
    history = sim.solver.step_history(sim.pipeline)
    test.assertFalse(history.world_maskable)
    sim.solver.save_step_history(history)
    mask = wp.zeros(WORLDS + 1, dtype=wp.bool, device=device)
    with test.assertRaisesRegex(ValueError, "world-local"):
        sim.solver.restore_step_history(history, world_mask=mask)
    # Contact history alone merges per world.
    sim = _Sim(_contact_scene(device), WARM, LATEST)
    sim.run(5)
    history = sim.solver.step_history(sim.pipeline)
    test.assertTrue(history.world_maskable)
    sim.solver.save_step_history(history)
    mask = wp.array([False, True, False, True], dtype=wp.bool, device=device)
    with test.assertRaisesRegex(ValueError, "global entry"):
        sim.solver.restore_step_history(history, world_mask=mask)


# Contact configurations whose history splits by world: no mass factors kept between refreshes, matching on
# sorted contacts, the full friction-patch history.
BRANCH_CONFIGS = {
    name: config
    for name, config in CONTACT_CONFIGS.items()
    if name in ("warm_start_anchors", "sticky_torsion", "sticky_report", "colored_propagation")
}
BRANCH_WORLDS = 4
# Revolute targets [rad] before and after the branch step, per world; world 2 branches from world 1.
SOURCE_TARGET, OTHER_TARGET, BRANCH_TARGET = 0.5, 0.1, -0.3


def _set_arm_targets(sim, per_world):
    model = sim.model
    joint_type = model.joint_type.numpy()
    starts = model.joint_q_start.numpy()
    coord_world = np.repeat(model.joint_world.numpy(), np.diff(starts))
    revolute = np.repeat(joint_type, np.diff(starts)) == newton.JointType.REVOLUTE
    targets = model.joint_target_q.numpy().copy()
    for world, value in enumerate(per_world):
        targets[revolute & (coord_world == world)] = value
    sim.control.joint_target_q.assign(targets)


def _copy_world_rows(state, source, target, rows):
    """Write the source world's rows of each state array into the target world's rows."""
    for name, array in _state_arrays(state).items():
        values = array.numpy()
        values[rows[name] == target] = values[rows[name] == source]
        array.assign(values)


def _branch_outputs(model, config, branch, steps=8, warmup=24, capture=False):
    """World 2 runs other actions, then takes world 1's state (and history with ``branch="history"``).

    With ``capture``, the steps after the branch replay two-step CUDA graphs captured before it, and with
    ``branch="captured"`` the restore replays a graph too.
    """
    options, pipeline_options, scene = config
    sim = _Sim(model, options, pipeline_options, observables=scene.get("observables", False))
    history = sim.solver.step_history(sim.pipeline)
    # The reference gives world 2 world 1's actions from the start.
    prefix = [SOURCE_TARGET, SOURCE_TARGET, SOURCE_TARGET if branch == "replay" else OTHER_TARGET, OTHER_TARGET]
    _set_arm_targets(sim, prefix)
    sim.run(warmup)
    graph = None
    if capture:
        with wp.ScopedCapture(device=model.device) as scoped:
            sim.step()
            sim.step()
        graph = scoped.graph
        sim.tick = warmup
    if branch != "replay":
        sim.solver.save_step_history(history, state=sim.state_in)
        _copy_world_rows(sim.state_in, 1, 2, _state_rows(model))
        if branch == "history":
            source = np.array([-1, -1, 1, -1], dtype=np.int32)
            sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
        elif branch == "captured":
            # A first restore that keeps every world allocates the work buffers outside the capture.
            keep = wp.full(BRANCH_WORLDS, -1, dtype=wp.int32, device=model.device)
            sim.solver.restore_step_history(history, state=sim.state_in, world_source=keep)
            source = wp.array([-1, -1, 1, -1], dtype=wp.int32, device=model.device)
            with wp.ScopedCapture(device=model.device) as scoped:
                sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
            wp.capture_launch(scoped.graph)
    _set_arm_targets(sim, [SOURCE_TARGET, SOURCE_TARGET, BRANCH_TARGET, OTHER_TARGET])
    if graph is None:
        return _outputs(sim, steps)
    outputs = []
    for _ in range(steps // 2):
        wp.capture_launch(graph)
        outputs.append(_read_state(sim.state_in))
    return outputs


def test_world_source_branches_like_replay(test, device):
    """A world given another world's state and history follows the full replay of that world's actions bit for bit.

    The branched world then takes its own actions, and the other worlds keep their trajectories exactly.
    """
    model = None
    for name, config in BRANCH_CONFIGS.items():
        with test.subTest(name):
            scene = config[2]
            if scene.get("torsion") and not wp.get_device(device).is_cuda:
                continue
            model = _contact_scene(device, BRANCH_WORLDS, torsion=scene.get("torsion", False))
            reference = _branch_outputs(model, config, "replay")
            branched = _branch_outputs(model, config, "history")
            for expected, actual in zip(reference, branched, strict=True):
                for array, values in actual.items():
                    np.testing.assert_array_equal(values, expected[array])
            # The state alone does not branch: world 2 keeps its own contact history.
            state_only = _branch_outputs(model, config, "state")
            rows = _state_rows(model)
            test.assertFalse(
                all(
                    np.array_equal(values[rows[array] == 2], expected[array][rows[array] == 2])
                    for expected, actual in zip(reference, state_only, strict=True)
                    for array, values in actual.items()
                )
            )


def test_world_source_swaps_worlds(test, device):
    """Two worlds exchange state and history and continue each other's runs bit for bit."""
    model = _contact_scene(device, BRANCH_WORLDS)
    rows = _state_rows(model)
    options, pipeline_options, _scene = CONTACT_CONFIGS["sticky_report"]
    swapped = [SOURCE_TARGET, OTHER_TARGET, SOURCE_TARGET, OTHER_TARGET]
    reference = _Sim(model, options, pipeline_options)
    _set_arm_targets(reference, swapped)
    reference.run(24)
    expected = _outputs(reference, 6)

    sim = _Sim(model, options, pipeline_options)
    _set_arm_targets(sim, [SOURCE_TARGET, SOURCE_TARGET, OTHER_TARGET, OTHER_TARGET])
    sim.run(24)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history, state=sim.state_in)
    for name, array in _state_arrays(sim.state_in).items():
        values = array.numpy()
        one, two = values[rows[name] == 1].copy(), values[rows[name] == 2].copy()
        values[rows[name] == 1], values[rows[name] == 2] = two, one
        array.assign(values)
    sim.solver.restore_step_history(history, state=sim.state_in, world_source=np.array([-1, 2, 1, -1]))
    _set_arm_targets(sim, swapped)
    for want, got in zip(expected, _outputs(sim, 6), strict=True):
        for name, values in got.items():
            np.testing.assert_array_equal(values, want[name])


def test_world_source_moves_limit_coordinates(test, device):
    """Swapped worlds driven into their joint limits replay each other: the limit rows name the target's coordinates."""
    model = _contact_scene(device, BRANCH_WORLDS)
    rows = _state_rows(model)
    options, pipeline_options, _scene = CONTACT_CONFIGS["sticky_report"]
    # Targets past the +-0.6 rad limits, so the limit rows act on every step.
    swapped = [SOURCE_TARGET, -1.2, 1.2, OTHER_TARGET]
    reference = _Sim(model, options, pipeline_options)
    _set_arm_targets(reference, swapped)
    reference.run(24)
    expected = _outputs(reference, 8)

    sim = _Sim(model, options, pipeline_options)
    _set_arm_targets(sim, [SOURCE_TARGET, 1.2, -1.2, OTHER_TARGET])
    sim.run(24)
    history = sim.solver.step_history(sim.pipeline)
    test.assertIn("membership.limit_q_index", history.buffer_names)
    sim.solver.save_step_history(history, state=sim.state_in)
    for name, array in _state_arrays(sim.state_in).items():
        values = array.numpy()
        one, two = values[rows[name] == 1].copy(), values[rows[name] == 2].copy()
        values[rows[name] == 1], values[rows[name] == 2] = two, one
        array.assign(values)
    sim.solver.restore_step_history(history, state=sim.state_in, world_source=np.array([-1, 2, 1, -1]))
    np.testing.assert_array_equal(sim.solver._slot_limit_q_index.numpy(), sim.solver._joint_limit_q_index.numpy())
    _set_arm_targets(sim, swapped)
    for want, got in zip(expected, _outputs(sim, 8), strict=True):
        for name, values in got.items():
            np.testing.assert_array_equal(values, want[name])


def test_world_source_moves_local_joint_bodies(test, device):
    """A world branched from another keeps its standalone D6 joints on its own bodies, and the source stays put."""
    env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(3):
        env.add_shape_sphere(env.add_body(), radius=0.1)
    env.add_joint_d6(0, 1, collision_filter_parent=False)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(env, 3)
    model = builder.finalize(device=device)
    body_world = model.body_world.numpy()

    def run(branch, steps=8, warmup=12):
        solver = SolverSteel(
            model, local_d6="ordered", articulated_contact_response="propagation", friction_anchor_beta=0.0
        )
        states = [model.state(), model.state()]
        newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])

        def step(tick, per_world):
            forces = np.zeros((model.body_count, 6), dtype=np.float32)
            for world, (fx, fy) in enumerate(per_world):
                first = np.flatnonzero(body_world == world)
                forces[first[0], 0], forces[first[2], 1] = fx, fy
            states[tick % 2].body_f.assign(forces)
            solver.step(states[tick % 2], states[(tick + 1) % 2], None, None, DT)

        source, other = (1.0, 0.3), (-0.7, 0.2)
        # The reference gives world 2 world 0's forces from the start.
        for tick in range(warmup):
            step(tick, [source, (0.4, -0.6), source if branch is None else other])
        if branch is not None:
            history = solver.step_history()
            solver.save_step_history(history)
            rows = _state_rows(model)
            _copy_world_rows(states[warmup % 2], 0, 2, rows)
            solver.restore_step_history(history, world_source=np.array(branch))
            local = solver._local_joints
            np.testing.assert_array_equal(local.parents.numpy(), model.joint_parent.numpy())
            np.testing.assert_array_equal(local.children.numpy(), model.joint_child.numpy())
        outputs = []
        for tick in range(warmup, warmup + steps):
            step(tick, [source, (0.4, -0.6), source])
            outputs.append(_read_state(states[(tick + 1) % 2]))
        return outputs

    for want, got in zip(run(None), run([-1, -1, 0]), strict=True):
        for name, values in got.items():
            np.testing.assert_array_equal(values, want[name])


def test_world_source_rejects_other_local_joint_topology(test, device):
    """Worlds whose local joints link other bodies do not pair, and the refused restore writes nothing."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for edges in (((0, 1), (1, 2)), ((0, 1), (2, 3))):
        env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for _ in range(4):
            env.add_shape_sphere(env.add_body(), radius=0.1)
        for parent, child in edges:
            env.add_joint_d6(parent, child, collision_filter_parent=False)
        builder.add_world(env)
    model = builder.finalize(device=device)
    solver = SolverSteel(
        model, local_d6="ordered", articulated_contact_response="propagation", friction_anchor_beta=0.0
    )
    history = solver.step_history()
    solver.save_step_history(history)
    state, out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    forces = np.zeros((8, 6), dtype=np.float32)
    forces[::4, 0] = 1.0
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    live = solver.step_history()
    solver.save_step_history(live)
    for source in (np.array([-1, 0], dtype=np.int32), wp.array([-1, 0], dtype=wp.int32, device=device)):
        with test.assertRaises(ValueError):
            solver.restore_step_history(history, world_source=source)
        test.assertEqual(solver.step_history_mismatches(live), {})


def _carton_world(builder):
    """Five revolute links on the world and two standalone D6 grippers: links 0->2 and 1->3.

    A free sphere follows the links, so each world's standalone joints come after its last articulated tree.
    """
    for _ in range(5):
        link = builder.add_link()
        builder.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
        builder.add_articulation([builder.add_joint_revolute(-1, link, axis=(0.0, 0.0, 1.0))])
    builder.add_shape_sphere(builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.0, 1.0))), radius=0.05)
    builder.add_joint_d6(0, 2, collision_filter_parent=False)
    builder.add_joint_d6(1, 3, collision_filter_parent=False)


def _carton_trees(model, per_world):
    """``local_d6_child_trees`` giving each world's two grippers the trees of the given ranks in that world."""
    articulation_world = model.articulation_world.numpy()
    d6 = np.flatnonzero(model.joint_type.numpy() == newton.JointType.D6)
    joint_world = model.joint_world.numpy()
    trees = {}
    for world, ranks in enumerate(per_world):
        arts = np.flatnonzero(articulation_world == world)
        for joint, rank in zip(d6[joint_world[d6] == world], ranks, strict=True):
            trees[int(joint)] = [int(arts[rank])]
    return trees


def _refused_restore(test, model, device, solver_options, world_source, message):
    """A restore from world_source raises ``message`` from host and device arrays and leaves every buffer live."""
    solver = SolverSteel(model, **solver_options)
    history = solver.step_history()
    solver.save_step_history(history)
    state, out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    forces[:, 5] = 0.5
    forces[::2, 0] = 1.0
    state.body_f.assign(forces)
    solver.step(state, out, None, None, DT)
    live = solver.step_history()
    solver.save_step_history(live)
    source = np.asarray(world_source, dtype=np.int32)
    for selection in (source, wp.array(source, dtype=wp.int32, device=device)):
        with test.assertRaisesRegex(ValueError, message):
            solver.restore_step_history(history, world_source=selection)
        test.assertEqual(solver.step_history_mismatches(live), {})


def test_world_source_rejects_other_joint_layout(test, device):
    """Worlds of equal counts whose joints of one rank differ in type or tree structure do not pair."""
    layouts = {
        # A revolute then a prismatic joint, against the reverse.
        "type": (("revolute", -1), ("prismatic", 0)),
        "type_swapped": (("prismatic", -1), ("revolute", 0)),
        # A chain of three links, against a link with two children.
        "chain": (("revolute", -1), ("revolute", 0), ("revolute", 1)),
        "star": (("revolute", -1), ("revolute", 0), ("revolute", 0)),
    }
    for first, second in (("type", "type_swapped"), ("chain", "star")):
        with test.subTest(f"{first} vs {second}"):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            for name in (first, second, first):
                env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
                links, joints = [], []
                for kind, parent in layouts[name]:
                    link = env.add_link()
                    env.add_shape_box(link, hx=0.05, hy=0.05, hz=0.05)
                    add = env.add_joint_revolute if kind == "revolute" else env.add_joint_prismatic
                    joints.append(add(-1 if parent < 0 else links[parent], link, axis=(0.0, 0.0, 1.0)))
                    links.append(link)
                env.add_articulation(joints)
                builder.add_world(env)
            model = builder.finalize(device=device)
            options = {"friction_anchor_beta": 0.0}
            _refused_restore(test, model, device, options, [-1, 0, -1], "joints of the same rank")
            # Worlds 0 and 2 match, so they still pair.
            solver = SolverSteel(model, **options)
            history = solver.step_history()
            solver.save_step_history(history)
            solver.restore_step_history(history, world_source=np.array([-1, -1, 0], dtype=np.int32))


def test_world_source_rejects_other_candidate_trees(test, device):
    """Worlds whose standalone joints may retarget to trees of other ranks do not pair."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(3):
        env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _carton_world(env)
        builder.add_world(env)
    model = builder.finalize(device=device)
    options = {"local_d6": "ordered", "articulated_contact_response": "propagation", "friction_anchor_beta": 0.0}
    # World 1 reserves tree 4 for its first gripper where worlds 0 and 2 reserve tree 3.
    options["local_d6_child_trees"] = _carton_trees(model, [(3, 2), (4, 2), (3, 2)])
    _refused_restore(test, model, device, options, [-1, 0, -1], "candidate trees")
    _refused_restore(test, model, device, options, [1, -1, -1], "candidate trees")
    # Worlds 0 and 2 reserve the same trees, so they pair; the device array takes the host check.
    solver = SolverSteel(model, **options)
    history = solver.step_history()
    solver.save_step_history(history)
    solver.restore_step_history(history, world_source=wp.array([-1, -1, 0], dtype=wp.int32, device=device))


def test_world_source_rejects_other_free_bodies(test, device):
    """Worlds whose bodies of one rank differ in being dynamic free bodies do not pair.

    World 0's D6 child may move to its body of rank 2, which is kinematic in world 2; set_local_joint_endpoints
    refuses that edit there, so a restore that would carry it over must be refused too.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for world in range(3):
        env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        for i in range(3):
            body = env.add_body(xform=wp.transform(wp.vec3(0.3 * i, 0.0, 0.0)), is_kinematic=world == 2 and i == 2)
            env.add_shape_sphere(body, radius=0.1)
        env.add_joint_d6(0, 1, collision_filter_parent=False)
        builder.add_world(env)
    model = builder.finalize(device=device)
    options = {"local_d6": "ordered", "articulated_contact_response": "propagation", "friction_anchor_beta": 0.0}
    _refused_restore(test, model, device, options, [-1, -1, 0], "dynamic free bodies")
    _refused_restore(test, model, device, options, [2, -1, -1], "dynamic free bodies")
    # Worlds 0 and 1 have the same free bodies, so they still pair.
    solver = SolverSteel(model, **options)
    history = solver.step_history()
    solver.save_step_history(history)
    solver.restore_step_history(history, world_source=wp.array([-1, 0, -1], dtype=wp.int32, device=device))


def test_world_source_rebuilds_split_batches_and_runs(test, device):
    """After a world_source restore the split factors and island runs follow the restored endpoints.

    Per world, three D6 joints hang free spheres on a two-link chain, so islands batching puts the last two in one
    batch that reaches the chain through both links. World 0 detaches the second joint and moves the third joint's
    parent to the second joint's sphere. A world 2 that takes world 0's history must end with the split factors and
    runs of a solver given that edit directly.
    """
    env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    links, joints = [], []
    for i in range(2):
        links.append(env.add_link(xform=wp.transform(wp.vec3(0.0, 0.3 * i, 0.0))))
        env.add_shape_box(links[-1], hx=0.1, hy=0.1, hz=0.1)
        joints.append(env.add_joint_revolute(links[-2] if i else -1, links[-1], axis=(0.0, 0.0, 1.0)))
    env.add_articulation(joints)
    for i, link in enumerate((links[0], links[1], links[0])):
        sphere = env.add_body(xform=wp.transform(wp.vec3(0.4 * (i + 1), 0.0, 0.0)))
        env.add_shape_sphere(sphere, radius=0.05)
        env.add_joint_d6(sphere, link, collision_filter_parent=False)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(env, 3)
    model = builder.finalize(device=device)
    body_world = model.body_world.numpy()
    joint_world = model.joint_world.numpy()
    d6 = np.flatnonzero(model.joint_type.numpy() == newton.JointType.D6)
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()

    def endpoints(worlds):
        pairs = np.zeros((model.joint_count, 2), dtype=np.int32)
        pairs[d6, 0], pairs[d6, 1] = parents[d6], children[d6]
        for world in worlds:
            _, second, third = d6[joint_world[d6] == world]
            # The second joint asks for another world's link, which is refused and detaches it.
            pairs[second, 1] = np.flatnonzero(body_world == (world + 1) % 3)[0]
            pairs[third, 0] = parents[second]
        return wp.array(pairs, dtype=wp.vec2i, device=device)

    def edited(worlds):
        solver = SolverSteel(
            model, local_d6="islands", articulated_contact_response="propagation", friction_anchor_beta=0.0
        )
        state = model.state()
        newton.eval_fk(model, model.joint_q, model.joint_qd, state)
        solver.set_local_joint_endpoints(state, endpoints(worlds))
        return solver

    reference = edited((0, 2))._local_joints
    test.assertTrue(reference.split_batches)
    for selection in (np.array([-1, -1, 0], dtype=np.int32), wp.array([-1, -1, 0], dtype=wp.int32, device=device)):
        solver = edited((0,))
        local = solver._local_joints
        # Before the restore, world 2's split factors and runs still follow its authored endpoints.
        test.assertFalse(np.array_equal(local.split.numpy(), reference.split.numpy()))
        test.assertFalse(np.array_equal(local.runs.parent.numpy(), reference.runs.parent.numpy()))
        history = solver.step_history()
        solver.save_step_history(history)
        solver.restore_step_history(history, world_source=selection)
        for name in ("parents", "children", "attached", "split"):
            np.testing.assert_array_equal(getattr(local, name).numpy(), getattr(reference, name).numpy(), name)
        np.testing.assert_array_equal(local.runs.parent.numpy(), reference.runs.parent.numpy())


def _world_forces(model, per_world):
    """Body wrenches: per world, an x force on the first body and a z torque on every second one."""
    body_world = model.body_world.numpy()
    forces = np.zeros((model.body_count, 6), dtype=np.float32)
    for world, (fx, tz) in enumerate(per_world):
        bodies = np.flatnonzero(body_world == world)
        forces[bodies[0], 0] = fx
        forces[bodies[::2], 5] = tz
    return forces


def test_world_source_pairs_local_rows_by_joint_rank(test, device):
    """Local-joint rows pair by joint rank, so a branch replays even where the worlds color their joints apart.

    Each world holds a chain of three D6 joints over four free bodies; joints 0 and 2 share a color. A branched
    world 2 takes world 0's history and replays a run that gave it world 0's actions throughout, while worlds 0 and
    1 continue as without the restore. The second case lays world 2's color out in the reverse order.
    """
    env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(4):
        env.add_shape_sphere(env.add_body(), radius=0.1)
    for parent in range(3):
        env.add_joint_d6(parent, parent + 1, collision_filter_parent=False)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    builder.replicate(env, 3)
    model = builder.finalize(device=device)
    rows = _state_rows(model)
    joint_world = model.joint_world.numpy()

    def run(branch, reverse, steps=10, warmup=12):
        solver = SolverSteel(
            model, local_d6="ordered", articulated_contact_response="propagation", friction_anchor_beta=0.0
        )
        local = solver._local_joints
        joints = local.joints.numpy()
        mine = np.flatnonzero(joint_world[joints] == 2)
        first = mine[joint_world[joints[mine]] == 2]
        shared = [slot for slot in first if (joints[slot] - joints[first].min()) % 2 == 0]
        test.assertEqual(len(shared), 2)
        test.assertTrue(any(s <= min(shared) and max(shared) < s + n for s, n, _, _ in local.schedule))
        if reverse:
            # World 2's two joints of one color, in the reverse slot order: a valid schedule of the same joints.
            joints[shared] = joints[shared[::-1]]
            local.joints.assign(joints)
            local.ends.assign(joints + 1)
            local._build_runs()
            local._build_split(solver)
        states = [model.state(), model.state()]
        newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
        source, other = (1.0, 0.3), (-0.7, -0.2)

        def step(tick, per_world):
            states[tick % 2].body_f.assign(_world_forces(model, per_world))
            solver.step(states[tick % 2], states[(tick + 1) % 2], None, None, DT)

        for tick in range(warmup):
            step(tick, [source, (0.4, -0.6), source if branch is None else other])
        if branch is not None:
            history = solver.step_history()
            solver.save_step_history(history)
            saved = history.buffers["local_d6.accumulated"].numpy()
            _copy_world_rows(states[warmup % 2], 0, 2, rows)
            solver.restore_step_history(history, world_source=branch)
            # Each joint of world 2 takes the accumulated impulse of world 0's joint of the same rank.
            slots = {int(j): i for i, j in enumerate(local.joints.numpy())}
            accumulated = local.accumulated.numpy()
            for target, source_joint in zip(
                np.flatnonzero(joint_world == 2), np.flatnonzero(joint_world == 0), strict=True
            ):
                if int(source_joint) in slots:
                    np.testing.assert_array_equal(accumulated[slots[int(target)]], saved[slots[int(source_joint)]])
        outputs = []
        for tick in range(warmup, warmup + steps):
            step(tick, [source, (0.4, -0.6), source])
            outputs.append(_read_state(states[(tick + 1) % 2]))
        return outputs

    for reverse in (False, True):
        reference = run(None, reverse)
        sources = (np.array([-1, -1, 0], dtype=np.int32), wp.array([-1, -1, 0], dtype=wp.int32, device=device))
        for selection, branch in zip(("host", "device"), sources, strict=True):
            with test.subTest(reverse=reverse, source=selection):
                for want, got in zip(reference, run(branch, reverse), strict=True):
                    for name, values in got.items():
                        np.testing.assert_array_equal(values, want[name])


def test_world_source_replays_retargeted_candidate_trees(test, device):
    """A world branched from one whose gripper moved to a reserved tree ends on its own tree of that rank.

    Worlds 0 and 2 of the reference swap their grippers' payload trees from the start; world 1 keeps the authored
    ones. In the branched run world 2 keeps the authored payloads, then takes world 0's state and history: it must
    replay the reference's world 2 bit for bit, and worlds 0 and 1 must not change.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for _ in range(3):
        env = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        _carton_world(env)
        builder.add_world(env)
    model = builder.finalize(device=device)
    rows = _state_rows(model)
    trees = _carton_trees(model, [(3, 2)] * 3)
    body_world = model.body_world.numpy()
    d6 = np.flatnonzero(model.joint_type.numpy() == newton.JointType.D6)
    parents, children = model.joint_parent.numpy(), model.joint_child.numpy()

    def endpoints(swapped_worlds):
        pairs = np.zeros((model.joint_count, 2), dtype=np.int32)
        pairs[d6, 0], pairs[d6, 1] = parents[d6], children[d6]
        for world in swapped_worlds:
            mine = d6[body_world[children[d6]] == world]
            pairs[mine, 1] = pairs[mine[::-1], 1]
        return wp.array(pairs, dtype=wp.vec2i, device=device)

    def run(branch, steps=10, warmup=12):
        solver = SolverSteel(
            model,
            local_d6="ordered",
            articulated_contact_response="propagation",
            friction_anchor_beta=0.0,
            local_d6_child_trees=trees,
            iterations=8,
        )
        states = [model.state(), model.state()]
        newton.eval_fk(model, model.joint_q, model.joint_qd, states[0])
        status = solver.set_local_joint_endpoints(states[0], endpoints((0, 2) if branch is None else (0,)))
        test.assertTrue(np.all(status.numpy()[d6]))
        source, other = (0.6, 0.8), (-0.5, -0.4)

        def step(tick, per_world):
            states[tick % 2].body_f.assign(_world_forces(model, per_world))
            solver.step(states[tick % 2], states[(tick + 1) % 2], None, None, DT)

        for tick in range(warmup):
            step(tick, [source, (0.3, -0.7), source if branch is None else other])
        if branch is not None:
            history = solver.step_history()
            solver.save_step_history(history)
            _copy_world_rows(states[warmup % 2], 0, 2, rows)
            solver.restore_step_history(history, world_source=branch)
            # World 2's grippers now hold world 2's bodies of world 0's payload ranks.
            mine = d6[body_world[children[d6]] == 2]
            np.testing.assert_array_equal(solver._local_joints.children.numpy()[mine], children[mine[::-1]])
        outputs = []
        for tick in range(warmup, warmup + steps):
            step(tick, [source, (0.3, -0.7), source])
            outputs.append(_read_state(states[(tick + 1) % 2]))
        return outputs

    reference = run(None)
    sources = (np.array([-1, -1, 0], dtype=np.int32), wp.array([-1, -1, 0], dtype=wp.int32, device=device))
    for selection, branch in zip(("host", "device"), sources, strict=True):
        with test.subTest(source=selection):
            for want, got in zip(reference, run(branch), strict=True):
                for name, values in got.items():
                    np.testing.assert_array_equal(values, want[name])


def test_world_source_under_graph_capture(test, device):
    """A branch replays exactly with the steps, and the restore itself, captured in CUDA graphs.

    Graphs of the steps captured before an eager restore stay valid. A restore from a device ``world_source`` on
    worlds of one layout can be captured once an eager one has allocated its work buffers.
    """
    model = _contact_scene(device, BRANCH_WORLDS)
    config = BRANCH_CONFIGS["sticky_report"]
    reference = _branch_outputs(model, config, "replay", capture=True)
    for branch in ("history", "captured"):
        with test.subTest(branch):
            branched = _branch_outputs(model, config, branch, capture=True)
            for expected, actual in zip(reference, branched, strict=True):
                for array, values in actual.items():
                    np.testing.assert_array_equal(values, expected[array])
    sim = _Sim(model, WARM, LATEST)
    sim.run(2)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    source = np.array([-1, -1, 1, -1], dtype=np.int32)
    with wp.ScopedCapture(device=device):
        with test.assertRaisesRegex(RuntimeError, "outside graph capture"):
            sim.solver.restore_step_history(history, world_source=wp.array(source, dtype=wp.int32, device=device))
    sim.solver.restore_step_history(history, world_source=source)
    with wp.ScopedCapture(device=device):
        with test.assertRaisesRegex(RuntimeError, "device array"):
            sim.solver.restore_step_history(history, world_source=source)

    # Under the rotating color order, a captured restore that sends a world back to another color step writes
    # nothing; one that keeps every world runs eagerly.
    options, pipeline_options, _scene = CONTACT_CONFIGS["colored_propagation"]
    sim = _Sim(model, options, pipeline_options)
    sim.run(20)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history, state=sim.state_in)
    sim.run(5)
    keep = wp.full(BRANCH_WORLDS, -1, dtype=wp.int32, device=device)
    sim.solver.restore_step_history(history, state=sim.state_in, world_source=keep)
    live = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(live, state=sim.state_in)
    continued = sim.save_state()
    following = _outputs(sim, 6)
    sim.load_state(continued)
    sim.solver.restore_step_history(live, state=sim.state_in)
    source = wp.array([-1, 1, -1, -1], dtype=wp.int32, device=device)
    with wp.ScopedCapture(device=device) as scoped:
        sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
    wp.capture_launch(scoped.graph)
    for want, got in zip(following, _outputs(sim, 6), strict=True):
        for name, values in got.items():
            np.testing.assert_array_equal(values, want[name])


def _restore_world_one(sim, history, selection, device):
    """Restore world 1 alone from ``history``, selecting it with ``world_source`` or ``world_mask``."""
    if selection == "world_source":
        source = wp.array([-1, 1, -1, -1], dtype=wp.int32, device=device)
        sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
    else:
        mask = wp.array([False, True, False, False, False], dtype=wp.bool, device=device)
        sim.solver.restore_step_history(history, state=sim.state_in, world_mask=mask)


def test_world_source_restores_contact_history_of_selected_worlds(test, device):
    """Restoring one world's saved history with contacts replays it while the other worlds continue undisturbed.

    The rotating color order walks every world's colors by one shared color step, so there a restore that sends a
    world back in time raises and writes nothing; a restore whose saved and live color steps agree replays exactly.
    The colored row solve, and with it the color step, needs CUDA; on CPU every order replays. After a full reset
    of the solver or of the contact matcher, restoring world 1 or every world replays the restored worlds, and the
    other worlds step as cold as without the restore. A matcher reset alone keeps the friction-patch history,
    which the merge cannot lay out for a kept world, so restoring world 1 alone then raises and writes nothing.
    """
    model = _contact_scene(device, BRANCH_WORLDS)
    rows = _state_rows(model)
    colored = CONTACT_CONFIGS["colored_propagation"]
    configs = {
        "sticky_report": CONTACT_CONFIGS["sticky_report"],
        "colored_rotating": colored,
        "colored_contact": ({**colored[0], "propagation_color_order": "contact"}, *colored[1:]),
    }
    targets = [SOURCE_TARGET, OTHER_TARGET, SOURCE_TARGET, OTHER_TARGET]
    for config_name, (options, pipeline_options, _scene) in configs.items():
        original = _Sim(model, options, pipeline_options)
        _set_arm_targets(original, targets)
        original.run(20)
        replayed = _outputs(original, 6)

        sim = _Sim(model, options, pipeline_options)
        _set_arm_targets(sim, targets)
        sim.run(20)
        history = sim.solver.step_history(sim.pipeline)
        sim.solver.save_step_history(history, state=sim.state_in)
        saved = _read_state(sim.state_in)
        sim.run(5)
        live = sim.solver.step_history(sim.pipeline)
        sim.solver.save_step_history(live, state=sim.state_in)
        continued = sim.save_state()
        following = _outputs(sim, 6)
        shared_walk = (
            options.get("propagation_color_order") == "rotating" and "propagation.color_step" in history.buffer_names
        )

        # Back to the continued point, then world 1 alone goes back to the first save.
        for selection in ("world_source", "world_mask"):
            with test.subTest(config_name, selection=selection):
                sim.load_state(continued)
                sim.solver.restore_step_history(live, state=sim.state_in)
                for name, array in _state_arrays(sim.state_in).items():
                    merged = array.numpy()
                    merged[rows[name] == 1] = saved[name][rows[name] == 1]
                    array.assign(merged)
                if shared_walk:
                    with test.assertRaisesRegex(ValueError, "rotating"):
                        _restore_world_one(sim, history, selection, device)
                    # Nothing was restored: the continued run goes on as before.
                    sim.load_state(continued)
                    for want, got in zip(following, _outputs(sim, 6), strict=True):
                        for name, values in got.items():
                            np.testing.assert_array_equal(values, want[name])
                    continue
                _restore_world_one(sim, history, selection, device)
                for own, other, current in zip(replayed, following, _outputs(sim, 6), strict=True):
                    for name, values in current.items():
                        selected = rows[name] == 1
                        np.testing.assert_array_equal(values[selected], own[name][selected])
                        np.testing.assert_array_equal(values[~selected], other[name][~selected])

            # Saved and live color steps agree right after a save, so a per-world restore of it replays exactly.
            with test.subTest(config_name, selection=selection, after_save=True):
                sim.load_state(continued)
                sim.solver.restore_step_history(live, state=sim.state_in)
                _restore_world_one(sim, live, selection, device)
                for want, got in zip(following, _outputs(sim, 6), strict=True):
                    for name, values in got.items():
                        np.testing.assert_array_equal(values, want[name])

        # A full reset of the solver or the matcher leaves no live contact history: the restored worlds take their
        # saved history, and the other worlds stay as cold as the reset left them.
        patches = any(name.startswith("friction_patches.") for name in history.buffer_names)
        for reset_name, reset in _FULL_RESETS.items():
            sim.load_state(continued)
            sim.solver.restore_step_history(live, state=sim.state_in)
            reset(sim)
            cold = _outputs(sim, 6)
            for selection in ("world_source", "world_mask", "every_world_source", "every_world_mask"):
                with test.subTest(config_name, reset=reset_name, selection=selection):
                    sim.load_state(continued)
                    sim.solver.restore_step_history(live, state=sim.state_in)
                    reset(sim)
                    every = selection.startswith("every_")
                    for name, array in _state_arrays(sim.state_in).items():
                        merged = array.numpy()
                        chosen = np.ones_like(rows[name], dtype=bool) if every else rows[name] == 1
                        merged[chosen] = saved[name][chosen]
                        array.assign(merged)
                    refusals = []
                    if shared_walk:
                        # The reset or the later save moved the shared color step away from the saved one.
                        refusals.append("rotating")
                    if reset_name == "matcher" and not every and patches:
                        # The kept worlds' patch history outlives a matcher reset but has no matcher rows to follow.
                        refusals.append("contact matcher alone")
                    if refusals:
                        refusal = "|".join(refusals)
                        with test.assertRaisesRegex(ValueError, refusal):
                            _restore_every_world(sim, history, selection, device)
                        # Nothing was restored: every world steps as without the restore, world 1 from its new state.
                        if not shared_walk:
                            probe = sim.solver.step_history(sim.pipeline)
                            sim.solver.save_step_history(probe, state=sim.state_in)
                            sim.solver.restore_step_history(live, state=sim.state_in)
                            reset(sim)
                            test.assertEqual(sim.solver.step_history_mismatches(probe), {})
                        continue
                    _restore_every_world(sim, history, selection, device)
                    for own, other, current in zip(replayed, cold, _outputs(sim, 6), strict=True):
                        for name, values in current.items():
                            selected = np.ones_like(rows[name], dtype=bool) if every else rows[name] == 1
                            np.testing.assert_array_equal(values[selected], own[name][selected], err_msg=name)
                            np.testing.assert_array_equal(values[~selected], other[name][~selected], err_msg=name)


# Full resets that clear the live contact history tags: the solver's warm-start tags, the matcher's frame, or both.
_FULL_RESETS = {
    "solver": lambda sim: sim.solver.reset(sim.state_in),
    "matcher": lambda sim: sim.pipeline._contact_matcher.reset(),
    "solver_and_matcher": lambda sim: (sim.solver.reset(sim.state_in), sim.pipeline._contact_matcher.reset()),
}


def _restore_every_world(sim, history, selection, device):
    """Restore world 1 alone, or every world, selecting with ``world_source`` or ``world_mask``."""
    if not selection.startswith("every_"):
        _restore_world_one(sim, history, selection, device)
    elif selection == "every_world_source":
        source = wp.array(np.arange(BRANCH_WORLDS, dtype=np.int32), dtype=wp.int32, device=device)
        sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
    else:
        mask = wp.array([True] * BRANCH_WORLDS + [False], dtype=wp.bool, device=device)
        sim.solver.restore_step_history(history, state=sim.state_in, world_mask=mask)


def test_rotating_color_step_refusal_writes_nothing(test, device):
    """A per-world restore refused for its color step leaves the states and every carried buffer untouched.

    Several selected worlds go back to the saved color step at once, with ``world_source`` and with ``world_mask``.
    """
    model = _contact_scene(device, BRANCH_WORLDS)
    options, pipeline_options, _scene = CONTACT_CONFIGS["colored_propagation"]
    sim = _Sim(model, options, pipeline_options)
    sim.run(20)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history, state=sim.state_in)
    test.assertIn("propagation.color_step", history.buffer_names)
    sim.run(5)
    probe = sim.solver.step_history(sim.pipeline)

    def snapshot():
        sim.solver.save_step_history(probe, state=sim.state_in)
        carried = {name: probe._field(name).storage.numpy().copy() for name in probe.buffer_names}
        return carried, [_read_state(state) for state in sim.states]

    selections = {
        "world_source": {"world_source": wp.array([0, 1, -1, 3], dtype=wp.int32, device=device)},
        "world_mask": {"world_mask": wp.array([True, True, False, True, False], dtype=wp.bool, device=device)},
    }
    for selection, kwargs in selections.items():
        with test.subTest(selection):
            before_carried, before_states = snapshot()
            with test.assertRaisesRegex(ValueError, "rotating"):
                sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
            after_carried, after_states = snapshot()
            for name, values in before_carried.items():
                np.testing.assert_array_equal(after_carried[name], values, err_msg=name)
            for before, after in zip(before_states, after_states, strict=True):
                for name, values in before.items():
                    np.testing.assert_array_equal(after[name], values, err_msg=name)


def test_world_source_rejects_unsplittable_history(test, device):
    """World sources that cannot be merged per world raise before writing anything."""
    model = _contact_scene(device, BRANCH_WORLDS)
    source = np.array([-1, -1, 1, -1], dtype=np.int32)
    sim = _Sim(model, WARM, LATEST)
    sim.run(3)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    mask = wp.zeros(BRANCH_WORLDS + 1, dtype=wp.bool, device=device)
    with test.assertRaisesRegex(ValueError, "not both"):
        sim.solver.restore_step_history(history, world_mask=mask, world_source=source)
    with test.assertRaisesRegex(ValueError, "one entry per world"):
        sim.solver.restore_step_history(history, world_source=source[:3])
    with test.assertRaisesRegex(ValueError, "past world_count"):
        sim.solver.restore_step_history(history, world_source=np.array([-1, -1, 4, -1]))
    unpiped = sim.solver.step_history()
    sim.solver.save_step_history(unpiped)
    with test.assertRaisesRegex(ValueError, "collision pipeline"):
        sim.solver.restore_step_history(unpiped, world_source=source)
    cases = {
        "solver-wide": CONTACT_CONFIGS["mass_interval"],
        "full friction-patch history": CONTACT_CONFIGS["compact_patches"],
    }
    for message, (options, pipeline_options, _scene) in cases.items():
        with test.subTest(message):
            sim = _Sim(model, options, pipeline_options)
            sim.run(3)
            history = sim.solver.step_history(sim.pipeline)
            sim.solver.save_step_history(history)
            with test.assertRaisesRegex(ValueError, message):
                sim.solver.restore_step_history(history, world_source=source)
    # Matching by keys leaves the contacts unsorted (only without run-to-run determinism).
    pipeline = newton.CollisionPipeline(model, contact_matching="latest", contact_matching_sort="keys")
    solver = SolverSteel(model, **WARM)
    state, contacts = model.state(), pipeline.contacts()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline.collide(state, contacts)
    solver.step(state, model.state(), model.control(), contacts, DT)
    history = solver.step_history(pipeline)
    solver.save_step_history(history)
    with test.assertRaisesRegex(ValueError, "contact_matching_sort"):
        solver.restore_step_history(history, world_source=source)
    # Worlds with different contents do not pair.
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    for boxes in (1, 2):
        builder.begin_world()
        for box in range(boxes):
            body = builder.add_body(xform=wp.transform(wp.vec3(0.0, 0.2 * box, 0.1), wp.quat_identity()))
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        builder.end_world()
    builder.add_ground_plane()
    sim = _Sim(builder.finalize(device=device), WARM, LATEST)
    sim.run(3)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    with test.assertRaisesRegex(ValueError, "different numbers"):
        sim.solver.restore_step_history(history, world_source=np.array([-1, 0], dtype=np.int32))
    # Same counts, but the second shape sits on the other body.
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    for extra in (0, 1):
        builder.begin_world()
        bodies = [
            builder.add_body(xform=wp.transform(wp.vec3(0.3 * index, 0.0, 0.1), wp.quat_identity()))
            for index in range(2)
        ]
        for body in bodies:
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        builder.add_shape_sphere(bodies[extra], radius=0.03)
        builder.end_world()
    builder.add_ground_plane()
    sim = _Sim(builder.finalize(device=device), WARM, LATEST)
    sim.run(3)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    with test.assertRaisesRegex(ValueError, "other ranks"):
        sim.solver.restore_step_history(history, world_source=np.array([-1, 0], dtype=np.int32))


def _workspace_chunks(history):
    return sorted(name for name in history._scratch if name.startswith("rows."))


def test_world_source_merges_through_a_chunked_workspace(test, device):
    """A merge whose contact-row workspace spans several chunks gives the same history and steps, bit for bit.

    The chunk size is lowered so a small scene spans many chunks; a real scene needs millions of contact slots. A
    chunk size below every buffer's rows gives each buffer a chunk of its own. The chunks hold as many bytes in all as
    the single workspace, and none passes the chunk size unless it holds one buffer. The chunked restore also replays
    under graph capture. A workspace that cannot be allocated, or one buffer past the size of one array, restores
    nothing.
    """
    model = _contact_scene(device, BRANCH_WORLDS)
    colored = CONTACT_CONFIGS["colored_propagation"]
    configs = {
        "sticky_report": CONTACT_CONFIGS["sticky_report"],
        "colored_contact": ({**colored[0], "propagation_color_order": "contact"}, *colored[1:]),
    }
    selections = {
        "world_source": {"world_source": np.array([-1, 1, 1, 0], dtype=np.int32)},
        "world_mask": {"world_mask": wp.array([False, True, False, True, False], dtype=wp.bool, device=device)},
    }
    for config_name, (options, pipeline_options, _scene) in configs.items():
        sim = _Sim(model, options, pipeline_options)
        sim.run(20)
        history = sim.solver.step_history(sim.pipeline)
        sim.solver.save_step_history(history, state=sim.state_in)
        sim.run(5)
        live = sim.solver.step_history(sim.pipeline)
        sim.solver.save_step_history(live, state=sim.state_in)
        continued = sim.save_state()

        def restored(kwargs, chunk_bytes=None, sim=sim, continued=continued, live=live, history=history):
            """Carried buffers, the next steps and the chunk sizes of a restore with the given chunk size."""
            sim.load_state(continued)
            sim.solver.restore_step_history(live, state=sim.state_in)
            # Drop the chunks of the last restore so this one allocates its own.
            for name in _workspace_chunks(history):
                del history._scratch[name]
            with mock.patch.object(_step_history_worlds, "_GATHER_CHUNK_BYTES", chunk_bytes or 2**30):
                sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
            chunks = [history._scratch[name].shape[0] * 8 for name in _workspace_chunks(history)]
            after = sim.solver.step_history(sim.pipeline)
            sim.solver.save_step_history(after, state=sim.state_in)
            carried = {name: after._field(name).storage.numpy().copy() for name in after.buffer_names}
            return carried, _outputs(sim, 6), chunks

        for selection, kwargs in selections.items():
            want_carried, want_steps, single = restored(kwargs)
            test.assertEqual(len(single), 1)
            largest = 0
            for chunk_bytes in (8, 4096):
                with test.subTest(config_name, selection=selection, chunk_bytes=chunk_bytes):
                    carried, steps, chunks = restored(kwargs, chunk_bytes)
                    test.assertGreater(len(chunks), 2)
                    # The same bytes in all; with 8-byte chunks each chunk is one buffer.
                    test.assertEqual(sum(chunks), single[0])
                    if chunk_bytes == 8:
                        largest = max(chunks)
                    test.assertLessEqual(max(chunks), max(chunk_bytes, largest))
                    test.assertEqual(carried.keys(), want_carried.keys())
                    for name, values in carried.items():
                        np.testing.assert_array_equal(values, want_carried[name], err_msg=name)
                    for want, got in zip(want_steps, steps, strict=True):
                        for name, values in got.items():
                            np.testing.assert_array_equal(values, want[name], err_msg=name)

        if device.is_cuda:
            # Captured once an eager restore with the same chunks has allocated them.
            with test.subTest(config_name, captured=True):
                source = wp.array([-1, 1, 1, 0], dtype=wp.int32, device=device)
                want_carried, want_steps, _chunks = restored({"world_source": source})
                with mock.patch.object(_step_history_worlds, "_GATHER_CHUNK_BYTES", 8):
                    sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
                    sim.load_state(continued)
                    sim.solver.restore_step_history(live, state=sim.state_in)
                    with wp.ScopedCapture(device=device) as scoped:
                        sim.solver.restore_step_history(history, state=sim.state_in, world_source=source)
                wp.capture_launch(scoped.graph)
                after = sim.solver.step_history(sim.pipeline)
                sim.solver.save_step_history(after, state=sim.state_in)
                for name in after.buffer_names:
                    np.testing.assert_array_equal(after._field(name).storage.numpy(), want_carried[name], err_msg=name)
                for want, got in zip(want_steps, _outputs(sim, 6), strict=True):
                    for name, values in got.items():
                        np.testing.assert_array_equal(values, want[name], err_msg=name)

        # Refusals before the first write: the workspace allocation fails, or one buffer passes one array.
        refusals = {
            "allocation": (
                mock.patch.object(_step_history_worlds.WorldMerge, "_workspace", side_effect=MemoryError("no room")),
                MemoryError,
                "no room",
            ),
            "one array": (
                mock.patch.object(_step_history_worlds, "_CHUNK_WORDS_MAX", 4),
                ValueError,
                "Nothing was restored",
            ),
        }
        for refusal, (patch, error, message) in refusals.items():
            for selection, kwargs in selections.items():
                with test.subTest(config_name, refusal=refusal, selection=selection):
                    sim.load_state(continued)
                    sim.solver.restore_step_history(live, state=sim.state_in)
                    with patch, test.assertRaisesRegex(error, message):
                        sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
                    test.assertEqual(sim.solver.step_history_mismatches(live), {})


def test_world_source_allocation_failure_restores_nothing(test, device):
    """Any work buffer of a merge that cannot be allocated raises before the first write to the live history.

    Each allocation of a first restore fails in turn: the gather workspace, the friction-patch key and row buffers, the
    world-row pointer table and every other work buffer. The live history stays as it was, and a retry then gives the
    same history as a restore that never failed.
    """
    model = _contact_scene(device, BRANCH_WORLDS)
    options, pipeline_options, _scene = CONTACT_CONFIGS["sticky_report"]
    sim = _Sim(model, options, pipeline_options)
    sim.run(20)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history, state=sim.state_in)
    sim.run(5)
    live = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(live, state=sim.state_in)
    continued = sim.save_state()
    merge = _step_history_worlds.WorldMerge
    allocators = {"_buffer": merge._buffer, "_table": merge._table, "_workspace": merge._workspace}

    def cold_start():
        """Live history as after the save, and no work buffer kept, so the next restore allocates every one."""
        sim.load_state(continued)
        sim.solver.restore_step_history(live, state=sim.state_in)
        history._merge_buffers.clear()
        for name in _workspace_chunks(history):
            del history._scratch[name]

    def failing(method, target):
        allocate = allocators[method]

        def call(self, *args, **options):
            name = "rows" if method == "_workspace" else args[0]
            if name == target:
                raise MemoryError(f"no room for {name}")
            return allocate(self, *args, **options)

        return call

    def recording(method, allocations):
        allocate = allocators[method]

        def call(self, *args, **options):
            allocations.append((method, "rows" if method == "_workspace" else args[0]))
            return allocate(self, *args, **options)

        return call

    selections = {
        "world_source": {"world_source": np.array([-1, 1, 1, 0], dtype=np.int32)},
        "world_mask": {"world_mask": wp.array([False, True, False, True, False], dtype=wp.bool, device=device)},
    }
    for selection, kwargs in selections.items():
        # The work buffers of a first restore, and the history a restore that never fails leaves.
        cold_start()
        allocations = []
        with (
            mock.patch.object(merge, "_buffer", recording("_buffer", allocations)),
            mock.patch.object(merge, "_table", recording("_table", allocations)),
            mock.patch.object(merge, "_workspace", recording("_workspace", allocations)),
        ):
            sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
        want = sim.solver.step_history(sim.pipeline)
        sim.solver.save_step_history(want, state=sim.state_in)
        allocations = list(dict.fromkeys(allocations))
        for late in (("_buffer", "live_row_keys"), ("_buffer", "patch_keys"), ("_table", "world_row_table")):
            test.assertIn(late, allocations)
        for method, name in allocations:
            with test.subTest(selection=selection, allocation=name):
                cold_start()
                with mock.patch.object(merge, method, failing(method, name)):
                    with test.assertRaisesRegex(MemoryError, "no room"):
                        sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
                test.assertEqual(sim.solver.step_history_mismatches(live), {})
                sim.solver.restore_step_history(history, state=sim.state_in, **kwargs)
                test.assertEqual(sim.solver.step_history_mismatches(want), {})


def test_world_source_rejects_contact_overflow(test, device):
    """A merged contact frame past the contact capacity raises and leaves the live history as it was."""
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    for height in (0.0, 1.0):
        # World 1's boxes are still falling, so world 0 holds every contact.
        builder.begin_world()
        for level in range(2):
            body = builder.add_body(
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.0501 + 0.1 * level + height), wp.quat_identity())
            )
            builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05)
        builder.end_world()
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    sim = _Sim(model, WARM, LATEST)
    sim.run(5)
    count = int(sim.contacts.rigid_contact_count.numpy()[0])
    # World 0 holds more contacts than world 1 (whose boxes touch only each other), so a copy of world 0's
    # contacts in world 1 does not fit.
    model.rigid_contact_max = count
    sim = _Sim(model, WARM, LATEST)
    sim.run(5)
    test.assertEqual(int(sim.contacts.rigid_contact_count.numpy()[0]), count)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    with test.assertRaisesRegex(ValueError, "past the capacity"):
        sim.solver.restore_step_history(history, world_source=np.array([-1, 0], dtype=np.int32))
    test.assertEqual(sim.solver.step_history_mismatches(history), {})


def test_masked_restore_maps_global_closures(test, device):
    """A masked restore treats a global articulation's loop closure as global, not as world 0's."""
    model = _four_bars(device, global_four_bar=True)
    # Swing every mechanism so its closure impulses change from step to step.
    model.joint_qd.assign(np.full(model.joint_dof_count, 1.5, dtype=np.float32))
    with warnings.catch_warnings():
        # The scene has no collision pipeline, so no cross-world contact reaches the global four-bar.
        warnings.filterwarnings("ignore", message=r"SolverSteel: global \(world -1\)", category=newton.NewtonWarning)
        sim = _Sim(model, {"articulated_contact_response": "propagation", "friction_anchor_beta": 0.0}, None)
    sim.run(10)
    history = sim.solver.step_history()
    sim.solver.save_step_history(history)
    impulse = sim.solver._propagation_connect_impulse
    # Copies: on CPU numpy() shares the live memory.
    saved = impulse.numpy().copy()
    sim.run(3)
    current = impulse.numpy().copy()
    # The mask's last entry selects global entities.
    closure_world = model.articulation_world.numpy()[sim.solver._connect_art_np]
    closure_world = np.where(closure_world < 0, WORLDS, closure_world)
    for selected in (0, WORLDS):
        impulse.assign(current)
        mask = np.zeros(WORLDS + 1, dtype=bool)
        mask[selected] = True
        sim.solver.restore_step_history(history, world_mask=wp.array(mask, dtype=wp.bool, device=device))
        restored = impulse.numpy()
        for rows, expected in ((closure_world == selected, saved), (closure_world != selected, current)):
            test.assertFalse(np.array_equal(saved[rows], current[rows]))
            np.testing.assert_array_equal(restored[rows], expected[rows])


def test_capture_rejects_host_buffer_parity(test, device):
    """Refuse to capture a save or restore whose double-buffered mass matrices the host selects."""
    sim = _Sim(_contact_scene(device), {**WARM, "double_buffer": True, "update_mass_matrix_interval": 2}, LATEST)
    sim.run(3)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    for method in (sim.solver.save_step_history, sim.solver.restore_step_history):
        with test.assertRaisesRegex(RuntimeError, "double_buffer"), wp.ScopedCapture(device=device):
            method(history)
    sim.solver.restore_step_history(history)


def test_closed_solver_rejects_history(test, device):
    """Refuse every history operation once the solver is closed."""
    sim = _Sim(_contact_scene(device), WARM, LATEST)
    sim.run(3)
    history = sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    sim.solver.close()
    for method in (
        sim.solver.save_step_history,
        sim.solver.restore_step_history,
        sim.solver.step_history_mismatches,
    ):
        with test.assertRaisesRegex(RuntimeError, "closed"):
            method(history)
    with test.assertRaisesRegex(RuntimeError, "closed"):
        sim.solver.step_history(sim.pipeline)


def test_restore_undoes_resets(test, device):
    """Replay after resets of the solver and the contact matcher between the save and the restore."""
    configs = {
        "warm_kinematics_interval": (
            _contact_scene(device),
            {**WARM, "reuse_kinematics": True, "velocity_terms_theta": 0.5, "update_mass_matrix_interval": 2},
            20,
        ),
        "sleeping": (
            _heap(device, nx=3, ny=3, nz=2),
            {"contact_warmstart": True, "enable_sleeping": True, "sleep_quiet_time": 0.05, "iterations": 16},
            150,
        ),
    }
    for name, (model, options, warmup) in configs.items():
        with test.subTest(name):
            world = np.zeros(model.world_count + 1, dtype=bool)
            world[model.world_count - 1] = True
            sim = _Sim(model, options, {"contact_matching": "sticky"}, observables=True)
            sim.run(warmup)
            history = sim.solver.step_history(sim.pipeline)
            sim.solver.save_step_history(history, state=sim.state_in)
            saved = sim.save_state()
            sleeping = sim.solver._sleeping
            asleep = sleeping.body_awake.numpy() == 0 if sleeping is not None else None
            reference = sim.run(6)
            if sleeping is not None:
                # Bodies asleep at the save and at the end publish their latched wrench, which is exact run to run.
                asleep &= sleeping.body_awake.numpy() == 0
                test.assertTrue(asleep.any())
                latched = sleeping.last_parent_wrenches.numpy()[asleep]
            # An episode reset of one world, a few steps, then a reset of every world.
            for mask in (wp.array(world, dtype=wp.bool, device=device), None):
                sim.load_state(saved)
                sim.solver.reset(sim.states[sim.tick % 2], world_mask=mask)
                sim.pipeline.reset_contact_matching(mask)
                sim.run(3)
            test.assertTrue(sim.solver.step_history_mismatches(history))
            sim.load_state(saved)
            sim.solver.restore_step_history(history, contacts=sim.contacts, state=sim.state_in)
            test.assertEqual(sim.run(6), reference)
            if sleeping is not None:
                np.testing.assert_array_equal(sleeping.last_parent_wrenches.numpy()[asleep], latched)


def test_restore_replays_patch_frames(test, device):
    """Replay the carried patch frames exactly after unrelated steps, through a sleeping pair's frozen carry."""
    model, sled = _heap_and_sled(device)
    options = {"contact_warmstart": True, "enable_sleeping": True, "sleep_quiet_time": 0.05, "iterations": 16}
    sim = _Sim(model, options, {"contact_matching": "sticky"})
    awake = sim.solver._sleeping.body_awake

    def drag(steps, force):
        wrench = np.zeros((model.body_count, 6), dtype=np.float32)
        wrench[sled, :3] = force
        for _ in range(steps):
            sim.states[sim.tick % 2].body_f.assign(wrench)
            state_in, state_out = sim.states[sim.tick % 2], sim.states[(sim.tick + 1) % 2]
            sim.pipeline.collide(state_in, sim.contacts)
            sim.solver.step(state_in, state_out, sim.control, sim.contacts, DT)
            sim.tick += 1

    drag(150, (3.0, 0.0, 0.0))
    test.assertFalse(awake.numpy()[:sled].any())
    history, end = sim.solver.step_history(sim.pipeline), sim.solver.step_history(sim.pipeline)
    sim.solver.save_step_history(history)
    saved = sim.save_state()
    # Released, the sled comes to rest and its pair is carried frozen, members included.
    reference = sim.run(20)
    test.assertEqual(awake.numpy()[sled], 0)
    sim.solver.save_step_history(end)
    patches = {name: array.numpy().copy() for name, array in end.buffers.items() if "friction_patches" in name}
    # Unrelated steps: the sled hops, so its contacts leave the frames and return at other rows.
    sim.load_state(saved)
    drag(10, (3.0, 0.0, 40.0))
    sim.load_state(saved)
    sim.solver.restore_step_history(history, contacts=sim.contacts)
    test.assertEqual(sim.run(20), reference)
    sim.solver.save_step_history(end)
    for name, array in patches.items():
        test.assertEqual(end.buffers[name].numpy().tobytes(), array.tobytes(), name)


def test_history_holds_every_carried_buffer(test, device):
    """Leave each solver and matcher array the steps write stale in turn: only history buffers change the replay."""
    configs = {
        "contacts_mass_interval": (
            _contact_scene(device),
            {**WARM, "velocity_iterations": 2, "update_mass_matrix_interval": 3, "mass_solve": "articulated_body"},
            {"contact_matching": "sticky", "contact_matching_body_frame": True, "contact_report": True},
            "warm_start.prev_impulses",
        ),
        "warm_loop_closures": (
            _four_bars(device),
            {**ARTICULATED, "articulated_contact_response": "propagation", "contact_warmstart": True, "iterations": 4},
            LATEST,
            "propagation.connect_impulse",
        ),
    }
    if wp.get_device(device).is_cuda:
        configs["colored_propagation"] = (
            _contact_scene(device),
            *CONTACT_CONFIGS["colored_propagation"][:2],
            "propagation.color_step",
        )
        configs["carried_kinematics"] = (
            _contact_scene(device),
            {
                **ARTICULATED,
                "iterations": 8,
                "reuse_kinematics": True,
                "velocity_terms_theta": 0.5,
                "drive_stiffness_theta": 0.5,
            },
            LATEST,
            "kinematics.body_f_s",
        )
        configs["sparse_mass_interval"] = (
            _ant_scene(device, worlds=WORLDS, boxes=0),
            {**ARTICULATED, "enable_joint_limits": True, "friction_anchor_beta": 0.0, "update_mass_matrix_interval": 2},
            LATEST,
            "mass_factor.sparse_Linv_flat",
        )
        # Swinging mechanisms, so the mass matrix changes between refreshes.
        swinging = _four_bars(device)
        swinging.joint_qd.assign(np.full(swinging.joint_dof_count, 1.5, dtype=np.float32))
        configs["sparse_closure_mass_interval"] = (
            swinging,
            {**ARTICULATED, "iterations": 4, "update_mass_matrix_interval": 2},
            LATEST,
            "mass_factor.closure_direct_sparse.Ha",
        )
    kernel_options = {
        "sparse_mass_interval": {"sparse_mass_matrix": True},
        "sparse_closure_mass_interval": {
            "closure_direct_factor": "sparse",
            "closure_direct_contacts": "elim",
            "closure_direct_eps": 1.0e-3,
        },
    }
    for name, (model, options, pipeline_options, sentinel) in configs.items():
        with test.subTest(name):
            sim = _Sim(model, options, pipeline_options, overrides=kernel_options.get(name))
            test.assertEqual(sim.solver._sparse_mass_matrix_active, name == "sparse_mass_interval")
            test.assertEqual(sim.solver._closure_direct_sparse is not None, name == "sparse_closure_mass_interval")
            _check_carried_buffers(test, sim, sentinel)


def test_history_reports_saved_buffers(test, device):
    """Expose the saved contents and tags, and report how live buffers differ from them."""
    sim = _Sim(_contact_scene(device), WARM, LATEST)
    sim.run(10)
    history = sim.solver.step_history(sim.pipeline)
    with test.assertRaises(RuntimeError):
        history.buffers  # noqa: B018
    sim.solver.save_step_history(history)
    buffers = history.buffers
    test.assertEqual(tuple(buffers), history.buffer_names)
    test.assertLessEqual(history.tag_names, set(history.buffer_names))
    test.assertIn("warm_start.history_generation", history.tag_names)
    test.assertIn("contact_matcher.prev_frame", history.tag_names)
    test.assertNotIn("warm_start.prev_impulses", history.tag_names)
    saved = {name: array.numpy().copy() for name, array in buffers.items()}
    sim.run(3)
    mismatches = sim.solver.step_history_mismatches(history)
    test.assertIn("warm_start.history_generation", mismatches)
    impulses = mismatches["warm_start.prev_impulses"]
    test.assertGreater(impulses.count, 0)
    test.assertTrue(0.0 < impulses.max_abs < np.inf)
    sim.solver.restore_step_history(history)
    test.assertEqual(sim.solver.step_history_mismatches(history), {})
    for name, array in history.buffers.items():
        np.testing.assert_array_equal(array.numpy(), saved[name])


def test_restore_checks_contacts(test, device):
    """Refuse a contact buffer other than the one the saved warm-start or matching history refers to."""
    for name, options in {"warm_start.history_stream": WARM, "contact_matcher.prev_frame": {}}.items():
        with test.subTest(name):
            sim = _Sim(_contact_scene(device), options, LATEST)
            sim.run(5)
            history = sim.solver.step_history(sim.pipeline)
            sim.solver.save_step_history(history)
            test.assertEqual("warm_start.history_stream" in history.buffer_names, options is WARM)
            with test.assertRaisesRegex(ValueError, name):
                sim.solver.restore_step_history(history, contacts=sim.pipeline.contacts())
            sim.solver.restore_step_history(history, contacts=sim.contacts)


def test_history_belongs_to_its_solver(test, device):
    """Refuse a restore before any save and a history of another solver."""
    model = _contact_scene(device)
    first = SolverSteel(model, **ROWS)
    second = SolverSteel(model, **ROWS)
    history = first.step_history()
    with test.assertRaises(RuntimeError):
        first.restore_step_history(history)
    first.save_step_history(history)
    with test.assertRaises(ValueError):
        second.restore_step_history(history)
    test.assertIn("friction_patches.previous.anchor_a", history.buffer_names)
    test.assertIn("friction_patches.current.anchor_a", history.buffer_names)
    test.assertGreater(history.nbytes, 0)


def _four_bars(device, global_four_bar=False):
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.replicate(_build_four_bar(tip_limits=(-0.3, 0.3)), WORLDS)
    if global_four_bar:
        builder.add_builder(_build_four_bar(), xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()))
    return builder.finalize(device=device)


def _heap_and_sled(device):
    """A small heap of boxes beside a wider box, the sled, resting on the ground."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    builder.rigid_gap = 0.002
    builder.add_ground_plane()
    for ix, iy, iz in itertools.product(range(3), range(3), range(2)):
        body = builder.add_body(
            xform=wp.transform(wp.vec3((ix - 1.5) * 0.042, (iy - 1.5) * 0.042, 0.021 + iz * 0.041), wp.quat_identity())
        )
        builder.add_shape_box(body, hx=0.02, hy=0.02, hz=0.02)
    sled = builder.add_body(xform=wp.transform(wp.vec3(0.5, 0.0, 0.031), wp.quat_identity()))
    builder.add_shape_box(sled, hx=0.06, hy=0.04, hz=0.03)
    model = builder.finalize(device=device)
    model.rigid_contact_max = CONTACT_MAX
    return model, sled


def _rod(device, inextensible):
    builder = newton.ModelBuilder()
    SolverSteel.register_custom_attributes(builder)
    rod = newton.Rod.create_straight(
        start=(0.0, 0.0, 0.3), direction=(1.0, 0.0, 0.0), length=0.4, segment_count=8, radius=0.01
    )
    stretch = {} if inextensible else {"stretch_stiffness": 1.0e9, "shear_stiffness": 1.0e9}
    bodies, _ = builder.add_rod(
        rod=rod, bend_stiffness=0.05, twist_stiffness=0.05, inextensible=inextensible, **stretch
    )
    builder.body_flags[int(bodies[0])] = int(newton.BodyFlags.KINEMATIC)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    if not inextensible:
        model.steel.dahl_eps_max.fill_(0.05)
        model.steel.dahl_tau.fill_(0.1)
    return model


class TestSteelStepHistory(unittest.TestCase):
    pass


# Graph capture, virtual memory, carried kinematics, cables and the colored row solve need CUDA.
for _fn in (
    test_restore_replays_articulated_scenes,
    test_restore_replays_virtual_memory_patches,
    test_restore_replays_under_graph_capture,
    test_world_source_under_graph_capture,
    test_rotating_color_step_refusal_writes_nothing,
    test_restore_carries_kinematics_into_either_state,
    test_capture_rejects_host_buffer_parity,
):
    add_function_test(TestSteelStepHistory, _fn.__name__, _fn, devices=get_cuda_test_devices())

for _fn in (
    test_restore_replays_contact_scenes,
    test_restore_replays_sleeping_islands,
    test_restore_membership_and_bindings,
    test_owned_matcher_history,
    test_masked_restore_selects_worlds,
    test_masked_restore_rejects_shared_history,
    test_masked_restore_maps_global_closures,
    test_world_source_branches_like_replay,
    test_world_source_swaps_worlds,
    test_world_source_moves_limit_coordinates,
    test_world_source_moves_local_joint_bodies,
    test_world_source_rejects_other_local_joint_topology,
    test_world_source_rejects_other_joint_layout,
    test_world_source_rejects_other_candidate_trees,
    test_world_source_rejects_other_free_bodies,
    test_world_source_rebuilds_split_batches_and_runs,
    test_world_source_pairs_local_rows_by_joint_rank,
    test_world_source_replays_retargeted_candidate_trees,
    test_world_source_restores_contact_history_of_selected_worlds,
    test_world_source_rejects_unsplittable_history,
    test_world_source_rejects_contact_overflow,
    test_world_source_merges_through_a_chunked_workspace,
    test_world_source_allocation_failure_restores_nothing,
    test_closed_solver_rejects_history,
    test_restore_undoes_resets,
    test_restore_replays_patch_frames,
    test_history_holds_every_carried_buffer,
    test_history_reports_saved_buffers,
    test_restore_checks_contacts,
    test_history_belongs_to_its_solver,
):
    add_function_test(TestSteelStepHistory, _fn.__name__, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main(verbosity=2)
