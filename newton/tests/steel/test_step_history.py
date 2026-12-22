# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

import hashlib
import itertools
import unittest
import warnings

import numpy as np
import warp as wp

import newton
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
    """A masked restore of contact history, which every world shares, raises instead of mixing worlds."""
    sim = _Sim(_contact_scene(device), WARM, {"contact_matching": "latest"})
    sim.run(5)
    history = sim.solver.step_history(sim.pipeline)
    test.assertFalse(history.world_maskable)
    sim.solver.save_step_history(history)
    mask = wp.zeros(WORLDS + 1, dtype=wp.bool, device=device)
    with test.assertRaisesRegex(ValueError, "world-local"):
        sim.solver.restore_step_history(history, world_mask=mask)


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


# Graph capture, virtual memory, carried kinematics and cables need CUDA.
for _fn in (
    test_restore_replays_articulated_scenes,
    test_restore_replays_virtual_memory_patches,
    test_restore_replays_under_graph_capture,
    test_restore_carries_kinematics_into_either_state,
    test_capture_rejects_host_buffer_parity,
):
    add_function_test(TestSteelStepHistory, _fn.__name__, _fn, devices=get_cuda_test_devices())

for _fn in (
    test_restore_replays_contact_scenes,
    test_restore_replays_sleeping_islands,
    test_masked_restore_selects_worlds,
    test_masked_restore_rejects_shared_history,
    test_masked_restore_maps_global_closures,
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
