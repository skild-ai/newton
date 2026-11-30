# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""dc_p38 (directcontacts agent): p43h_mj.py plus ``--solver steel`` (the Steel contact-scheme candidates).

P43h: the P38 Hoberman sphere on MJWarp across solver routes/modes, with and without ground contact.

Model: P38's (150 bodies, free root + BFS spanning tree of 149 revolutes, 91 revolute loop closures = 182 MuJoCo
``connect`` equalities = 546 rows, 60 PD hub drives, capsule bars + connector spheres colliding only with the ground).
Scenarios (p43h_common): throw, drop, static, free (no ground: the contact-free control at identical settings).

Per step (graph-capturable kernel, world 0): solver_niter, nefc, nacon, solver gradient residual
|Ma - qfrc_smooth_eff - qfrc_constraint| (the MJWarp Newton/CG optimality gradient; qfrc_smooth_eff adds the
DISCRETE smooth-force shifts efm_c + efm_ca), |qfrc_constraint|, |qfrc_smooth_eff|, and the root-z constraint force
(= total vertical contact force, since connect equalities are internal and cancel on the root translation).
Per frame (CPU, from body_q/body_qd): closure gap max/RMS over the loop joints, hinge-axis error, closure velocity
residual (max relative anchor velocity), penetration, phi, COM, momentum. Mean ms/frame from CUDA-graph replays of one
frame. Reference comparison (if a reference .npz is given) via p38_hoberman_compare.PoseMetrics.

Batch mode: ``--batch file`` with lines ``label|args``; each config runs in this process, skipping labels whose
JSON exists in --out-dir; memory high-water is reset per config (cuMemPoolSetAttribute USED_MEM_HIGH).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import shlex
import sys
import time
import traceback

import newton
import numpy as np
import warp as wp

from p38_hoberman_geometry import KIND_CONNECTOR, mass_properties, matrix_to_quat_xyzw, quat_xyzw_to_matrix
from p38_hoberman_reference import add_throw_args, make_sphere
from p43h_common import SCENARIO_DEFAULTS, initial_state, resolve

REF_DIR = os.environ.get("P43_REF_DIR", os.path.expanduser("~/work/p43h/refs"))


# ----------------------------------------------------------------------------------------------- memory high-water reset
def reset_mem_high(device_ordinal=0):
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        dev = ctypes.c_int()
        cu.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(device_ordinal))
        pool = ctypes.c_void_p()
        cu.cuDeviceGetDefaultMemPool(ctypes.byref(pool), dev)
        zero = ctypes.c_uint64(0)
        return cu.cuMemPoolSetAttribute(pool, ctypes.c_int(8), ctypes.byref(zero)) == 0  # CU_MEMPOOL_ATTR_USED_MEM_HIGH
    except Exception:
        return False


def mem_now(dev):
    return wp.get_mempool_used_mem_current(dev) / 2**30, wp.get_mempool_used_mem_high(dev) / 2**30


# ----------------------------------------------------------------------------------------------------------- per step
@wp.kernel
def rec_step(
    niter: wp.array[int],
    nefc: wp.array[int],
    nacon: wp.array[int],
    Ma: wp.array2d[float],
    qfs: wp.array2d[float],
    qfc: wp.array2d[float],
    efm_c: wp.array2d[float],
    efm_ca: wp.array2d[float],
    discrete: int,
    nv: int,
    zdof: int,
    counter: wp.array[int],
    out: wp.array2d[float],
):
    k = counter[0]
    if k < out.shape[0]:
        r2 = float(0.0)
        c2 = float(0.0)
        s2 = float(0.0)
        for i in range(nv):
            s = qfs[0, i]
            if discrete != 0:
                s = s + efm_c[0, i] + efm_ca[0, i]
            r = Ma[0, i] - s - qfc[0, i]
            r2 += r * r
            c2 += qfc[0, i] * qfc[0, i]
            s2 += s * s
        out[k, 0] = float(niter[0])
        out[k, 1] = float(nefc[0])
        out[k, 2] = float(nacon[0])
        out[k, 3] = wp.sqrt(r2)
        out[k, 4] = wp.sqrt(c2)
        out[k, 5] = wp.sqrt(s2)
        out[k, 6] = qfc[0, zdof]
    counter[0] = k + 1


# ------------------------------------------------------------------------------------------------------------ model
def shape_cfg(args):
    cfg = newton.ModelBuilder.ShapeConfig(
        density=args.density, mu=args.mu, restitution=0.0, mu_torsional=0.0, mu_rolling=0.0, margin=args.margin,
        gap=args.gap,
    )
    cfg.collision_group = -1
    cfg.has_particle_collision = False
    return cfg


def build_sphere(b, G, st, args):
    """Add one sphere (tree + loops) to builder b; returns the loop joint ids (into G.joints)."""
    quats = matrix_to_quat_xyzw(st["body_R"])
    ids = []
    for i in range(G.body_count):
        q = wp.quat(*quats[i].tolist())
        bi = b.add_link(xform=wp.transform(wp.vec3(*st["body_pos"][i].tolist()), q), label=f"body_{i}")
        ids.append(bi)
        if G.kind[i] == KIND_CONNECTOR:
            b.add_shape_sphere(bi, radius=G.connector_radius, cfg=shape_cfg(args))
        else:
            for arm in G.arms[i]:
                L = float(np.linalg.norm(arm))
                z = arm / L
                axis = np.cross([0.0, 0.0, 1.0], z)
                ang = math.acos(max(-1.0, min(1.0, z[2])))
                na = np.linalg.norm(axis)
                qa = wp.quat_from_axis_angle(wp.vec3(*(axis / na if na > 1e-9 else [1.0, 0.0, 0.0])), ang)
                b.add_shape_capsule(bi, xform=wp.transform(wp.vec3(*(arm / 2)), qa), radius=G.bar_radius,
                                    half_height=L / 2, cfg=shape_cfg(args))
    drive = set(G.driven)

    def add_rev(j, flip, loop=False):
        J = G.joints[j]
        p, c = (J["c"], J["p"]) if flip else (J["p"], J["c"])
        xp = wp.transform(wp.vec3(*(G.R0[p].T @ (J["point"] - G.pos0[p])).tolist()),
                          wp.quat(*matrix_to_quat_xyzw(G.R0[p].T @ J["R"]).tolist()))
        xc = wp.transform(wp.vec3(*(G.R0[c].T @ (J["point"] - G.pos0[c])).tolist()),
                          wp.quat(*matrix_to_quat_xyzw(G.R0[c].T @ J["R"]).tolist()))
        driven = j in drive and not loop
        kw = dict(target_q=0.0, target_ke=args.ke if driven else 0.0, target_kd=args.kd if driven else 0.0)
        if driven:
            kw["actuator_mode"] = newton.JointTargetMode.POSITION
        return b.add_joint_revolute(parent=ids[p], child=ids[c], parent_xform=xp, child_xform=xc,
                                    axis=(0.0, 0.0, 1.0), label=f"j{j}_{J['kind']}{'_loop' if loop else ''}", **kw)

    nb = G.body_count
    in_tree, used, order = {0}, set(), []
    if args.tree == "p38":  # P38's spanning tree (lowest-index frontier joint first; depth 35)
        while len(in_tree) < nb:
            frontier = [j for j, J in enumerate(G.joints) if j not in used and ((J["p"] in in_tree) != (J["c"] in in_tree))]
            frontier.sort(key=lambda j: (j not in drive, j))
            j = frontier[0]
            used.add(j)
            J = G.joints[j]
            flip = J["c"] in in_tree
            in_tree.add(J["p"] if flip else J["c"])
            order.append((j, flip))
    else:  # breadth-first from connector 0, every A bar attached through its driven hub joint (depth 16)
        from collections import deque

        driver_of = {G.joints[j]["c"]: j for j in drive}
        adj = {b: [] for b in range(nb)}
        for j, J in enumerate(G.joints):
            adj[J["p"]].append(j)
            adj[J["c"]].append(j)
        dq = deque([0])
        while dq:
            bb = dq.popleft()
            for j in sorted(adj[bb], key=lambda j: (j not in drive, j)):
                J = G.joints[j]
                o = J["c"] if J["p"] == bb else J["p"]
                if o in in_tree or (o in driver_of and driver_of[o] != j):
                    continue
                in_tree.add(o)
                used.add(j)
                dq.append(o)
                order.append((j, J["c"] == bb))
        assert len(in_tree) == nb
    jid = [b.add_joint_free(child=ids[0], label="root")]
    for j, flip in order:
        jid.append(add_rev(j, flip))
    b.add_articulation(jid, label="hoberman")
    loops = [j for j in range(len(G.joints)) if j not in used]
    for j in loops:
        add_rev(j, False, loop=True)
    return loops


def build_model(G, st, args, worlds=1):
    one = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
    if args.solver == "steel":
        newton.solvers.SolverSteel.register_custom_attributes(one)
    loops = build_sphere(one, G, st, args)
    shift = np.asarray(getattr(args, "shift", None) or (0.0, 0.0, 0.0), dtype=np.float64)
    if worlds > 1 or np.any(shift != 0.0):
        # framefix: the (1, 1, 0) m grid plus ``shift`` [m] (layout only).
        b = newton.ModelBuilder(up_axis=newton.Axis.Z, gravity=(0.0, 0.0, -9.81))
        offs = np.zeros((1, 3)) if worlds <= 1 else np.asarray(
            newton.utils.compute_world_offsets(worlds, (1.0, 1.0, 0.0), newton.Axis.Z), dtype=np.float64)
        offs = offs.reshape(worlds, 3) + shift[None, :]
        b.replicate(one, worlds, xforms=[wp.transform(wp.vec3(*map(float, o)), wp.quat_identity()) for o in offs])
    else:
        b = one
    if args.scenario != "free":
        ground = shape_cfg(args)
        ground.collision_group = 1
        b.add_ground_plane(cfg=ground)
    if worlds > 1 and args.solver == "steel":
        newton.solvers.SolverSteel.register_custom_attributes(b)
    model = b.finalize()
    if args.solver == "steel":
        model.steel.rigid_body_angular_damping.fill_(0.0)  # as P38: no floating-base damping
    model.rigid_contact_max = max(512, 8 * G.body_count) * worlds
    return model, loops


def _set_rows(arr, mjarr, n, value):
    v = arr.numpy()
    v[...] = value
    arr.assign(v)
    mjarr[:] = np.asarray(v).reshape(-1, mjarr.shape[-1])[:n] if mjarr.ndim > 1 else np.asarray(v).reshape(-1)[:n]


def make_steel(model, args, n_loops):
    from newton._src.solvers.steel._testing import kernel_overrides

    kw = dict(iterations=args.iters, articulation_constraint_max=5 * n_loops + args.steel_contact_rows,
              free_body_constraint_max=64)
    for spec in args.steel_kw:
        k, v = spec.split("=", 1)
        kw[k] = eval(v)  # noqa: S307 (trusted command-line diagnostics)
    with kernel_overrides(json.loads(args.steel_overrides)):
        solver = newton.solvers.SolverSteel(model, **kw)
    return solver, dict(nv=int(model.joint_dof_count) // max(1, args.worlds), steel_kw=kw,
                        steel_overrides=json.loads(args.steel_overrides), meaninertia=1.0, iterations=args.iters,
                        integrator=-1)


def make_solver(model, args, n_loops, worlds=1):
    if args.solver == "steel":
        return make_steel(model, args, n_loops)
    kw = dict(use_mujoco_cpu=False, nconmax=args.nconmax, njmax=args.njmax or (6 * 2 * n_loops + 6 * args.nconmax),
              use_mujoco_contacts=(args.route == "mujoco"))
    for name in ("integrator", "cone", "iterations", "ls_iterations", "impratio", "tolerance", "ls_tolerance",
                 "jacobian", "noslip_iterations", "noslip_tolerance"):
        v = getattr(args, name)
        if v is not None:
            kw[name] = v
    if args.mj_solver is not None:
        kw["solver"] = args.mj_solver
    solver = newton.solvers.SolverMuJoCo(model, **kw)
    mm, mjm = solver.mjw_model, solver.mj_model
    if args.eq_solref is not None:
        _set_rows(mm.eq_solref, mjm.eq_solref, mjm.neq, (args.eq_solref, args.eq_dampratio))
    if args.eq_solimp is not None:
        imp = args.eq_solimp if len(args.eq_solimp) == 5 else [args.eq_solimp[0], args.eq_solimp[0], 0.001, 0.5, 2.0]
        _set_rows(mm.eq_solimp, mjm.eq_solimp, mjm.neq, imp)
    if args.contact_solref is not None:
        _set_rows(mm.geom_solref, mjm.geom_solref, mjm.ngeom, (args.contact_solref, args.contact_dampratio))
    if args.contact_solimp is not None:
        imp = (args.contact_solimp if len(args.contact_solimp) == 5
               else [args.contact_solimp[0], args.contact_solimp[0], 0.001, 0.5, 2.0])
        _set_rows(mm.geom_solimp, mjm.geom_solimp, mjm.ngeom, imp)
    opt = mm.opt
    info = dict(
        nv=int(mm.nv), nq=int(mjm.nq), neq=int(mjm.neq), ngeom=int(mjm.ngeom), nu=int(mjm.nu),
        is_sparse=bool(mm.is_sparse), integrator=int(opt.integrator), solver=int(opt.solver), cone=int(opt.cone),
        iterations=int(opt.iterations), ls_iterations=int(opt.ls_iterations),
        tolerance=float(np.asarray(opt.tolerance.numpy()).ravel()[0]),
        ls_tolerance=float(np.asarray(opt.ls_tolerance.numpy()).ravel()[0]),
        noslip_iterations=int(opt.noslip_iterations),
        eq_solref=np.asarray(mm.eq_solref.numpy()).reshape(-1, 2)[0].tolist(),
        eq_solimp=np.asarray(mm.eq_solimp.numpy()).reshape(-1, 5)[0].tolist(),
        geom_solref=np.asarray(mm.geom_solref.numpy()).reshape(-1, 2)[0].tolist(),
        geom_solimp=np.asarray(mm.geom_solimp.numpy()).reshape(-1, 5)[0].tolist(),
        njmax=int(solver.mjw_data.njmax), nconmax=int(solver.mjw_data.naconmax) if hasattr(solver.mjw_data, "naconmax") else args.nconmax,
        meaninertia=float(mjm.stat.meaninertia),
    )
    return solver, info


# ------------------------------------------------------------------------------------------------------ frame metrics
class FrameMetrics:
    def __init__(self, G, mass, com, inertia, loops):
        self.G, self.m, self.c, self.I = G, mass, com, inertia
        self.loops = np.asarray(loops)
        J = G.joints
        self.jp = np.array([x["p"] for x in J])
        self.jc = np.array([x["c"] for x in J])
        pts = np.array([x["point"] for x in J])
        self.ap = np.einsum("bji,bj->bi", G.R0[self.jp], pts - G.pos0[self.jp])
        self.ac = np.einsum("bji,bj->bi", G.R0[self.jc], pts - G.pos0[self.jc])

    def __call__(self, bq, bqd):
        G = self.G
        bq = bq.astype(np.float64)
        pos, R = bq[:, :3], quat_xyzw_to_matrix(bq[:, 3:7])
        gap, axis = G.joint_gaps(pos, R)
        phi = G.measure_phi(pos, R)
        cen = G.sphere_centres(pos, R)
        xc = pos + np.einsum("bij,bj->bi", R, self.c)
        M = self.m.sum()
        com = (self.m[:, None] * xc).sum(0) / M
        v, w = bqd[:, :3].astype(np.float64), bqd[:, 3:6].astype(np.float64)
        Iw = R @ self.I @ np.transpose(R, (0, 2, 1))
        L = (self.m[:, None] * np.cross(xc - com, v)).sum(0) + np.einsum("bij,bj->i", Iw, w)
        ke = 0.5 * (self.m * np.sum(v * v, 1)).sum() + 0.5 * np.einsum("bi,bij,bj->", w, Iw, w)
        # anchor velocities (body twist: COM velocity + angular velocity)
        pa = pos[self.jp] + np.einsum("bij,bj->bi", R[self.jp], self.ap)
        pb = pos[self.jc] + np.einsum("bij,bj->bi", R[self.jc], self.ac)
        va = v[self.jp] + np.cross(w[self.jp], pa - xc[self.jp])
        vb = v[self.jc] + np.cross(w[self.jc], pb - xc[self.jc])
        cvel = np.linalg.norm(va - vb, axis=1)
        lg = gap[self.loops]
        bot = cen[:, 2] - G.sphere_radius
        pen = np.maximum(0.0, -bot)
        return dict(
            com=com, vcom=(self.m[:, None] * v).sum(0) / M, L=L, ke=ke,
            phi=float(phi.mean()), phi_spread=float(phi.max() - phi.min()),
            gap_max=float(gap.max()), gap_rms=float(np.sqrt(np.mean(lg * lg))), axis_max=float(axis.max()),
            cvel_max=float(cvel.max()), min_gap=float(bot.min()), pen_max=float(pen.max()),
            n_touch=int(np.sum(bot < 5e-4)), nan=bool(not np.isfinite(bq).all()),
        )


# ---------------------------------------------------------------------------------------------------------- run one
def parser():
    ap = argparse.ArgumentParser(description="P43h: Hoberman sphere with/without ground on MJWarp modes.")
    add_throw_args(ap)
    ap._option_string_actions["--scenario"].choices = ["throw", "drop", "static", "free"]
    ap.add_argument("--substeps", type=int, default=8)
    ap.add_argument("--solver", choices=["mujoco", "steel"], default="mujoco")
    ap.add_argument("--iters", type=int, default=32, help="Steel iterations")
    ap.add_argument("--steel-contact-rows", type=int, default=256)
    ap.add_argument("--steel-kw", nargs="*", default=[], help="SolverSteel options key=python_literal")
    ap.add_argument("--steel-overrides", default="{}", help="Steel kernel overrides (JSON)")
    ap.add_argument("--gap", type=float, default=0.01, help="Newton shape gap (speculative detection distance) [m]")
    ap.add_argument("--margin", type=float, default=0.0, help="Newton shape margin [m]")
    ap.add_argument("--route", choices=["mujoco", "newton"], default="mujoco")
    ap.add_argument("--tree", choices=["p38", "bfs"], default="p38", help="spanning tree: P38 (depth 35) or BFS (depth 16)")
    ap.add_argument("--integrator", default=None)
    ap.add_argument("--mj-solver", default=None, help="newton | cg")
    ap.add_argument("--cone", default=None)
    ap.add_argument("--jacobian", default=None)
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--ls-iterations", type=int, default=None)
    ap.add_argument("--tolerance", type=float, default=None)
    ap.add_argument("--ls-tolerance", type=float, default=None)
    ap.add_argument("--impratio", type=float, default=None)
    ap.add_argument("--noslip-iterations", type=int, default=None)
    ap.add_argument("--noslip-tolerance", type=float, default=None)
    ap.add_argument("--eq-solref", type=float, default=None)
    ap.add_argument("--eq-dampratio", type=float, default=1.0)
    ap.add_argument("--eq-solimp", type=float, nargs="+", default=None, help="d (dmin=dmax=d) or 5 values")
    ap.add_argument("--contact-solref", type=float, default=None)
    ap.add_argument("--contact-dampratio", type=float, default=1.0)
    ap.add_argument("--contact-solimp", type=float, nargs="+", default=None)
    ap.add_argument("--nconmax", type=int, default=128)
    ap.add_argument("--njmax", type=int, default=None)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--profile", action="store_true", help="per-kernel GPU timing of 6 eager frames at the end")
    ap.add_argument("--worlds", type=int, default=1)
    ap.add_argument("--shift", type=float, nargs=3, default=None, help="framefix: translation added to every world [m]")
    ap.add_argument("--time-only", action="store_true", help="scaling mode: skip per-frame CPU metrics")
    ap.add_argument("--ref", default="auto", help="reference .npz (auto: refs/ref_<scenario>_best.npz)")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--label", default=None)
    ap.add_argument("--no-save-poses", dest="save_series", action="store_false", help="do not store body_q per frame")
    return ap


def parse(argv):
    ap = parser()
    args = ap.parse_args(argv)
    joined = " ".join(argv)
    for k, v in SCENARIO_DEFAULTS[args.scenario].items():
        if f"--{k}" not in joined:
            setattr(args, k, v)
    return resolve(args)


def ref_compare(args, rows, fps, body_q):
    """Errors against the reference (PoseMetrics of p38_hoberman_compare on both)."""
    from p38_hoberman_compare import PoseMetrics, errors

    path = os.path.join(REF_DIR, f"ref_{args.scenario}_best.npz") if args.ref == "auto" else args.ref
    if not path or not os.path.exists(path):
        return None, None
    ref = np.load(path)
    a0 = json.loads(str(ref["args"]))
    stride = a0["fps"] // fps if fps and a0["fps"] % fps == 0 else 0
    if stride < 1 or abs(a0["duration"] - args.duration) > 1e-9:
        return None, None
    G = make_sphere(argparse.Namespace(**a0))
    mass, com, _ = mass_properties(G, a0["density"])
    pm = PoseMetrics(G, mass, com)
    R0 = pm(ref["body_q"][::stride])
    M = pm(body_q)
    e = errors(M, R0, len(R0["com"]))
    n = len(e["com"])
    t = np.arange(len(R0["com"])) / fps
    out = dict(ref=os.path.basename(path))
    touch = np.flatnonzero(R0["min_gap"] < 1e-4)
    vref = ref["vcom"][::stride]
    vrun = np.array([r["vcom"] for r in rows])
    if len(touch):
        land = int(touch[0])
        imp = slice(land, min(len(t), land + round(0.25 * fps)))
        k = min(n - 1, land + round(0.1 * fps))
        out.update(
            t_land=float(t[land]),
            flight_com_err_max_mm=float(e["com"][:land].max()) if land > 0 else 0.0,
            impact_phi_peak_deg=float(np.degrees(M["phi"][imp].max())) if n > imp.stop else None,
            ref_impact_phi_peak_deg=float(np.degrees(R0["phi"][imp].max())),
            post_impact_vxy_err=float(np.linalg.norm(vrun[k, :2] - vref[k, :2])) if k < len(vrun) else None,
            post_impact_v_err=float(np.linalg.norm(vrun[k] - vref[k])) if k < len(vrun) else None,
        )
    i1 = min(n - 1, fps)
    out.update(
        com_err_at_1s_mm=float(e["com"][i1]), com_err_end_mm=float(e["com"][n - 1]), com_err_max_mm=float(np.nanmax(e["com"])),
        rot_err_end_deg=float(e["rot"][n - 1]), rot_err_max_deg=float(np.nanmax(e["rot"])),
        phi_err_max_deg=float(np.nanmax(e["phi"])), phi_err_end_deg=float(e["phi"][n - 1]),
        diverge_t_10mm=(lambda i: float(t[i[0]]) if len(i) else None)(np.flatnonzero(e["com"] > 10.0)),
        frames_compared=n,
    )
    return out, dict(com_err=e["com"], rot_err=e["rot"], phi_err=e["phi"], ref_phi=np.degrees(R0["phi"][:n]))


def run(argv, out_dir):
    args = parse(argv)
    label = args.label
    G = make_sphere(args)
    mass, com, inertia = mass_properties(G, args.density)
    st = initial_state(G, mass, com, args)
    dev = wp.get_device()
    gc.collect()
    wp.synchronize()
    mem_before = mem_now(dev)[0]
    reset_ok = reset_mem_high(dev.ordinal if hasattr(dev, "ordinal") else 0)
    t_build = time.perf_counter()
    N = args.worlds
    model, loops = build_model(G, st, args, N)
    if N == 1:
        dm = np.abs(model.body_mass.numpy() - mass).max() / mass.max()
        assert dm < 1e-5, dm
    solver, info = make_solver(model, args, len(loops), N)
    t_build = time.perf_counter() - t_build
    steel = args.solver == "steel"
    if not steel:
        mjm = solver.mj_model
        import mujoco

        free_j = [j for j in range(mjm.njnt) if mjm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE][0]
        zdof = int(mjm.jnt_dofadr[free_j]) + 2
        discrete = info["integrator"] == int(mujoco.mjtIntegrator.mjINT_DISCRETE)

    s0, s1 = model.state(), model.state()  # body_q already holds the scenario poses (links built there)
    bqd0 = np.concatenate([st["body_v"], st["body_w"]], 1)
    s0.body_qd.assign(np.tile(bqd0, (N, 1)).astype(np.float32))
    newton.eval_ik(model, s0, s0.joint_q, s0.joint_qd)
    q = s0.joint_q.numpy().reshape(N, -1)
    q[:, 7:] = (q[:, 7:] + math.pi) % (2 * math.pi) - math.pi
    s0.joint_q.assign(q.reshape(-1))
    newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
    model.joint_q.assign(s0.joint_q)
    model.joint_qd.assign(s0.joint_qd)
    s1.assign(s0)
    control = model.control()
    pipe = newton.CollisionPipeline(model) if (args.route == "newton" or steel) and args.scenario != "free" else None
    contacts = pipe.contacts() if pipe is not None else None
    dt = 1.0 / (args.fps * args.substeps)
    frames = round(args.duration * args.fps)
    nsteps = frames * args.substeps + 4 * args.substeps
    recbuf = wp.zeros((nsteps, 7), dtype=float)
    counter = wp.zeros(1, dtype=int)
    if not steel:
        d = solver.mjw_data
        efm_c = d.efm_c if discrete else d.qfrc_smooth
        efm_ca = d.efm_ca if discrete else d.qfrc_smooth
    nv1 = info["nv"]  # MJWarp model sizes are per world
    states = [s0, s1]

    def frame():
        for sub in range(args.substeps):
            si, so = states[sub % 2], states[(sub + 1) % 2]
            si.clear_forces()
            if pipe is not None:
                pipe.collide(si, contacts)
            solver.step(si, so, control, contacts, dt)
            if steel:
                continue
            wp.launch(rec_step, 1, inputs=[d.solver_niter, d.nefc, d.nacon, d.efc.Ma, d.qfrc_smooth, d.qfrc_constraint,
                                           efm_c, efm_ca, int(discrete), nv1, zdof, counter, recbuf])
        if args.substeps % 2:
            for k, v in vars(s1).items():
                if isinstance(v, wp.array) and getattr(s0, k) is not None:
                    wp.copy(getattr(s0, k), v)

    graph = None
    t_compile = time.perf_counter()
    if not args.no_graph:
        init = model.state()
        init.assign(s0)
        frame()
        wp.synchronize()
        s0.assign(init)
        s1.assign(init)
        if not steel:
            solver.mjw_data.qacc_warmstart.zero_()
        with wp.ScopedCapture() as cap:
            frame()
        graph = cap.graph
        counter.zero_()
        recbuf.zero_()
    t_compile = time.perf_counter() - t_compile
    met = FrameMetrics(G, mass, com, inertia, loops)
    rows = [met(s0.body_q.numpy()[: G.body_count], s0.body_qd.numpy()[: G.body_count])] if not args.time_only else []
    poses = [s0.body_q.numpy()[: G.body_count].astype(np.float32)] if not args.time_only else []
    frame_ms = []
    wp.synchronize()
    nan_frame = None
    t_run = time.perf_counter()
    for f in range(frames):
        tf = time.perf_counter()
        if graph is not None:
            wp.capture_launch(graph)
        else:
            frame()
        wp.synchronize()
        frame_ms.append((time.perf_counter() - tf) * 1e3)
        if args.time_only:
            if f % 10 == 0 and not np.isfinite(s0.body_q.numpy()[: G.body_count]).all():
                nan_frame = f + 1
                break
            continue
        bq, bqd = s0.body_q.numpy()[: G.body_count], s0.body_qd.numpy()[: G.body_count]
        r = met(bq, bqd)
        rows.append(r)
        poses.append(bq.astype(np.float32))
        if r["nan"] or r["gap_max"] > 0.05:
            nan_frame = f + 1
            break
    t_run = time.perf_counter() - t_run
    mem_cur, mem_high = mem_now(dev)
    rec = recbuf.numpy()[: int(min(counter.numpy()[0], nsteps))]
    fm = np.asarray(frame_ms)
    spf = args.substeps
    nfr = len(fm)
    # per-frame solver stats from the per-step record
    rec_f = rec[: nfr * spf].reshape(nfr, spf, 7) if (len(rec) >= nfr * spf and not steel) else None
    neq_rows = None
    summ = dict(label=label, argv=" ".join(argv), scenario=args.scenario, contact=args.scenario != "free",
                substeps=spf, dt=dt, fps=args.fps, frames=nfr, frames_planned=frames, worlds=N,
                nan_or_blowup_frame=nan_frame, info=info, build_s=t_build, compile_s=t_compile, run_s=t_run,
                mem_before_gib=mem_before, mem_high_gib=mem_high, mem_cur_gib=mem_cur, mem_reset_ok=reset_ok,
                ms_per_frame_mean=float(fm[2:].mean() if nfr > 3 else fm.mean()) if nfr else None,
                cuda_graph=graph is not None)
    if N > 1:
        summ["us_per_world_frame"] = summ["ms_per_frame_mean"] * 1e3 / N if summ["ms_per_frame_mean"] else None
    if rec_f is not None and nfr:
        niter = rec_f[:, :, 0]
        nefc = rec_f[:, :, 1]
        nacon = rec_f[:, :, 2]
        neq_rows = float(np.min(nefc)) if args.scenario == "free" else None
        res = rec_f[:, :, 3]
        scale = 1.0 / (info["meaninertia"] * max(1, nv1))
        incontact_step = nacon > 0
        cf = incontact_step.any(1)  # frames with any contact in the solver
        summ.update(
            niter_mean=float(niter.mean()), niter_max=int(niter.max()),
            niter_cap_frac=float(np.mean(niter >= info["iterations"])),
            niter_mean_contact=float(niter[incontact_step].mean()) if incontact_step.any() else None,
            niter_mean_nocontact=float(niter[~incontact_step].mean()) if (~incontact_step).any() else None,
            nefc_max=int(nefc.max()), nefc_mean=float(nefc.mean()), nefc_min=int(nefc.min()),
            nacon_max=int(nacon.max()), nacon_mean_contact=float(nacon[incontact_step].mean()) if incontact_step.any() else 0.0,
            residual_scaled_mean=float(np.mean(res) * scale), residual_scaled_max=float(np.max(res) * scale),
            residual_rel_mean=float(np.mean(res / np.maximum(1e-12, np.maximum(rec_f[:, :, 4], rec_f[:, :, 5])))),
            residual_rel_max=float(np.max(res / np.maximum(1e-12, np.maximum(rec_f[:, :, 4], rec_f[:, :, 5])))),
            residual_scaled_mean_contact=float(np.mean(res[incontact_step]) * scale) if incontact_step.any() else None,
            residual_scaled_mean_nocontact=float(np.mean(res[~incontact_step]) * scale) if (~incontact_step).any() else None,
            ms_per_frame_contact=float(fm[2:][cf[2:]].mean()) if cf[2:].any() else None,
            ms_per_frame_nocontact=float(fm[2:][~cf[2:]].mean()) if (~cf[2:]).any() else None,
            frames_with_contact=int(cf.sum()),
        )
        fz = rec_f[:, :, 6].mean(1)  # mean root-z constraint force per frame [N]
    else:
        fz = None
    series = {}
    if rows:
        key = lambda k: np.array([r[k] for r in rows])
        gmax, grms, touch = key("gap_max"), key("gap_rms"), key("n_touch") > 0
        summ.update(
            gap_max_mm=float(1e3 * gmax.max()), gap_rms_mm=float(1e3 * np.sqrt(np.mean(grms**2))),
            gap_max_contact_mm=float(1e3 * gmax[touch].max()) if touch.any() else None,
            gap_max_flight_mm=float(1e3 * gmax[~touch].max()) if (~touch).any() else None,
            gap_rms_contact_mm=float(1e3 * np.sqrt(np.mean(grms[touch] ** 2))) if touch.any() else None,
            gap_rms_flight_mm=float(1e3 * np.sqrt(np.mean(grms[~touch] ** 2))) if (~touch).any() else None,
            axis_max_deg=float(np.degrees(key("axis_max").max())),
            cvel_max_mm_s=float(1e3 * key("cvel_max").max()),
            cvel_max_contact_mm_s=float(1e3 * key("cvel_max")[touch].max()) if touch.any() else None,
            cvel_max_flight_mm_s=float(1e3 * key("cvel_max")[~touch].max()) if (~touch).any() else None,
            pen_max_mm=float(1e3 * key("pen_max").max()) if args.scenario != "free" else None,
            pen_rms_mm=float(1e3 * np.sqrt(np.mean(key("pen_max")[touch] ** 2))) if touch.any() else 0.0,
            phi_range_deg=[float(np.degrees(key("phi").min())), float(np.degrees(key("phi").max()))],
            phi_end_deg=float(np.degrees(key("phi")[-1])), phi_spread_max_deg=float(np.degrees(key("phi_spread").max())),
            com_end=key("com")[-1].tolist(), nan=bool(key("nan").any()) or nan_frame is not None,
        )
        t = np.arange(len(rows)) / args.fps
        com = key("com")
        if args.scenario == "free":  # analytic: COM ballistic, L about COM conserved
            g = np.array([0.0, 0.0, -9.81])
            c0, v0 = com[0], key("vcom")[0]
            exact = c0 + np.outer(t, v0) + 0.5 * np.outer(t * t, g)
            symp = c0 + np.outer(t, v0) + 0.5 * np.outer(t * (t + dt), g)  # semi-implicit Euler, exact recursion
            L = key("L")
            summ.update(
                free_com_err_analytic_max_mm=float(1e3 * np.linalg.norm(com - exact, axis=1).max()),
                free_com_err_discrete_ballistic_max_mm=float(1e3 * np.linalg.norm(com - symp, axis=1).max()),
                free_L_drift_rel_max=float(np.linalg.norm(L - L[0], axis=1).max() / max(1e-12, np.linalg.norm(L[0]))),
            )
        if args.scenario == "static":
            eq = st["static"]
            summ.update(
                static_phi_star_deg=eq["phi_star_deg"], static_phi_err_end_deg=float(np.degrees(key("phi")[-1]) - eq["phi_star_deg"]),
                static_phi_err_max_deg=float(np.abs(np.degrees(key("phi")) - eq["phi_star_deg"]).max()),
                static_weight_N=eq["weight_N"],
                static_gap_end_mm=float(1e3 * gmax[-1]), static_pen_end_mm=float(1e3 * key("pen_max")[-1]),
                static_com_drift_mm=float(1e3 * np.linalg.norm(com[-1] - com[0])),
                static_ke_end=float(key("ke")[-1]),
            )
            if fz is not None:
                fzl = fz[len(fz) // 2 :]
                summ.update(static_fn_mean_N=float(fzl.mean()), static_fn_err_rel=float(abs(fzl.mean() - eq["weight_N"]) / eq["weight_N"]),
                            static_fn_err_rel_max=float(np.abs(fzl - eq["weight_N"]).max() / eq["weight_N"]))
        cmp, cser = ref_compare(args, rows, args.fps, np.asarray(poses))
        if cmp:
            summ["ref"] = cmp
        # downsampled series (<= 300 points)
        stride = max(1, len(rows) // 300)
        series = dict(t=t[::stride], gap_max=1e3 * gmax[::stride], gap_rms=1e3 * grms[::stride], pen=1e3 * key("pen_max")[::stride],
                      phi=np.degrees(key("phi"))[::stride], com=com[::stride], cvel=1e3 * key("cvel_max")[::stride])
        if rec_f is not None:
            series["niter"] = rec_f[:, :, 0].mean(1)[::stride]
            series["nacon"] = rec_f[:, :, 2].max(1)[::stride]
            series["fz"] = fz[::stride]
            series["res_scaled"] = (rec_f[:, :, 3].mean(1) / (info["meaninertia"] * max(1, nv1)))[::stride]
            series["t_rec"] = (np.arange(nfr) + 1)[::stride] / args.fps
        if cser:
            series.update({k: v[::stride] for k, v in cser.items()})
    if args.profile and nan_frame is None:
        summ["profile"] = profile(frame)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, f"{label}.npz"), frame_ms=fm, rec=rec.astype(np.float32),
                        **({"body_q": np.asarray(poses), "vcom": np.array([r["vcom"] for r in rows])} if args.save_series and poses else {}),
                        **{f"s_{k}": np.asarray(v) for k, v in series.items()})
    json.dump(summ, open(os.path.join(out_dir, f"{label}.json"), "w"), indent=1, default=float)
    print("SUMMARY " + json.dumps({k: v for k, v in summ.items() if k not in ("info", "profile")}, default=float), flush=True)
    del graph, solver, model, s0, s1, states, recbuf, pipe, contacts
    gc.collect()
    wp.synchronize()
    return summ


def profile(frame, nf=6):
    import collections

    frame()
    wp.synchronize()
    wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMCPY | wp.TIMING_MEMSET)
    for _ in range(nf):
        frame()
    wp.synchronize()
    res = wp.timing_end()
    agg = collections.defaultdict(lambda: [0.0, 0])
    for r in res:
        agg[r.name][0] += r.elapsed
        agg[r.name][1] += 1
    tot = sum(v[0] for v in agg.values())
    top = sorted(agg.items(), key=lambda kv: -kv[1][0])
    return dict(total_ms=tot / nf, ops=len(res) / nf, kernels=[(n, t / nf, k // nf) for n, (t, k) in top[:40]])


def main():
    if "--batch" in sys.argv:
        i = sys.argv.index("--batch")
        batch = sys.argv[i + 1]
        out_dir = sys.argv[sys.argv.index("--out-dir") + 1]
        lines = [ln.strip() for ln in open(batch) if ln.strip() and not ln.startswith("#")]
        for ln in lines:
            label, rest = ln.split("|", 1)
            if os.path.exists(os.path.join(out_dir, f"{label}.json")):
                continue
            argv = shlex.split(rest) + ["--label", label]
            t0 = time.perf_counter()
            try:
                run(argv, out_dir)
            except (Exception, SystemExit) as e:  # record the failure and continue with the batch
                tb = traceback.format_exc()
                print(f"FAILED {label}: {e}\n{tb}", flush=True)
                json.dump(dict(label=label, argv=" ".join(argv), error=f"{type(e).__name__}: {e}", traceback=tb[-3000:]),
                          open(os.path.join(out_dir, f"{label}.json"), "w"), indent=1)
            print(f"[{label}] {time.perf_counter() - t0:.1f} s", flush=True)
        return
    argv = sys.argv[1:]
    a = parse(argv)
    run(argv, a.out_dir)


if __name__ == "__main__":
    main()
