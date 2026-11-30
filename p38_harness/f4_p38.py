"""f4_p38 (family F4 agent): tw_p38 plus ``--sample-extra K``: K more measured worlds picked at evenly spaced
distances from the origin (radial quantiles of the world grid), for error-vs-position plots. Every per-world summary
carries its grid offset [m] and distance [m]; ``worst`` stays the max over the standard sample (world 0, 9 interior
worlds, the last world) and ``worst_all`` adds the extra worlds.

tw_p38 (throw agent): cc_p38 plus per-frame series, a per-substep impact window and a collision cadence.

Extra flags: ``--series`` saves world 0's per-frame series (vcom, phi, n_touch, pen, gap, contacts, rows) to
<label>.series.npz; ``--fine F0 F1`` runs frames [F0, F1) eagerly and records world 0's COM velocity, phi and the
contact count after every substep (timing then excludes nothing: use separate runs for timing); ``--collide-every N``
runs the collision pipeline on every N-th substep only (the other substeps reuse the contact set).

cc_p38 (ccompact agent): dc_p38 (P38 Hoberman sphere drop / throw / static) with accuracy on sampled worlds.

Same model, solvers, metrics and float64 references as dc_p38.py (directcontacts agent). Every run measures world 0,
9 worlds spread over the interior and the last world (cc_common.sample_worlds) each frame, outside the timed CUDA-graph
replay, each against the reference (impact angle, loop gap, penetration, COM, post-impact velocity, static angle).
World 0's fields stay at the top level (dc_p38's summary); ``worlds`` holds the per-world fields and ``worst`` the
max over the sampled worlds. ``--profile`` (per-kernel timing) and ``--breakdown`` (buffer bytes per owner).
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time

import numpy as np
import warp as wp

import newton
import dc_p38 as B
from cc_common import Fk64, precise_world_poses, PenStats, buffer_breakdown, ds_phases, health_update, profile, sample_worlds, world_offsets
from p38_hoberman_geometry import mass_properties, quat_xyzw_to_matrix
from p38_hoberman_reference import make_sphere
from p43h_common import initial_state


def world_summary(args, rows, poses, st, dt):
    key = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    gmax, grms, touch = key("gap_max"), key("gap_rms"), key("n_touch") > 0
    s = dict(
        gap_max_mm=float(1e3 * gmax.max()),
        gap_rms_mm=float(1e3 * np.sqrt(np.mean(grms**2))),
        axis_max_deg=float(np.degrees(key("axis_max").max())),
        cvel_max_mm_s=float(1e3 * key("cvel_max").max()),
        pen_max_mm=float(1e3 * key("pen_max").max()),
        phi_range_deg=[float(np.degrees(key("phi").min())), float(np.degrees(key("phi").max()))],
        phi_end_deg=float(np.degrees(key("phi")[-1])),
        com_end=key("com")[-1].tolist(),
        nan=bool(key("nan").any()),
    )
    if args.scenario == "static":
        eq = st["static"]
        s.update(
            static_phi_star_deg=eq["phi_star_deg"],
            static_phi_err_end_deg=float(np.degrees(key("phi")[-1]) - eq["phi_star_deg"]),
            static_phi_err_max_deg=float(np.abs(np.degrees(key("phi")) - eq["phi_star_deg"]).max()),
            static_com_drift_mm=float(1e3 * np.linalg.norm(key("com")[-1] - key("com")[0])),
        )
    cmp, _ = B.ref_compare(args, rows, args.fps, np.asarray(poses))
    if cmp:
        s["ref"] = cmp
        s["flight"] = flight_metrics(args, rows)
    return s


def flight_metrics(args, rows):
    """First-bounce errors while the reference is airborne (throw agent): COM velocity [m/s] at the reference's
    first-touch frame + 3 and + 4 (t = 0.44 and 0.46 s), where the reference has left the ground after the first
    impact and has not landed again (second touchdown 0.485 s). Horizontal error = the first impact's friction
    impulse, vertical error = the rebound. Also the run's second touchdown time [s] (first frame with a touching
    sphere after a frame with none, after the first touch), from the per-frame n_touch."""
    if args.scenario != "throw":
        return None
    path = os.path.join(B.REF_DIR, f"ref_{args.scenario}_best.npz") if args.ref == "auto" else args.ref
    if not path or not os.path.exists(path):
        return None
    ref = np.load(path)
    a0 = json.loads(str(ref["args"]))
    stride = a0["fps"] // args.fps
    vref = ref["vcom"][::stride]
    touch = np.flatnonzero(ref["min_gap"][::stride] < 1e-4)
    if not len(touch):
        return None
    land = int(touch[0])
    v = np.array([r["vcom"] for r in rows])
    ks = [k for k in (land + 3, land + 4) if k < len(v)]
    if not ks:
        return None
    exy = [float(np.linalg.norm(v[k, :2] - vref[k, :2])) for k in ks]
    ez = [float(abs(v[k, 2] - vref[k, 2])) for k in ks]
    nt = np.array([r["n_touch"] for r in rows])
    first = np.flatnonzero(nt > 0)
    td2 = None
    if len(first):
        off = np.flatnonzero(nt[first[0]:] == 0)
        if len(off):
            again = np.flatnonzero(nt[first[0] + off[0]:] > 0)
            td2 = float((first[0] + off[0] + again[0]) / args.fps) if len(again) else None
    return dict(frames=ks, vxy_err=max(exy), vz_err=max(ez), td2_frame_s=td2)


def worst(per_world, scenario):
    out = {}
    for k in ("gap_max_mm", "pen_max_mm", "axis_max_deg"):
        out[k] = max(w[k] for w in per_world)
    refs = [w.get("ref") or {} for w in per_world]
    for k in ("com_err_at_1s_mm", "phi_err_max_deg", "post_impact_vxy_err", "flight_com_err_max_mm"):
        v = [r[k] for r in refs if r.get(k) is not None]
        out[k] = max(v) if v else None
    fl = [w.get("flight") or {} for w in per_world]
    for k in ("vxy_err", "vz_err"):
        v = [f[k] for f in fl if f.get(k) is not None]
        out[f"flight_{k}"] = max(v) if v else None
    pk = [r["impact_phi_peak_deg"] for r in refs if r.get("impact_phi_peak_deg") is not None]
    out["impact_phi_peak_deg_range"] = [min(pk), max(pk)] if pk else None
    if scenario == "static":
        out["static_phi_err_end_abs_deg"] = max(abs(w["static_phi_err_end_deg"]) for w in per_world)
    out["nan"] = any(w["nan"] for w in per_world)
    return out


def run(argv, out_dir):
    extra = {"--profile": False, "--breakdown": False, "--series": False}
    fine = None
    if "--fine" in argv:
        i = argv.index("--fine")
        fine = (int(argv[i + 1]), int(argv[i + 2]))
        argv = argv[:i] + argv[i + 3 :]
    pwin = None
    if "--profile-window" in argv:
        i = argv.index("--profile-window")
        pwin = (int(argv[i + 1]), int(argv[i + 2]))
        argv = argv[:i] + argv[i + 3 :]
    collide_every = 1
    if "--collide-every" in argv:
        i = argv.index("--collide-every")
        collide_every = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    for k in list(extra):
        if k in argv:
            extra[k] = True
            argv = [a for a in argv if a != k]
    # Contact capacity per world (the collision pipeline's and Steel's per-contact buffers); dc_p38 uses
    # max(512, 8 bodies) per world.
    sample_extra = 0
    if "--sample-extra" in argv:
        i = argv.index("--sample-extra")
        sample_extra = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    cmax = None
    if "--contact-max-per-world" in argv:
        i = argv.index("--contact-max-per-world")
        cmax = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    args = B.parse(argv)
    label = args.label
    G = make_sphere(args)
    mass, com, inertia = mass_properties(G, args.density)
    st = initial_state(G, mass, com, args)
    N = args.worlds
    nb = G.body_count
    t_build = time.perf_counter()
    model, loops = B.build_model(G, st, args, N)
    if cmax is not None:
        model.rigid_contact_max = cmax * N
    solver, info = B.make_solver(model, args, len(loops), N)
    t_build = time.perf_counter() - t_build
    steel = args.solver == "steel"
    s0, s1 = model.state(), model.state()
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
    states = [s0, s1]

    def frame():
        for sub in range(args.substeps):
            si, so = states[sub % 2], states[(sub + 1) % 2]
            si.clear_forces()
            if pipe is not None and sub % collide_every == 0:
                pipe.collide(si, contacts)
            solver.step(si, so, control, contacts, dt)
        if args.substeps % 2:
            for k, v in vars(s1).items():
                if isinstance(v, wp.array) and getattr(s0, k) is not None:
                    wp.copy(getattr(s0, k), v)

    fine_rec = []

    def frame_fine(f):
        for sub in range(args.substeps):
            si, so = states[sub % 2], states[(sub + 1) % 2]
            si.clear_forces()
            if pipe is not None and sub % collide_every == 0:
                pipe.collide(si, contacts)
            solver.step(si, so, control, contacts, dt)
            wp.synchronize()
            bqd = so.body_qd.numpy()[:nb].astype(np.float64)
            bq = so.body_q.numpy()[:nb].astype(np.float64)
            r = met(bq, bqd)
            nc = int(contacts.rigid_contact_count.numpy()[0]) if contacts is not None else 0
            fine_rec.append((f + (sub + 1) / args.substeps, *r["vcom"], r["phi"], r["n_touch"], r["min_gap"], nc))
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
    t_compile = time.perf_counter() - t_compile
    met = B.FrameMetrics(G, mass, com, inertia, loops)
    std_sample = sample_worlds(N)
    offs = world_offsets(N, (1.0, 1.0, 0.0)) + np.asarray(args.shift or (0.0, 0.0, 0.0))[None, :]
    sample = list(std_sample)
    if sample_extra and N > 1:
        dist = np.linalg.norm(offs[:, :2], axis=1)
        order = np.argsort(dist, kind="stable")
        picks = order[np.linspace(0, N - 1, sample_extra).round().astype(int)]
        sample = sorted({*sample, *[int(x) for x in picks]})
    offset = {w: offs[w] for w in sample}
    rows = {w: [] for w in sample}
    poses = {w: [] for w in sample}

    pen = PenStats()
    nframe = [0]

    fk64 = Fk64(model, N)
    fk_dev = [0.0, 0]

    def measure():
        out = []
        bq_all, q_all = s0.body_q.numpy(), s0.joint_q.numpy()
        for w in sample:
            bq = precise_world_poses(fk64, fk_dev, q_all, w, bq_all[w * nb : (w + 1) * nb].astype(np.float64))
            bq[:, :3] -= offset[w]
            # Penetration of every collision sphere from the shared geometry: -(bottom height), ground at z = 0.
            cen = G.sphere_centres(bq[:, :3], quat_xyzw_to_matrix(bq[:, 3:7]))
            pen.add(w, nframe[0] / args.fps, -(cen[:, 2] - G.sphere_radius))
            r = met(bq, s0.body_qd[w * nb : (w + 1) * nb].numpy())
            rows[w].append(r)
            poses[w].append(bq.astype(np.float32))
            out.append(r)
        return out

    measure()
    frame_ms, nan_frame, max_rows, health = [], None, 0, {}
    ser_nc, ser_rows = [0], [0]
    pw_agg, pw_n = {}, [0]
    wp.synchronize()
    t_run = time.perf_counter()
    for f in range(frames):
        tf = time.perf_counter()
        if pwin is not None and pwin[0] <= f < pwin[1]:
            # Eager frames under Warp's kernel timing (the run continues through them).
            wp.synchronize()
            wp.timing_begin(cuda_filter=wp.TIMING_KERNEL | wp.TIMING_MEMCPY | wp.TIMING_MEMSET)
            frame()
            wp.synchronize()
            for rr in wp.timing_end():
                a = pw_agg.setdefault(rr.name, [0.0, 0])
                a[0] += rr.elapsed
                a[1] += 1
            pw_n[0] += 1
        elif fine is not None and fine[0] <= f < fine[1]:
            frame_fine(f)
        elif graph is not None:
            wp.capture_launch(graph)
        else:
            frame()
        wp.synchronize()
        frame_ms.append((time.perf_counter() - tf) * 1e3)
        nframe[0] = f + 1
        rs = measure()
        health_update(health, solver, contacts)
        if extra["--series"]:
            ser_nc.append(int(contacts.rigid_contact_count.numpy()[0]) if contacts is not None else 0)
            ser_rows.append(int(solver._constraint_count.numpy()[0]) if steel else int(solver.mjw_data.nefc.numpy()[0]))
        if steel:
            max_rows = max(max_rows, int(solver._constraint_count.numpy().max()))
        if any(r["nan"] or r["gap_max"] > 0.05 for r in rs):
            nan_frame = f + 1
            break
    t_run = time.perf_counter() - t_run
    fm = np.asarray(frame_ms)
    nfr = len(fm)
    per_world = []
    for w in sample:
        s = world_summary(args, rows[w], poses[w], st, dt)
        s["world"] = w
        s["offset_m"] = [float(x) for x in offs[w]]
        s["dist_m"] = float(np.linalg.norm(offs[w, :2]))
        s["std_sample"] = w in std_sample
        # Per-frame worst loop gap [mm] and touching-sphere count of this world (throw agent: when gap spikes occur).
        s["gap_series_mm"] = [round(1e3 * x["gap_max"], 4) for x in rows[w]]
        s["n_touch_series"] = [int(x["n_touch"]) for x in rows[w]]
        per_world.append(s)
    summ = dict(label=label, argv=" ".join(argv), scenario=args.scenario, substeps=args.substeps, dt=dt, fps=args.fps,
                frames=nfr, frames_planned=frames, worlds_n=N, nan_or_blowup_frame=nan_frame, info=info,
                build_s=t_build, compile_s=t_compile, run_s=t_run, cuda_graph=graph is not None,
                ms_per_frame_mean=float(fm[2:].mean() if nfr > 3 else fm.mean()) if nfr else None,
                steel_rows_max=max_rows or None, sampled_worlds=sample)
    summ["us_per_world_frame"] = summ["ms_per_frame_mean"] * 1e3 / N if summ["ms_per_frame_mean"] else None
    summ.update({k: v for k, v in per_world[0].items() if k != "world"})
    summ["nan"] = summ["nan"] or nan_frame is not None
    summ["health"] = health
    summ["fk64"] = dict(max_dev_m=fk_dev[0], fallback_measurements=fk_dev[1])
    # Steady contact: everything after first impact + 50 ms per world (drop, throw); the static scene starts at rest.
    t_imp = {}
    for w_, t_, _d in pen.samples:
        t_imp.setdefault(w_, t_)
    summ["penetration"] = pen.summary(None if args.scenario == "static" else (lambda w_, t_: t_ > t_imp[w_] + 0.05))
    summ["worlds"] = per_world
    summ["worst"] = worst([w for w in per_world if w["std_sample"]], args.scenario)
    if sample_extra:
        summ["worst_all"] = worst(per_world, args.scenario)
    if steel and getattr(solver, "_closure_direct_sparse", None) is not None:
        summ["ds_info"] = solver._closure_direct_sparse.info
        summ["ds_status"] = solver._closure_direct_sparse.status.numpy().tolist()
        summ["ds_phase_us"] = ds_phases(solver, N)
    if extra["--breakdown"]:
        summ["breakdown"] = buffer_breakdown(N, solver=solver, pipe=pipe, contacts=contacts, model=model, s0=s0, s1=s1)
    if extra["--profile"] and nan_frame is None:
        summ["profile"] = profile(frame)
    os.makedirs(out_dir, exist_ok=True)
    summ["collide_every"] = collide_every
    if pw_n[0]:
        top = sorted(pw_agg.items(), key=lambda kv: -kv[1][0])
        summ["profile_window"] = dict(frames=list(pwin), n=pw_n[0], total_ms=sum(v[0] for v in pw_agg.values()) / pw_n[0],
                                      kernels=[(k, v[0] / pw_n[0], v[1] // pw_n[0]) for k, v in top[:80]])
    if extra["--series"] or fine is not None:
        r0 = rows[0]
        ser = dict(t=np.arange(len(r0)) / args.fps, vcom=np.array([r["vcom"] for r in r0]),
                   phi=np.array([r["phi"] for r in r0]), n_touch=np.array([r["n_touch"] for r in r0]),
                   pen=np.array([r["pen_max"] for r in r0]), gap=np.array([r["gap_max"] for r in r0]),
                   com=np.array([r["com"] for r in r0]), L=np.array([r["L"] for r in r0]),
                   ke=np.array([r["ke"] for r in r0]))
        if extra["--series"]:
            ser.update(contacts=np.array(ser_nc), rows=np.array(ser_rows))
        if fine_rec:
            ser["fine"] = np.array(fine_rec)
        np.savez(os.path.join(out_dir, f"{label}.series.npz"), **ser)
    json.dump(summ, open(os.path.join(out_dir, f"{label}.json"), "w"), indent=1, default=float)
    print("SUMMARY " + json.dumps({k: v for k, v in summ.items() if k not in ("info", "profile", "worlds", "breakdown")},
                                  default=float), flush=True)
    del graph, solver, model, s0, s1, states, pipe, contacts
    gc.collect()
    return summ


def main():
    argv = sys.argv[1:]
    out_dir = argv[argv.index("--out-dir") + 1] if "--out-dir" in argv else "."
    run(argv, out_dir)


if __name__ == "__main__":
    main()
