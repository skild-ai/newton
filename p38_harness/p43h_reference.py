# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""P43h reference: P38's reduced-coordinate Hoberman reference (unchanged dynamics) with two more scenarios.

Same integrator as ``p38_hoberman_reference.py`` (Kane's method in (p, R, phi), Moreau stepping, hard Coulomb contact
with equal relative compliance 0.02 diag(W), exact stick solve then semismooth Newton on Alart-Curnier). Adds:
  --scenario static  start at the frictionless static equilibrium phi* on the ground (p43h_common.static_equilibrium)
  --scenario free    the throw's initial state with contacts switched off (gravity-only flight)
and records the total contact normal force per frame (mean over the frame's steps of sum lambda_n / h) [N].
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

import p38_hoberman_reference as P
from p38_hoberman_geometry import mass_properties, matrix_to_quat_xyzw, rotvec_to_matrix
from p43h_common import SCENARIO_DEFAULTS, initial_state, resolve


def main():
    ap = argparse.ArgumentParser(description="P43h reference (P38 reduced coordinates + static/free scenarios).")
    P.add_throw_args(ap)
    ap._option_string_actions["--scenario"].choices = ["throw", "drop", "static", "free"]
    ap.add_argument("--dt", type=float, default=1e-4)
    ap.add_argument("--margin", type=float, default=0.005)
    ap.add_argument("--baumgarte", type=float, default=0.1)
    ap.add_argument("--compliance", type=float, default=0.02)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    for k, v in SCENARIO_DEFAULTS[args.scenario].items():
        if f"--{k}" not in " ".join(os.sys.argv):
            setattr(args, k, v)
    resolve(args)
    args.label = args.label or f"ref_{args.scenario}_dt{args.dt:g}"
    no_contact = args.scenario == "free"

    G = P.make_sphere(args)
    mass, com, inertia = mass_properties(G, args.density)
    sim = P.ReducedHoberman(G, mass, com, inertia, args.ke, args.kd, args.mu)
    st = initial_state(G, mass, com, args)
    p, R, phi = st["p"].copy(), st["R"].copy(), float(st["phi"])
    nu = np.concatenate([st["v_o"], st["omega"], [0.0]])
    h = args.dt
    spf = round(1.0 / (args.fps * h))
    assert abs(spf * h * args.fps - 1) < 1e-9
    frames = round(args.duration * args.fps)
    lam_prev = {}
    keys = ("t", "p", "R", "phi", "nu", "com", "vcom", "L", "E", "ke", "contacts", "min_gap", "fn_sum")
    rec = {k: [] for k in keys}
    body_q = []
    Mt = mass.sum()
    t0 = time.perf_counter()

    def record(t, M, k, ncon, fn):
        r_com = k["pos0"] + np.einsum("bij,bj->bi", k["R0"], com)
        xb = p + r_com @ R.T
        c = (mass[:, None] * xb).sum(0) / Mt
        Rr1 = (k["rho1"] * sim.e + np.cross(k["w"], np.einsum("bij,bj->bi", k["R0"], com))) @ R.T
        vb = nu[:3] + np.cross(nu[3:6], r_com @ R.T) + Rr1 * nu[6]
        wb = nu[3:6] + (k["w"] @ R.T) * nu[6]
        Rb = R @ k["R0"]
        Iw = Rb @ inertia @ np.transpose(Rb, (0, 2, 1))
        L = (mass[:, None] * np.cross(xb - c, vb)).sum(0) + np.einsum("bij,bj->i", Iw, wb)
        kin = 0.5 * nu @ M @ nu
        pe = Mt * (-sim.g) @ c + 0.5 * sim.n_drive * args.ke * k["thA"] ** 2
        cen = p + (k["pos0"][G.sphere_body] + np.einsum("bij,bj->bi", k["R0"][G.sphere_body], G.sphere_local)) @ R.T
        for kk, v in (("t", t), ("p", p.copy()), ("R", R.copy()), ("phi", phi), ("nu", nu.copy()), ("com", c),
                      ("vcom", (mass[:, None] * vb).sum(0) / Mt), ("L", L), ("E", kin + pe), ("ke", kin),
                      ("contacts", ncon), ("min_gap", float(np.min(cen[:, 2] - G.sphere_radius))), ("fn_sum", fn)):
            rec[kk].append(v)
        q = np.zeros((G.body_count, 7), np.float32)
        q[:, :3] = p + k["pos0"] @ R.T
        q[:, 3:] = matrix_to_quat_xyzw(Rb)
        body_q.append(q)

    M, rhs, k = sim.dynamics(R, phi, nu)
    record(0.0, M, k, 0, 0.0)
    for f in range(frames):
        ncon_frame, fn_acc = 0, 0.0
        for _ in range(spf):
            M, rhs, k = sim.dynamics(R, phi, nu)
            Minv = np.linalg.inv(M)
            nu_f = nu + h * (Minv @ rhs)
            if no_contact:
                idx = []
            else:
                idx, gap, J = sim.contact_rows(p, R, k, args.margin)
            if len(idx):
                Jf = J.reshape(-1, 7)
                W = Jf @ Minv @ Jf.T
                bvec = Jf @ nu_f
                target = np.where(gap > 0, -gap / h, -args.baumgarte * gap / h)
                lam = np.concatenate([lam_prev.get(int(i), np.zeros(3)) for i in idx])
                MinvJT = Minv @ Jf.T
                P.solve_contacts(W, bvec, target, args.mu, lam, MinvJT, max(1e-3, float(np.abs(nu_f).max())), args.compliance)
                nu = nu_f + MinvJT @ lam
                lam_prev = {int(i): lam[3 * j : 3 * j + 3].copy() for j, i in enumerate(idx)}
                ncon_frame = max(ncon_frame, int(np.sum(lam[0::3] > 0)))
                fn_acc += float(lam[0::3].sum()) / h
            else:
                nu = nu_f
                lam_prev = {}
            p = p + h * nu[:3]
            R = P.rotvec_to_matrix(h * nu[3:6]) @ R
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            phi = phi + h * nu[6]
        M, rhs, k = sim.dynamics(R, phi, nu)
        record((f + 1) / args.fps, M, k, ncon_frame, fn_acc / spf)
        if (f + 1) % args.fps == 0 or f == frames - 1:
            print(f"  t {(f + 1) / args.fps:5.2f}  com {np.round(rec['com'][-1], 5)}  phi {math.degrees(phi):9.5f}  "
                  f"fn {rec['fn_sum'][-1]:.5f} N  contacts {ncon_frame}  min gap {1e3 * rec['min_gap'][-1]:.4f} mm  "
                  f"wall {time.perf_counter() - t0:.0f} s", flush=True)
    os.makedirs(args.out_dir, exist_ok=True)
    out = {k: np.asarray(v) for k, v in rec.items()}
    extra = {}
    if "static" in st:
        extra = {f"static_{k}": v for k, v in st["static"].items()}
    np.savez_compressed(os.path.join(args.out_dir, f"{args.label}.npz"), body_q=np.asarray(body_q), mass=mass,
                        args=json.dumps(vars(args)), **out, **extra)
    summ = dict(label=args.label, scenario=args.scenario, dt=h, frames=frames, total_mass=float(Mt),
                com_end=out["com"][-1].tolist(), phi_end_deg=float(np.degrees(out["phi"][-1])),
                phi_range_deg=[float(np.degrees(out["phi"].min())), float(np.degrees(out["phi"].max()))],
                min_gap_mm=float(1e3 * out["min_gap"].min()), fn_end=float(out["fn_sum"][-1]),
                wall_s=time.perf_counter() - t0, **{k: (float(v) if np.isscalar(v) else v) for k, v in extra.items()})
    print("SUMMARY " + json.dumps(summ), flush=True)
    json.dump(summ, open(os.path.join(args.out_dir, f"{args.label}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
