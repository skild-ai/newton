# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""P38 comparison: every run against the finest reference, with metrics computed identically from body poses.

Per frame, from ``body_q`` alone: mechanism COM (body masses and COMs from ``p38_hoberman_geometry``), orientation
(Kabsch fit of the 30 connector directions, which is insensitive to the scissor angle), mean scissor angle phi,
worst joint anchor gap, lowest contact-sphere clearance. Errors against the reference: COM [mm], orientation [deg],
phi [deg]. The second-finest reference gives the reference's own uncertainty, and the divergence time is the first
frame at which the COM error exceeds ``--diverge-mm``.

Usage::

    python p38_hoberman_compare.py --runs logs/probes/p38 --out logs/probes/p38/compare.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import numpy as np

from p38_hoberman_geometry import (
    kabsch,
    mass_properties,
    quat_xyzw_to_matrix,
    rotation_angle,
)
from p38_hoberman_reference import make_sphere


class PoseMetrics:
    def __init__(self, G, mass, com):
        self.G, self.m, self.c = G, mass, com
        self.dirs = G.verts  # connector directions in the mechanism frame

    def __call__(self, body_q):
        """body_q [F, B, 7] -> dict of per-frame arrays."""
        G = self.G
        F = body_q.shape[0]
        out = {k: [] for k in ("com", "R", "phi", "gap_max", "min_gap")}
        for f in range(F):
            bq = body_q[f].astype(np.float64)
            if not np.isfinite(bq).all():  # a diverged run: keep the frame count, mark it missing
                for k, v in (("com", np.full(3, np.nan)), ("R", np.full((3, 3), np.nan)), ("phi", np.nan), ("gap_max", np.nan), ("min_gap", np.nan)):
                    out[k].append(v)
                continue
            pos, R = bq[:, :3], quat_xyzw_to_matrix(bq[:, 3:7])
            xc = pos + np.einsum("bij,bj->bi", R, self.c)
            out["com"].append((self.m[:, None] * xc).sum(0) / self.m.sum())
            conn = pos[:30]
            out["R"].append(kabsch(self.dirs, conn - conn.mean(0)))
            out["phi"].append(G.measure_phi(pos, R).mean())
            out["gap_max"].append(G.joint_gaps(pos, R)[0].max())
            cen = G.sphere_centres(pos, R)
            out["min_gap"].append(np.min(cen[:, 2] - G.sphere_radius))
        return {k: np.asarray(v) for k, v in out.items()}


def errors(a, b, n):
    n = min(n, len(a["com"]), len(b["com"]))
    return dict(
        com=1e3 * np.linalg.norm(a["com"][:n] - b["com"][:n], axis=1),
        rot=np.degrees(rotation_angle(a["R"][:n] @ np.transpose(b["R"][:n], (0, 2, 1)))),
        phi=np.degrees(np.abs(a["phi"][:n] - b["phi"][:n])),
    )


def first_above(x, thr, t):
    i = np.flatnonzero(x > thr)
    return float(t[i[0]]) if len(i) else None


def main():
    ap = argparse.ArgumentParser(description="P38 comparison against the reduced-coordinate reference.")
    ap.add_argument("--runs", default="logs/probes/p38", help="directory with <label>.npz/.json outputs")
    ap.add_argument("--diverge-mm", type=float, default=10.0)
    ap.add_argument("--out", default=None, help="comparison JSON (default <runs>/compare.json)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.runs, "*.npz")))
    refs = sorted([f for f in files if os.path.basename(f).startswith("ref_dt")], key=lambda f: json.loads(str(np.load(f)["args"]))["dt"])
    assert refs, "no reference_*.npz in --runs"
    a0 = json.loads(str(np.load(refs[0])["args"]))
    G = make_sphere(argparse.Namespace(**a0))
    mass, com, _ = mass_properties(G, a0["density"])
    pm = PoseMetrics(G, mass, com)
    fps = a0["fps"]

    ref = np.load(refs[0])
    R0 = pm(ref["body_q"])
    t = np.arange(len(R0["com"])) / fps
    land = int(np.flatnonzero(R0["min_gap"] < 1e-4)[0])  # first frame in contact
    result = dict(reference=os.path.basename(refs[0]), fps=fps, t_land=float(t[land]), diverge_mm=args.diverge_mm, runs={})
    series = dict(t=t.tolist(), ref=dict(com=R0["com"].tolist(), phi=np.degrees(R0["phi"]).tolist(), ke=ref["ke"].tolist()))
    impact = slice(land, min(len(t), land + round(0.25 * fps)))
    ref_phi_peak = float(np.degrees(R0["phi"][impact].max()))
    for f in files:
        name = os.path.basename(f)[:-4]
        if f == refs[0]:
            continue
        d = np.load(f)
        M = pm(d["body_q"])
        e = errors(M, R0, len(t))
        n = len(e["com"])
        js = os.path.join(args.runs, name + ".json")
        summ = json.load(open(js)) if os.path.exists(js) else {}
        flight = slice(0, land)
        r = dict(
            frames=n - 1,
            ms_per_frame=summ.get("ms_per_frame_mean"),
            wall_s=summ.get("wall_s"),
            flight_com_err_max_mm=float(e["com"][flight].max()),
            flight_rot_err_max_deg=float(e["rot"][flight].max()),
            flight_phi_err_max_deg=float(e["phi"][flight].max()),
            impact_phi_peak_deg=float(np.degrees(M["phi"][impact].max())) if n > impact.stop else None,
            ref_impact_phi_peak_deg=ref_phi_peak,
            com_err_at_1s_mm=float(e["com"][min(n - 1, fps)]),
            com_err_end_mm=float(e["com"][-1]),
            rot_err_end_deg=float(e["rot"][-1]),
            diverge_t=first_above(e["com"], args.diverge_mm, t),
            gap_max_mm=float(1e3 * M["gap_max"].max()),
            penetration_max_mm=float(max(0.0, -1e3 * M["min_gap"].min())),
            travel_m=float(np.linalg.norm(M["com"][n - 1, :2] - M["com"][0, :2])),
            ref_travel_m=float(np.linalg.norm(R0["com"][n - 1, :2] - R0["com"][0, :2])),
            nan=bool(np.isnan(d["body_q"]).any()),
        )
        result["runs"][name] = r
        series[name] = dict(
            com=M["com"].tolist(),
            phi=np.degrees(M["phi"]).tolist(),
            com_err=e["com"].tolist(),
            rot_err=e["rot"].tolist(),
            gap_max=(1e3 * M["gap_max"]).tolist(),
            ke=d["ke"].tolist() if "ke" in d else None,
        )
    out = args.out or os.path.join(args.runs, "compare.json")
    json.dump(dict(result=result, series=series), open(out, "w"))
    print(f"reference {result['reference']}  landing at {result['t_land']:.2f} s  impact phi peak {ref_phi_peak:.2f} deg")
    hdr = f"{'run':28s} {'flight mm':>9s} {'phi pk':>7s} {'@1s mm':>8s} {'end mm':>8s} {'div s':>6s} {'gap mm':>8s} {'pen mm':>7s} {'ms/fr':>7s}"
    print(hdr)
    for k, r in sorted(result["runs"].items()):
        print(
            f"{k:28s} {r['flight_com_err_max_mm']:9.3f} {r['impact_phi_peak_deg'] or float('nan'):7.2f} "
            f"{r['com_err_at_1s_mm']:8.2f} {r['com_err_end_mm']:8.1f} {r['diverge_t'] if r['diverge_t'] is not None else '-':>6} "
            f"{r['gap_max_mm']:8.3f} {r['penetration_max_mm']:7.2f} {r['ms_per_frame'] or float('nan'):7.1f}"
        )


if __name__ == "__main__":
    main()
