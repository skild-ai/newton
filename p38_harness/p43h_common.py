# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""P43h shared helpers: scenarios (throw, drop, static, free) for the P38 Hoberman sphere, and the static equilibrium.

Scenarios (all share the P38 sphere, drives, mu 0.5, restitution 0):
  throw   P38 default throw (0.3 m clearance, v0 (1.5, 0, 1) m/s, w0 (0, 6, 2) rad/s), 3 s at 50 fps
  drop    P38 drop: 5-fold axis down (pentagon of outer nodes lands together), at rest, 1.2 s at 200 fps
  static  drop orientation, resting on the ground at the frictionless static equilibrium phi*, zero velocity, 1 s at 50 fps
  free    the throw's initial state with no ground: gravity-only flight (contact-free control), 1 s at 50 fps

Static equilibrium (frictionless, 5 symmetric support points). With the orientation fixed by symmetry and the lowest
contact spheres touching z = 0, the configuration has one coordinate phi; the potential is
    V(phi) = M g h(phi) + 1/2 n_drive ke theta_A(phi)^2,
h = COM height above the lowest sphere bottom, theta_A = driven joint coordinate (0 at phi0). phi* solves V'(phi) = 0
(V'' > 0). Normal forces then sum to M g exactly; at phi* no friction force is needed, so the same state is an
equilibrium with Coulomb friction too.
"""

from __future__ import annotations

import math

import numpy as np

from p38_hoberman_geometry import (
    face_down_rotvec,
    icosidodecahedron_rings,
    mass_properties,
    rotvec_to_matrix,
    throw_state,
)

SCENARIO_DEFAULTS = {
    "throw": dict(duration=3.0, fps=50),
    "drop": dict(duration=1.2, fps=200),
    "static": dict(duration=1.0, fps=50),
    "free": dict(duration=1.0, fps=50),
}


def drop_rotvec():
    return face_down_rotvec(icosidodecahedron_rings()[1][0][0]).tolist()


def com_mech(G, mass, com, phi):
    pos, R = G.body_pose(phi)
    r = pos + np.einsum("bij,bj->bi", R, com)
    return (mass[:, None] * r).sum(0) / mass.sum()


def resting_height(G, mass, com, phi, Rw):
    """COM height above the lowest contact-sphere bottom [m] and the lowest-sphere indices, orientation Rw."""
    pos, R = G.body_pose(phi)
    cen = G.sphere_centres(pos, R) @ Rw.T
    bot = cen[:, 2] - G.sphere_radius
    zc = (Rw @ com_mech(G, mass, com, phi))[2]
    return zc - bot.min(), np.argsort(bot)


def static_potential(G, mass, com, ke, phi, Rw, g=9.81):
    h, _ = resting_height(G, mass, com, phi, Rw)
    th = G.driven_q(phi)
    return mass.sum() * g * h + 0.5 * len(G.driven) * ke * th * th


def static_equilibrium(G, mass, com, ke, g=9.81):
    """phi* [rad] (frictionless static equilibrium on the ground, drop orientation), with diagnostics."""
    Rw = rotvec_to_matrix(np.array(drop_rotvec()))
    V = lambda p: static_potential(G, mass, com, ke, p, Rw, g)
    dV = lambda p, e=1e-6: (V(p + e) - V(p - e)) / (2 * e)
    grid = np.radians(np.linspace(80.0, 100.0, 401))
    d = np.array([dV(p) for p in grid])
    i = int(np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0])
    lo, hi = grid[i], grid[i + 1]
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if np.sign(dV(mid)) == np.sign(dV(lo)):
            lo = mid
        else:
            hi = mid
    phis = 0.5 * (lo + hi)
    e = 1e-4
    d2 = (V(phis + e) - 2 * V(phis) + V(phis - e)) / e**2
    h, order = resting_height(G, mass, com, phis, Rw)
    pos, R = G.body_pose(phis)
    bot = (G.sphere_centres(pos, R) @ Rw.T)[:, 2] - G.sphere_radius
    nlow = int(np.sum(bot - bot.min() < 1e-9))
    return dict(
        phi_star=phis,
        phi_star_deg=math.degrees(phis),
        d2V=d2,
        com_height=h,
        n_support_spheres=nlow,
        next_clearance_mm=float(1e3 * (np.sort(bot)[nlow] - bot.min())),
        weight_N=float(mass.sum() * g),
        drive_q=float(G.driven_q(phis)),
        drive_torque_each=float(-ke * G.driven_q(phis)),
    )


def static_state(G, mass, com, phi):
    """Body poses (world) at scissor angle phi, drop orientation, lowest sphere touching z = 0, at rest."""
    Rw = rotvec_to_matrix(np.array(drop_rotvec()))
    pos, R = G.body_pose(phi)
    cen = G.sphere_centres(pos, R) @ Rw.T
    p = np.array([0.0, 0.0, -np.min(cen[:, 2] - G.sphere_radius)])
    B = G.body_count
    return dict(
        p=p,
        R=Rw,
        phi=phi,
        body_pos=p + pos @ Rw.T,
        body_R=Rw @ R,
        body_v=np.zeros((B, 3)),
        body_w=np.zeros((B, 3)),
        v_o=np.zeros(3),
        omega=np.zeros(3),
    )


def initial_state(G, mass, com, args):
    """Initial state dict for args.scenario (args already through resolve_scenario for drop)."""
    if args.scenario == "static":
        eq = static_equilibrium(G, mass, com, args.ke)
        st = static_state(G, mass, com, eq["phi_star"])
        st["static"] = eq
        return st
    st = throw_state(G, mass, com, args.height, args.rotvec, args.v0, args.w0)
    st["phi"] = G.phi0
    return st


def resolve(args):
    """Scenario presets on top of p38's resolve_scenario (drop orientation also for static; free = throw state)."""
    if args.scenario in ("drop", "static"):
        args.rotvec = drop_rotvec()
        args.v0 = [0.0, 0.0, 0.0]
        args.w0 = [0.0, 0.0, 0.0]
    return args


if __name__ == "__main__":
    import argparse
    import json

    from p38_hoberman_reference import add_throw_args, make_sphere

    ap = argparse.ArgumentParser()
    add_throw_args(ap)
    a = ap.parse_args([])
    G = make_sphere(a)
    m, c, _ = mass_properties(G, a.density)
    eq = static_equilibrium(G, m, c, a.ke)
    print(json.dumps({k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in eq.items()}, indent=1))
