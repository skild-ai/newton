# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""P38 reference: the thrown Hoberman sphere integrated in its 7 true coordinates, float64 NumPy only.

The sphere has one internal degree of freedom, so its configuration is the mechanism frame (origin p, rotation R)
plus the scissor angle phi; every body pose is a closed-form function of phi (``p38_hoberman_geometry``). The
reference therefore needs no loop-closure constraint at all: the 240 joints are exact by construction.

Dynamics (Kane's method). With nu = (v_o, omega, phi_dot), each body's COM velocity and angular velocity are
G_b(q) nu. Projecting every body's Newton-Euler equation onto the 7 directions gives M(q) nu_dot + b(q, nu) = Q,
M = sum G_b^T diag(m_b, I_b) G_b, b = sum G_b^T [m_b (kappa_v - g); I_b kappa_w + w_b x I_b w_b], kappa = G_dot nu
(closed form below). Q holds the hub drives: a PD on each driven connector -> A joint, q_j = theta_A(phi), mapped by
dq_j/dphi.

Contact. Hard unilateral contact with Coulomb friction (restitution 0) on the 30 connector spheres and the 120
capsule tips (outer and inner nodes), Moreau time stepping: nu_free = nu + h M^-1 (Q - b), then impulses solve the
frictional contact NCP on the Delassus matrix J M^-1 J^T by projected Gauss-Seidel iterated to convergence
(warm-started), then semi-implicit position update. Penetration is corrected with a small Baumgarte term; gaps
below ``--margin`` enter speculatively (v_n >= -gap / h). Run it at two step sizes to show convergence.

Usage::

    python p38_hoberman_reference.py --dt 1e-4 --out-dir logs/probes/p38
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from p38_hoberman_geometry import (
    KIND_A,
    KIND_B,
    KIND_CONNECTOR,
    HobermanSphere,
    face_down_rotvec,
    icosidodecahedron_rings,
    mass_properties,
    matrix_to_quat_xyzw,
    rotvec_to_matrix,
    skew,
    throw_state,
)


def add_throw_args(ap: argparse.ArgumentParser):
    """Scenario arguments shared by the reference and the simulator runner."""
    ap.add_argument("--arm", type=float, default=0.05, help="arm length a [m] (hub to end of a bar)")
    ap.add_argument("--phi0", type=float, default=90.0, help="scissor angle held by the drives [deg]")
    ap.add_argument("--bar-radius", type=float, default=0.0025)
    ap.add_argument("--connector-radius", type=float, default=0.005)
    ap.add_argument("--density", type=float, default=1200.0, help="[kg/m^3]")
    ap.add_argument("--ke", type=float, default=0.5, help="drive stiffness per driven hub joint [N m/rad]")
    ap.add_argument("--kd", type=float, default=0.005, help="drive damping per driven hub joint [N m s/rad]")
    ap.add_argument("--mu", type=float, default=0.5, help="friction coefficient (bars, connectors and ground)")
    ap.add_argument(
        "--scenario",
        choices=["throw", "drop"],
        default="throw",
        help="throw: --rotvec/--v0/--w0 as given; drop: pentagon of outer nodes (5-fold axis) down, at rest",
    )
    ap.add_argument("--height", type=float, default=0.3, help="initial clearance of the lowest point [m]")
    ap.add_argument("--rotvec", type=float, nargs=3, default=[0.3, -0.5, 0.2], help="initial orientation [rad]")
    ap.add_argument("--v0", type=float, nargs=3, default=[1.5, 0.0, 1.0], help="initial COM velocity [m/s]")
    ap.add_argument("--w0", type=float, nargs=3, default=[0.0, 6.0, 2.0], help="initial angular velocity [rad/s]")
    ap.add_argument("--duration", type=float, default=3.0, help="[s]")
    ap.add_argument("--fps", type=int, default=50)


def resolve_scenario(args):
    """Apply the ``drop`` preset: a 5-fold axis straight down (five outer nodes land together), zero velocity."""
    if args.scenario == "drop":
        args.rotvec = face_down_rotvec(icosidodecahedron_rings()[1][0][0]).tolist()
        args.v0 = [0.0, 0.0, 0.0]
        args.w0 = [0.0, 0.0, 0.0]
    return args


def make_sphere(args) -> HobermanSphere:
    return HobermanSphere(
        arm=args.arm, phi0=math.radians(args.phi0), bar_radius=args.bar_radius, connector_radius=args.connector_radius
    )


class ReducedHoberman:
    """Equations of motion of the Hoberman sphere in (p, R, phi)."""

    def __init__(self, G: HobermanSphere, mass, com, inertia, ke, kd, mu, g=9.81):
        self.G, self.m, self.c, self.I = G, mass, com, inertia
        self.ke, self.kd, self.mu = ke, kd, mu
        self.g = np.array([0.0, 0.0, -g])
        pos0, _ = G.body_pose(G.phi0)
        self.e = pos0 / G.rho(G.phi0)  # body origin = rho(phi) * e_b
        self.nrm = np.where((G.kind == KIND_CONNECTOR)[:, None], 0.0, G._ring_R[:, :, 2])
        self.isA = (G.kind == KIND_A).astype(float)
        self.isB = (G.kind == KIND_B).astype(float)
        self.n_drive = len(G.driven)
        self.sin_n = math.sin(math.pi / G.n)

    def theta_derivs(self, phi):
        """theta_A, theta_B and their first two derivatives in phi (4th-order central differences)."""
        h = 1e-4
        f = np.array([self.G.bar_angles(phi + k * h) for k in (-2, -1, 0, 1, 2)])  # [5, 2]
        f = f - f[2]
        f = (f + math.pi) % (2 * math.pi) - math.pi + self.G.bar_angles(phi)
        d1 = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
        d2 = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h * h)
        return f[2], d1, d2

    def kinematics(self, phi):
        G = self.G
        pos0, R0 = G.body_pose(phi)
        a = G.a
        rho1 = -a * math.sin(phi / 2) / (2 * self.sin_n)
        rho2 = -a * math.cos(phi / 2) / (4 * self.sin_n)
        th, th1, th2 = self.theta_derivs(phi)
        t1 = self.isA * th1[0] + self.isB * th1[1]
        t2 = self.isA * th2[0] + self.isB * th2[1]
        w = self.nrm * t1[:, None]
        w1 = self.nrm * t2[:, None]
        return dict(pos0=pos0, R0=R0, rho1=rho1, rho2=rho2, w=w, w1=w1, thA=th[0], thA1=th1[0])

    def dynamics(self, R, phi, nu):
        """Mass matrix [7, 7], generalized force minus bias [7], and kinematics for the contact rows."""
        k = self.kinematics(phi)
        v_o, om, phid = nu[:3], nu[3:6], nu[6]
        s = np.einsum("bij,bj->bi", k["R0"], self.c)
        r = k["pos0"] + s
        r1 = k["rho1"] * self.e + np.cross(k["w"], s)
        r2 = k["rho2"] * self.e + np.cross(k["w1"], s) + np.cross(k["w"], np.cross(k["w"], s))
        Rr, Rr1, Rr2 = r @ R.T, r1 @ R.T, r2 @ R.T
        Rw, Rw1 = k["w"] @ R.T, k["w1"] @ R.T
        B = len(self.m)
        Gv = np.zeros((B, 3, 7))
        Gv[:, :, 0:3] = np.eye(3)
        Gv[:, :, 3:6] = -skew(Rr)
        Gv[:, :, 6] = Rr1
        Gw = np.zeros((B, 3, 7))
        Gw[:, :, 3:6] = np.eye(3)
        Gw[:, :, 6] = Rw
        Rb = R @ k["R0"]
        Iw = Rb @ self.I @ np.transpose(Rb, (0, 2, 1))
        M = np.einsum("b,bik,bil->kl", self.m, Gv, Gv) + np.einsum("bik,bij,bjl->kl", Gw, Iw, Gw)
        wb = om + Rw * phid
        kv = np.cross(om, np.cross(om, Rr)) + 2 * np.cross(om, Rr1) * phid + Rr2 * phid**2
        kw = np.cross(om, Rw) * phid + Rw1 * phid**2
        fv = self.m[:, None] * (kv - self.g)
        fw = np.einsum("bij,bj->bi", Iw, kw) + np.cross(wb, np.einsum("bij,bj->bi", Iw, wb))
        rhs = -(np.einsum("bik,bi->k", Gv, fv) + np.einsum("bik,bi->k", Gw, fw))
        tau = -self.ke * k["thA"] - self.kd * k["thA1"] * phid  # every driven joint: q = theta_A(phi)
        rhs[6] += self.n_drive * tau * k["thA1"]
        return M, rhs, k

    def contact_rows(self, p, R, k, margin):
        """Gap [m] and 3x7 Jacobian (normal z, tangents x, y) of every contact sphere within ``margin``."""
        G = self.G
        b, loc, rad = G.sphere_body, G.sphere_local, G.sphere_radius
        Rl = np.einsum("bij,bj->bi", k["R0"][b], loc)
        y = k["pos0"][b] + Rl
        x = p + y @ R.T
        gap = x[:, 2] - rad
        idx = np.flatnonzero(gap < margin)
        if len(idx) == 0:
            return idx, gap[idx], None
        y1 = k["rho1"] * self.e[b[idx]] + np.cross(k["w"][b[idx]], Rl[idx])
        zr = np.zeros((len(idx), 3))
        zr[:, 2] = rad[idx]
        arm = y[idx] @ R.T - zr  # contact point relative to the frame origin
        Rw = k["w"][b[idx]] @ R.T
        J = np.zeros((len(idx), 3, 7))
        J[:, :, 0:3] = np.eye(3)
        J[:, :, 3:6] = -skew(arm)
        J[:, :, 6] = y1 @ R.T + np.cross(Rw, -zr)
        J = J[:, [2, 0, 1], :]  # rows: normal, tangent x, tangent y
        return idx, gap[idx], J


def stick_solve(W, b, target, mu, lam, max_drops=8):
    """Exact solve when the active contacts all stick: active-set linear solve of W lam = t - b.

    Contacts whose normal impulse comes out negative are dropped (they separate) and the solve repeated. Accepted
    only if every remaining contact is inside its friction cone; then the motion is the unique NCP solution.
    """
    n = len(target)
    active = np.ones(n, bool)
    for _ in range(max_drops):
        rows = np.flatnonzero(np.repeat(active, 3))
        if len(rows) == 0:
            break
        t3 = np.zeros(3 * n)
        t3[0::3] = target
        x = np.linalg.solve(W[np.ix_(rows, rows)], (t3 - b)[rows])  # W includes the compliance: nonsingular
        full = np.zeros(3 * n)
        full[rows] = x
        ln = full[0::3]
        neg = active & (ln < 0)
        if neg.any():
            active &= ~neg
            continue
        lt = np.hypot(full[1::3], full[2::3])
        if np.any(lt > mu * ln * (1 + 1e-9) + 1e-15):
            return False
        v = W @ full + b
        if np.any(v[0::3][~active] < target[~active] - 1e-12):  # a dropped contact would penetrate
            return False
        lam[:] = full
        return True
    if not active.any():  # everything separates
        if np.all(b[0::3] >= target):
            lam[:] = 0.0
            return True
    return False


def disk_solve(Wt: np.ndarray, c: np.ndarray, radius: float) -> np.ndarray:
    """argmin 1/2 x^T Wt x + c^T x over |x| <= radius (exact Coulomb friction for a fixed normal impulse).

    On the boundary the KKT condition is (Wt + kappa I) x = -c with kappa >= 0, so the tangential velocity
    Wt x + c = -kappa x opposes the impulse (maximal dissipation); kappa is found by bisection on |x(kappa)|.
    """
    x = -np.linalg.solve(Wt, c)
    if x @ x <= radius * radius:
        return x
    if radius <= 0.0:
        return np.zeros(2)
    ev, Q = np.linalg.eigh(Wt)
    cq = Q.T @ c
    norm = lambda k: math.hypot(cq[0] / (ev[0] + k), cq[1] / (ev[1] + k))
    lo, hi = 0.0, max(1e-30, float(np.linalg.norm(c)) / radius)
    while norm(hi) > radius:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm(mid) > radius:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-15 * hi:
            break
    k = hi
    return -(Q @ (cq / (ev + k)))


def project_disks(lam: np.ndarray, radius: np.ndarray) -> np.ndarray:
    """Normal impulses onto [0, inf), tangential pairs onto disks of the given radii (Euclidean projection)."""
    out = lam.copy()
    out[0::3] = np.maximum(0.0, lam[0::3])
    t = np.stack([lam[1::3], lam[2::3]], 1)
    nt = np.linalg.norm(t, axis=1)
    scale = np.where(nt > radius, radius / np.maximum(nt, 1e-300), 1.0)
    out[1::3], out[2::3] = t[:, 0] * scale, t[:, 1] * scale
    return out


def jacobi_contacts(W, b, target, mu, lam, MinvJT, nu_scale, tol=1e-12, max_outer=400, max_inner=50000, reg=1e-6):
    """Permutation-invariant Coulomb solve: accelerated projected gradient on the fixed-normal (Tresca) problem
    min 1/2 lam^T W lam + lam^T (b - t) over {lam_n >= 0, |lam_t| <= mu lam_n_prev}, then an outer fixed point on
    the normal impulses. Every contact is treated alike, so a symmetric problem started from symmetric impulses
    keeps a symmetric solution; the fixed point satisfies the Coulomb conditions with maximal dissipation.
    """
    n = len(target)
    t3 = np.zeros(3 * n)
    t3[0::3] = target
    q = b - t3
    # a tiny Tikhonov term makes each fixed-normal problem strictly convex (unique impulses, the min-norm split)
    Wr = W + reg * float(np.mean(np.diag(W))) * np.eye(3 * n)
    L = float(np.linalg.eigvalsh(Wr).max())
    a = 1.0 / L
    sweeps = 0
    radius = mu * np.maximum(lam[0::3], 0.0)
    for _ in range(max_outer):
        x, y, tk = lam.copy(), lam.copy(), 1.0
        for _ in range(max_inner):
            g = Wr @ y + q
            x_new = project_disks(y - a * g, radius)
            if (x_new - x) @ g > 0:  # gradient restart
                y, tk = x.copy(), 1.0
                continue
            t_new = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
            y = x_new + (tk - 1) / t_new * (x_new - x)
            sweeps += 1
            x, tk = x_new, t_new
            # optimality: projected-gradient (natural map) residual, in contact-velocity units
            res = L * np.abs(x - project_disks(x - a * (Wr @ x + q), radius)).max()
            if res <= tol * nu_scale:
                break
        lam[:] = x
        new_radius = mu * np.maximum(lam[0::3], 0.0)
        if np.abs(new_radius - radius).max() <= 1e-10 * max(1e-12, float(new_radius.max())):
            break
        radius = 0.5 * (radius + new_radius)  # damped outer fixed point on the friction radii
    return sweeps


def newton_contacts(W, b, target, mu, lam, tol=1e-13, max_iter=200):
    """Semismooth Newton on the Alart-Curnier function of the Coulomb contact NCP v = W lam + b (W nonsingular).

    Per contact, with rho = 1 / W_nn: tau_n = lam_n - rho (v_n - t), tau_t = lam_t - rho v_t,
    r_n = lam_n - max(0, tau_n), r_t = lam_t - proj_{|.| <= mu max(0, tau_n)}(tau_t). r = 0 is exactly Coulomb's
    law with maximal dissipation. Treats every contact alike (no ordering), converges quadratically.
    Returns the iteration count, or -1 if it did not converge.
    """
    n = len(target)
    rho = 1.0 / np.diag(W)[0::3]

    def residual(x):
        v = W @ x + b
        r = np.empty_like(x)
        Jr = np.zeros((3 * n, 3 * n))
        for i in range(n):
            i3 = 3 * i
            ri = rho[i]
            tn = x[i3] - ri * (v[i3] - target[i])
            tt = x[i3 + 1 : i3 + 3] - ri * v[i3 + 1 : i3 + 3]
            dtn = -ri * W[i3]
            dtn[i3] += 1.0
            dtt = -ri * W[i3 + 1 : i3 + 3]
            dtt[0, i3 + 1] += 1.0
            dtt[1, i3 + 2] += 1.0
            if tn > 0:
                r[i3] = x[i3] - tn
                Jr[i3] = -dtn
                Jr[i3, i3] += 1.0
            else:
                r[i3] = x[i3]
                Jr[i3, i3] = 1.0
            rad = mu * max(0.0, tn)
            nt = math.hypot(tt[0], tt[1])
            if nt <= rad:
                r[i3 + 1 : i3 + 3] = x[i3 + 1 : i3 + 3] - tt
                Jr[i3 + 1 : i3 + 3] = -dtt
            else:
                u = tt / nt
                r[i3 + 1 : i3 + 3] = x[i3 + 1 : i3 + 3] - rad * u
                Jr[i3 + 1 : i3 + 3] = -(rad / nt) * (np.eye(2) - np.outer(u, u)) @ dtt
                if tn > 0:
                    Jr[i3 + 1 : i3 + 3] -= mu * np.outer(u, dtn)
            Jr[i3 + 1, i3 + 1] += 1.0
            Jr[i3 + 2, i3 + 2] += 1.0
        return r, Jr

    x = lam.copy()
    r, Jr = residual(x)
    f = 0.5 * r @ r
    scale = max(1e-12, float(np.abs(rho * target).max()), float(np.abs(x).max()))
    for it in range(max_iter):
        if np.abs(r).max() <= tol * scale:
            lam[:] = x
            return it
        try:
            dx = -np.linalg.solve(Jr, r)
        except np.linalg.LinAlgError:
            dx = -np.linalg.lstsq(Jr, r, rcond=None)[0]
        step = 1.0
        while True:  # backtracking on the merit 1/2 |r|^2
            xn = x + step * dx
            rn, Jn = residual(xn)
            fn = 0.5 * rn @ rn
            if fn <= (1 - 1e-4 * step) * f or step < 1e-10:
                break
            step *= 0.5
        x, r, Jr, f = xn, rn, Jn, fn
    return -1


def solve_contacts(W, b, target, mu, lam, MinvJT, nu_scale, compliance=0.02, tol=1e-12, max_sweeps=20000):
    """Frictional contact NCP v = (W + R) lam + b, 3 rows per contact, solved in place.

    R = compliance * diag(W) is an equal relative compliance on every row. Rigid contact on several points is
    statically indeterminate (15 rows against 7 DOF), and with friction the motion then depends on the impulse
    split; R selects the equal-compliance split and makes the solution unique and independent of row order. Its
    stiffness ~ 1 / (compliance W h^2) grows as h shrinks, so the reference still converges to rigid contact.
    Exact stick solve first, then the permutation-invariant projected-gradient solve (several contacts) or
    Gauss-Seidel with the exact friction-disk step (one contact).
    """
    n = len(target)
    W = W + compliance * np.diag(np.diag(W))
    if stick_solve(W, b, target, mu, lam):
        return 0
    it = newton_contacts(W, b, target, mu, lam)
    if it >= 0:
        return it
    if n > 1:
        return jacobi_contacts(W, b, target, mu, lam, MinvJT, nu_scale, reg=0.0)
    v = W @ lam + b
    Wt = [W[3 * i + 1 : 3 * i + 3, 3 * i + 1 : 3 * i + 3] for i in range(n)]
    Wn = [W[3 * i, 3 * i] for i in range(n)]
    cols = [W[:, 3 * i : 3 * i + 3] for i in range(n)]
    for sweep in range(max_sweeps):
        lam_old = lam.copy()
        for i in range(n):
            i3 = 3 * i
            ln = max(0.0, lam[i3] - (v[i3] - target[i]) / Wn[i])
            # normal first, then the exact friction-disk subproblem for that normal impulse
            v[i3 + 1 : i3 + 3] += W[i3 + 1 : i3 + 3, i3] * (ln - lam[i3])
            lt = disk_solve(Wt[i], v[i3 + 1 : i3 + 3] - Wt[i] @ lam[i3 + 1 : i3 + 3], mu * ln)
            v[i3 + 1 : i3 + 3] -= W[i3 + 1 : i3 + 3, i3] * (ln - lam[i3])
            d = np.array([ln - lam[i3], lt[0] - lam[i3 + 1], lt[1] - lam[i3 + 2]])
            if d.any():
                lam[i3 : i3 + 3] += d
                v += cols[i] @ d
        if np.abs(MinvJT @ (lam - lam_old)).max() <= tol * nu_scale:
            return sweep + 1
    return max_sweeps


def main():
    ap = argparse.ArgumentParser(description="P38 reference: thrown Hoberman sphere in reduced coordinates.")
    add_throw_args(ap)
    ap.add_argument("--dt", type=float, default=1e-4, help="time step [s]")
    ap.add_argument("--margin", type=float, default=0.005, help="speculative contact margin [m]")
    ap.add_argument("--baumgarte", type=float, default=0.1, help="penetration correction per step (fraction)")
    ap.add_argument(
        "--compliance",
        type=float,
        default=0.02,
        help="equal relative contact compliance R = c diag(W) that makes multi-point frictional contact unique",
    )
    ap.add_argument("--no-gravity", action="store_true", help="zero gravity (self-check: E and L conserved)")
    ap.add_argument("--out-dir", default="logs/probes/p38")
    ap.add_argument("--label", default=None, help="output name (default reference_dt<dt>)")
    args = ap.parse_args()
    args.label = args.label or f"reference_dt{args.dt:g}"
    resolve_scenario(args)

    G = make_sphere(args)
    mass, com, inertia = mass_properties(G, args.density)
    sim = ReducedHoberman(G, mass, com, inertia, args.ke, args.kd, args.mu, g=0.0 if args.no_gravity else 9.81)
    st = throw_state(G, mass, com, args.height, args.rotvec, args.v0, args.w0)
    p, R, phi = st["p"].copy(), st["R"].copy(), G.phi0
    nu = np.concatenate([st["v_o"], st["omega"], [0.0]])
    h = args.dt
    steps_per_frame = round(1.0 / (args.fps * h))
    assert abs(steps_per_frame * h * args.fps - 1) < 1e-9, "dt must divide the frame period"
    frames = round(args.duration * args.fps)
    lam_prev = {}
    rec = {k: [] for k in ("t", "p", "R", "phi", "nu", "com", "vcom", "L", "E", "ke", "contacts", "min_gap", "sweeps")}
    body_q = []
    M_total = mass.sum()
    t0 = time.perf_counter()
    max_sweeps_seen = 0

    def record(t, M, k):
        r_com = k["pos0"] + np.einsum("bij,bj->bi", k["R0"], com)
        xb = p + r_com @ R.T
        c = (mass[:, None] * xb).sum(0) / M_total
        # momentum and energy from the body twists G_b nu
        Rr1 = (k["rho1"] * sim.e + np.cross(k["w"], np.einsum("bij,bj->bi", k["R0"], com))) @ R.T
        vb = nu[:3] + np.cross(nu[3:6], r_com @ R.T) + Rr1 * nu[6]
        wb = nu[3:6] + (k["w"] @ R.T) * nu[6]
        Rb = R @ k["R0"]
        Iw = Rb @ inertia @ np.transpose(Rb, (0, 2, 1))
        L = (mass[:, None] * np.cross(xb - c, vb)).sum(0) + np.einsum("bij,bj->i", Iw, wb)
        kin = 0.5 * nu @ M @ nu
        pe = M_total * (-sim.g) @ c + 0.5 * sim.n_drive * args.ke * k["thA"] ** 2
        cen = p + (k["pos0"][G.sphere_body] + np.einsum("bij,bj->bi", k["R0"][G.sphere_body], G.sphere_local)) @ R.T
        rec["t"].append(t)
        rec["p"].append(p.copy())
        rec["R"].append(R.copy())
        rec["phi"].append(phi)
        rec["nu"].append(nu.copy())
        rec["com"].append(c)
        rec["vcom"].append((mass[:, None] * vb).sum(0) / M_total)
        rec["L"].append(L)
        rec["E"].append(kin + pe)
        rec["ke"].append(kin)
        rec["min_gap"].append(float(np.min(cen[:, 2] - G.sphere_radius)))
        q = np.zeros((G.body_count, 7), np.float32)
        q[:, :3] = p + k["pos0"] @ R.T
        q[:, 3:] = matrix_to_quat_xyzw(Rb)
        body_q.append(q)

    M, rhs, k = sim.dynamics(R, phi, nu)
    record(0.0, M, k)
    rec["contacts"].append(0)
    rec["sweeps"].append(0)
    for f in range(frames):
        ncon_frame, sweeps_frame = 0, 0
        for _ in range(steps_per_frame):
            M, rhs, k = sim.dynamics(R, phi, nu)
            Minv = np.linalg.inv(M)
            nu_f = nu + h * (Minv @ rhs)
            idx, gap, J = sim.contact_rows(p, R, k, args.margin)
            if len(idx):
                Jf = J.reshape(-1, 7)
                W = Jf @ Minv @ Jf.T
                bvec = Jf @ nu_f
                target = np.where(gap > 0, -gap / h, -args.baumgarte * gap / h)
                lam = np.concatenate([lam_prev.get(int(i), np.zeros(3)) for i in idx])
                MinvJT = Minv @ Jf.T
                sw = solve_contacts(
                    W, bvec, target, args.mu, lam, MinvJT, max(1e-3, float(np.abs(nu_f).max())), args.compliance
                )
                max_sweeps_seen = max(max_sweeps_seen, sw)
                sweeps_frame = max(sweeps_frame, sw)
                nu = nu_f + MinvJT @ lam
                lam_prev = {int(i): lam[3 * j : 3 * j + 3].copy() for j, i in enumerate(idx)}
                ncon_frame = max(ncon_frame, int(np.sum(lam[0::3] > 0)))
            else:
                nu = nu_f
                lam_prev = {}
            p = p + h * nu[:3]
            R = rotvec_to_matrix(h * nu[3:6]) @ R
            U, _, Vt = np.linalg.svd(R)
            R = U @ Vt
            phi = phi + h * nu[6]
        M, rhs, k = sim.dynamics(R, phi, nu)
        record((f + 1) / args.fps, M, k)
        rec["contacts"].append(ncon_frame)
        rec["sweeps"].append(sweeps_frame)
        if (f + 1) % args.fps == 0 or f == frames - 1:
            print(
                f"  t {(f + 1) / args.fps:5.2f} s  com {np.round(rec['com'][-1], 4)}  phi {math.degrees(phi):7.3f}  "
                f"E {rec['E'][-1]:.5f} J  |L| {np.linalg.norm(rec['L'][-1]):.3e}  contacts {ncon_frame}  "
                f"min gap {1e3 * rec['min_gap'][-1]:.3f} mm  max sweeps {max_sweeps_seen}  wall {time.perf_counter() - t0:.0f} s",
                flush=True,
            )
    os.makedirs(args.out_dir, exist_ok=True)
    out = {k: np.asarray(v) for k, v in rec.items()}
    np.savez_compressed(
        os.path.join(args.out_dir, f"{args.label}.npz"),
        body_q=np.asarray(body_q),
        mass=mass,
        args=json.dumps(vars(args)),
        **out,
    )
    summ = dict(
        dt=h,
        frames=frames,
        bodies=G.body_count,
        total_mass=float(M_total),
        E0=float(out["E"][0]),
        E_end=float(out["E"][-1]),
        com_end=out["com"][-1].tolist(),
        phi_range_deg=[float(np.degrees(out["phi"].min())), float(np.degrees(out["phi"].max()))],
        min_gap_mm=float(1e3 * out["min_gap"].min()),
        max_sweeps=max_sweeps_seen,
        wall_s=time.perf_counter() - t0,
    )
    print("SUMMARY " + json.dumps(summ), flush=True)
    json.dump(summ, open(os.path.join(args.out_dir, f"{args.label}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
