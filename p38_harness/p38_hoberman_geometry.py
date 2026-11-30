# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Hoberman sphere geometry for P38, in float64 NumPy only (no Newton, no Warp).

Shared by the simulator runner (``p38_hoberman_throw.py``) and the independent reference
(``p38_hoberman_reference.py``), so both see the same bodies, joints and contact spheres.

A Hoberman ring of ``n`` units is a chain of ``n`` rhombi of side ``a``: per unit two angulated bars (A_k, B_k)
cross at a hub H_k; A_k's arms end at the outer node U_k and the inner node V_{k-1}, B_k's at V_k and U_{k-1}.
The hub radius follows the scissor angle phi in closed form, rho(phi) = a cos(phi / 2) / sin(pi / n). The sphere
is six rings (n = 10) on the great circles of an icosidodecahedron, joined at 30 hub connectors: 150 bodies,
240 revolute joints, 91 independent loops, and a single internal degree of freedom (phi).

Every body pose is a closed-form function of phi in the mechanism frame (origin at the hub centroid, axes of the
build pose), which is what lets the reference integrate the mechanism in 7 coordinates (6 base + phi) without
any loop-closure constraint.
"""

from __future__ import annotations

import math

import numpy as np

KIND_CONNECTOR, KIND_A, KIND_B = 0, 1, 2


def ring_nodes(n: int, a: float, phi: float):
    """Hub, outer and inner node positions of one ring in its plane (2D), for scissor angle ``phi`` [rad]."""
    al = 2.0 * math.pi / n
    s, c = math.sin(al / 2), math.cos(al / 2)
    rho = a * math.cos(phi / 2) / s
    d = a * math.sin(phi / 2)  # half of the U-V diagonal
    k = np.arange(n)
    th = k * al
    H = rho * np.stack([np.cos(th), np.sin(th)], axis=1)
    dm = np.stack([np.cos(th + al / 2), np.sin(th + al / 2)], axis=1)
    U = (rho * c + d) * dm
    V = (rho * c - d) * dm
    return H, U, V, rho


def bar_rotation(n: int, a: float, phi: float) -> tuple[float, float]:
    """In-plane angle [rad] of the right arm of A_0 (towards U_0) and of B_0 (towards V_0)."""
    H, U, V, _ = ring_nodes(n, a, phi)
    return (
        math.atan2(U[0, 1] - H[0, 1], U[0, 0] - H[0, 0]),
        math.atan2(V[0, 1] - H[0, 1], V[0, 0] - H[0, 0]),
    )


def icosidodecahedron_rings():
    """Six great circles (unit normal, ordered unit hub directions, global vertex ids) of an icosidodecahedron."""
    g = (1 + 5**0.5) / 2
    ico = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            ico += [(0, s1, s2 * g), (s1, s2 * g, 0), (s2 * g, 0, s1)]
    ico = np.array(ico, dtype=float)
    ico /= np.linalg.norm(ico, axis=1, keepdims=True)
    verts = []
    for i in range(12):
        for j in range(i + 1, 12):
            if abs(np.dot(ico[i], ico[j]) - 1 / 5**0.5) < 1e-6:  # icosahedron edge
                m = ico[i] + ico[j]
                verts.append(m / np.linalg.norm(m))
    verts = np.array(verts)
    assert len(verts) == 30
    axes = [
        ico[i]
        for i in range(12)
        if all(np.dot(ico[i], x) < 1 - 1e-6 for x in ico[:i]) and all(np.dot(ico[i], -x) < 1 - 1e-6 for x in ico[:i])
    ]
    rings = []
    for nrm in axes[:6]:
        ids = [i for i in range(30) if abs(np.dot(verts[i], nrm)) < 1e-6]
        assert len(ids) == 10, len(ids)
        u = verts[ids[0]]
        v = np.cross(nrm, u)
        ids.sort(key=lambda i: (math.atan2(np.dot(verts[i], v), np.dot(verts[i], u)) + 1e-9) % (2 * math.pi))
        u = verts[ids[0]]  # the reference vertex must be hub 0 after sorting
        v = np.cross(nrm, u)
        rings.append((nrm, u, v, ids))
    return verts, rings


def skew(w: np.ndarray) -> np.ndarray:
    """Cross-product matrices of vectors ``w`` [..., 3] -> [..., 3, 3]."""
    z = np.zeros(w.shape[:-1])
    return np.stack(
        [
            np.stack([z, -w[..., 2], w[..., 1]], -1),
            np.stack([w[..., 2], z, -w[..., 0]], -1),
            np.stack([-w[..., 1], w[..., 0], z], -1),
        ],
        -2,
    )


def rotvec_to_matrix(w: np.ndarray) -> np.ndarray:
    """Rodrigues: rotation matrix of rotation vector ``w`` [3]."""
    t = float(np.linalg.norm(w))
    K = skew(w)
    if t < 1e-12:
        return np.eye(3) + K
    return np.eye(3) + math.sin(t) / t * K + (1 - math.cos(t)) / t**2 * (K @ K)


def matrix_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrices [..., 3, 3] -> quaternions (x, y, z, w) [..., 4], w >= 0."""
    R = np.asarray(R, float)
    tr = np.trace(R, axis1=-2, axis2=-1)
    q = np.empty(R.shape[:-2] + (4,))
    w = np.sqrt(np.maximum(0.0, 1 + tr)) / 2
    x = np.sqrt(np.maximum(0.0, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2])) / 2
    y = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2])) / 2
    z = np.sqrt(np.maximum(0.0, 1 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2])) / 2
    q[..., 0] = np.copysign(x, R[..., 2, 1] - R[..., 1, 2])
    q[..., 1] = np.copysign(y, R[..., 0, 2] - R[..., 2, 0])
    q[..., 2] = np.copysign(z, R[..., 1, 0] - R[..., 0, 1])
    q[..., 3] = w
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_xyzw_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


class HobermanSphere:
    """Bodies, joints and contact spheres of the sphere built at scissor angle ``phi0`` [rad]."""

    n = 10

    def __init__(self, arm: float = 0.05, phi0: float = math.radians(90.0), bar_radius=0.0025, connector_radius=0.005):
        self.a, self.phi0 = arm, phi0
        self.bar_radius, self.connector_radius = bar_radius, connector_radius
        n, a = self.n, arm
        al = 2 * math.pi / n
        verts, rings = icosidodecahedron_rings()
        self.verts = verts
        rho0 = a * math.cos(phi0 / 2) / math.sin(al / 2)
        H2, U2, V2, _ = ring_nodes(n, a, phi0)
        self.kind, self.pos0, self.R0, self.arms = [], [], [], []
        self.hub_k, self.ring_of, self.dir = [], [], []
        self.joints = []  # dict(p, c, point, R, kind) in the mechanism frame at phi0
        for i in range(30):
            self._body(KIND_CONNECTOR, rho0 * verts[i], np.eye(3), [], -1, -1, verts[i])
        self.ring_frames = []
        self.ring_bodies = []
        for r, (nrm, u, v, ids) in enumerate(rings):
            R = np.column_stack([u, v, nrm])
            self.ring_frames.append(R)
            to3 = lambda p2: p2[0] * u + p2[1] * v
            H = [to3(p) for p in H2]
            U = [to3(p) for p in U2]
            V = [to3(p) for p in V2]
            A, B = [], []
            for k in range(n):
                arms_a = [R.T @ (U[k] - H[k]), R.T @ (V[(k - 1) % n] - H[k])]
                arms_b = [R.T @ (V[k] - H[k]), R.T @ (U[(k - 1) % n] - H[k])]
                A.append(self._body(KIND_A, H[k], R, arms_a, k, r, None))
                B.append(self._body(KIND_B, H[k], R, arms_b, k, r, None))
            self.ring_bodies.append((A, B))
            for k in range(n):
                c = ids[k]
                self.joints.append(dict(p=c, c=A[k], point=H[k], R=R, kind="hub"))
                self.joints.append(dict(p=c, c=B[k], point=H[k], R=R, kind="hub"))
                self.joints.append(dict(p=A[k], c=B[(k + 1) % n], point=U[k], R=R, kind="outer"))
                self.joints.append(dict(p=B[k], c=A[(k + 1) % n], point=V[k], R=R, kind="inner"))
        self.kind = np.array(self.kind)
        self.pos0 = np.array(self.pos0)
        self.R0 = np.array(self.R0)
        self.hub_k = np.array(self.hub_k)
        self.ring_of = np.array(self.ring_of)
        self.body_count = len(self.kind)
        self._ring_R = np.array([self.ring_frames[r] if r >= 0 else np.eye(3) for r in self.ring_of])
        self._conn_dir = np.array([d if d is not None else np.zeros(3) for d in self.dir])
        # Scissor pairs (A_k, B_k) and the local right-arm vectors used to measure phi from body poses.
        self.scissors = [(A[k], B[k], self.arms[A[k]][0], self.arms[B[k]][0]) for A, B in self.ring_bodies for k in range(n)]
        # Contact spheres (body, local centre, radius): the 30 connectors and both tips of every bar arm (each outer
        # and inner node is the tip of two capsules on different bars, as the simulators collide them). The arm ends
        # at the hub lie inside the larger connector sphere and never touch first.
        sph = [(i, np.zeros(3), connector_radius) for i in range(30)]
        for A, B in self.ring_bodies:
            for k in range(n):
                sph += [(A[k], self.arms[A[k]][0], bar_radius), (A[k], self.arms[A[k]][1], bar_radius)]
                sph += [(B[k], self.arms[B[k]][0], bar_radius), (B[k], self.arms[B[k]][1], bar_radius)]
        self.sphere_body = np.array([s[0] for s in sph])
        self.sphere_local = np.array([s[1] for s in sph])
        self.sphere_radius = np.array([s[2] for s in sph])
        # Drives: every connector -> A-bar hub joint (60), as P32 --drive all.
        self.driven = [j for j, J in enumerate(self.joints) if J["kind"] == "hub" and self.kind[J["c"]] == KIND_A]

    def _body(self, kind, pos, R, arms, k, r, d):
        self.kind.append(kind)
        self.pos0.append(np.asarray(pos, float))
        self.R0.append(np.asarray(R, float))
        self.arms.append([np.asarray(x, float) for x in arms])
        self.hub_k.append(k)
        self.ring_of.append(r)
        self.dir.append(d)
        return len(self.kind) - 1

    # ------------------------------------------------------------------ closed-form kinematics in phi

    def rho(self, phi):
        return self.a * math.cos(phi / 2) / math.sin(math.pi / self.n)

    def bar_angles(self, phi) -> tuple[float, float]:
        """Rotation [rad] of every A bar and every B bar about its ring normal relative to the build pose."""
        pa, pb = bar_rotation(self.n, self.a, phi)
        pa0, pb0 = bar_rotation(self.n, self.a, self.phi0)
        return pa - pa0, pb - pb0

    def body_pose(self, phi: float):
        """Body origins [B, 3] and rotations [B, 3, 3] in the mechanism frame at scissor angle ``phi`` [rad]."""
        rho = self.rho(phi)
        al = 2 * math.pi / self.n
        da, db = self.bar_angles(phi)
        k = np.maximum(self.hub_k, 0)
        Rr = self._ring_R
        hub = rho * (np.cos(k * al)[:, None] * Rr[:, :, 0] + np.sin(k * al)[:, None] * Rr[:, :, 1])
        pos = np.where((self.kind == KIND_CONNECTOR)[:, None], rho * self._conn_dir, hub)
        d = np.where(self.kind == KIND_A, da, np.where(self.kind == KIND_B, db, 0.0))
        c, s = np.cos(d), np.sin(d)
        Rz = np.zeros((self.body_count, 3, 3))
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = c, -s, s, c, 1.0
        R = Rr @ Rz
        return pos, R

    def driven_q(self, phi: float) -> float:
        """Coordinate [rad] of every driven connector -> A joint (all equal by symmetry), zero at phi0."""
        return self.bar_angles(phi)[0]

    def measure_phi(self, pos, R):
        """Scissor angle [rad] at every hub from body rotations (world or mechanism frame)."""
        sa = np.array([s[0] for s in self.scissors])
        sb = np.array([s[1] for s in self.scissors])
        va = np.einsum("bij,bj->bi", R[sa], np.array([s[2] for s in self.scissors]))
        vb = np.einsum("bij,bj->bi", R[sb], np.array([s[3] for s in self.scissors]))
        c = np.sum(va * vb, 1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1))
        return np.arccos(np.clip(c, -1, 1))

    def joint_gaps(self, pos, R):
        """Anchor gap [m] and hinge-axis misalignment [rad] of every joint from body poses."""
        jp = np.array([J["p"] for J in self.joints])
        jc = np.array([J["c"] for J in self.joints])
        ap = np.einsum("bji,bj->bi", self.R0[jp], np.array([J["point"] for J in self.joints]) - self.pos0[jp])
        ac = np.einsum("bji,bj->bi", self.R0[jc], np.array([J["point"] for J in self.joints]) - self.pos0[jc])
        ax = np.array([J["R"][:, 2] for J in self.joints])
        xp = np.einsum("bji,bj->bi", self.R0[jp], ax)
        xc = np.einsum("bji,bj->bi", self.R0[jc], ax)
        pa = pos[jp] + np.einsum("bij,bj->bi", R[jp], ap)
        pb = pos[jc] + np.einsum("bij,bj->bi", R[jc], ac)
        wa = np.einsum("bij,bj->bi", R[jp], xp)
        wb = np.einsum("bij,bj->bi", R[jc], xc)
        return np.linalg.norm(pa - pb, axis=1), np.arccos(np.clip(np.sum(wa * wb, 1), -1, 1))

    def sphere_centres(self, pos, R):
        return pos[self.sphere_body] + np.einsum("bij,bj->bi", R[self.sphere_body], self.sphere_local)


def mass_properties(G: HobermanSphere, density: float):
    """Per-body mass [kg], local COM [m] and inertia about the COM in the body frame [kg m^2].

    Connectors are solid spheres; every bar arm is a solid capsule from the body origin to the arm tip (Newton's
    ``compute_inertia_capsule``: cylinder of the arm length plus two hemispherical caps).
    """
    B = G.body_count
    mass, com, inertia = np.zeros(B), np.zeros((B, 3)), np.zeros((B, 3, 3))
    for b in range(B):
        parts = []  # (m, centre, inertia about centre in body frame)
        if G.kind[b] == KIND_CONNECTOR:
            r = G.connector_radius
            m = density * 4.0 / 3.0 * math.pi * r**3
            parts.append((m, np.zeros(3), 0.4 * m * r * r * np.eye(3)))
        else:
            r = G.bar_radius
            for arm in G.arms[b]:
                L = float(np.linalg.norm(arm))
                ms = density * 4.0 / 3.0 * math.pi * r**3
                mc = density * math.pi * r * r * L
                Ia = mc * (0.25 * r * r + L * L / 12.0) + ms * (0.4 * r * r + 0.375 * r * L + 0.25 * L * L)
                Ib = (0.5 * mc + 0.4 * ms) * r * r
                z = arm / L
                Iloc = Ia * (np.eye(3) - np.outer(z, z)) + Ib * np.outer(z, z)
                parts.append((ms + mc, arm / 2, Iloc))
        m = sum(p[0] for p in parts)
        c = sum(p[0] * p[1] for p in parts) / m
        I = np.zeros((3, 3))
        for mp, cp, Ip in parts:
            d = cp - c
            I += Ip + mp * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        mass[b], com[b], inertia[b] = m, c, I
    return mass, com, inertia


def throw_state(G: HobermanSphere, mass, com, height, rotvec, v_com, omega):
    """Initial pose and velocity of a throw with the mechanism at its build angle phi0 and phi_dot = 0.

    Args:
        height: Clearance of the lowest contact sphere above the ground (z = 0) [m].
        rotvec: Initial orientation of the mechanism frame as a rotation vector [rad].
        v_com: Initial velocity of the mechanism's centre of mass [m/s].
        omega: Initial angular velocity [rad/s], world frame.

    Returns:
        dict with the mechanism frame origin ``p`` [m], rotation ``R``, origin velocity ``v_o`` [m/s], ``omega``, and
        per-body world origins, rotations, COM velocities and angular velocities (Newton's body twist convention).
    """
    R = rotvec_to_matrix(np.asarray(rotvec, float))
    pos0, R0 = G.body_pose(G.phi0)
    c = G.sphere_centres(pos0, R0) @ R.T
    p = np.array([0.0, 0.0, height - np.min(c[:, 2] - G.sphere_radius)])
    r_com = pos0 + np.einsum("bij,bj->bi", R0, com)  # body COMs in the mechanism frame
    c_mech = (mass[:, None] * r_com).sum(0) / mass.sum()
    omega = np.asarray(omega, float)
    v_o = np.asarray(v_com, float) - np.cross(omega, R @ c_mech)
    body_pos = p + pos0 @ R.T
    body_R = R @ R0
    body_v = v_o + np.cross(omega, r_com @ R.T)
    body_w = np.tile(omega, (G.body_count, 1))
    return dict(p=p, R=R, v_o=v_o, omega=omega, body_pos=body_pos, body_R=body_R, body_v=body_v, body_w=body_w)


def face_down_rotvec(d: np.ndarray) -> np.ndarray:
    """Rotation vector [rad] that turns the unit direction ``d`` (mechanism frame) to point straight down (-z)."""
    d = np.asarray(d, float) / np.linalg.norm(d)
    down = np.array([0.0, 0.0, -1.0])
    ax = np.cross(d, down)
    s, c = np.linalg.norm(ax), float(np.dot(d, down))
    if s < 1e-12:
        return np.zeros(3) if c > 0 else np.array([math.pi, 0.0, 0.0])
    return ax / s * math.atan2(s, c)


def kabsch(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Rotation R minimising |R P_i - Q_i| for centred point sets P, Q [N, 3]."""
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def rotation_angle(R: np.ndarray) -> np.ndarray:
    """Angle [rad] of rotation matrices [..., 3, 3]."""
    return np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
