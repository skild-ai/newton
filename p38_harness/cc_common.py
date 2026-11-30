"""Shared helpers of the ccompact probes: sampled worlds, per-kernel profile, buffer breakdown."""

from __future__ import annotations

import collections

import numpy as np
import warp as wp


def sample_worlds(n: int, k: int = 9) -> list[int]:
    """World 0, ``k`` worlds spread over the interior and the last world (deduplicated, sorted)."""
    if n <= 1:
        return [0]
    inner = np.linspace(1, n - 2, k).round().astype(int) if n > 2 else np.array([], dtype=int)
    return sorted({0, n - 1, *[int(x) for x in inner if 0 < x < n - 1]})


def world_offsets(n: int, spacing) -> np.ndarray:
    """Translation of each replicated world (ModelBuilder.replicate with ``spacing``, up axis Z); zeros for 1 world."""
    if n <= 1:
        return np.zeros((1, 3))
    import newton  # noqa: PLC0415

    return np.asarray(newton.utils.compute_world_offsets(n, spacing, newton.Axis.Z), dtype=np.float64).reshape(n, 3)


class PenStats:
    """Penetration of active contacts from the probe's own geometry (same computation for every solver).

    ``add(world, t, d)`` takes the signed penetrations d [m] (positive: interpenetration) of the contacts active in one
    frame (within ``ACTIVE`` of touching). The summary pools the checked worlds: peak and p99 over all samples, the
    mean over active contacts and frames for the whole run and for steady contact (``steady(world, t)`` true), and the
    sample counts behind each mean.
    """

    ACTIVE = 5.0e-4  # [m] a contact closer than this to touching counts as active

    def __init__(self):
        self.samples = []  # (world, t, d array)

    def add(self, world, t, d):
        d = np.asarray(d, dtype=np.float64)
        d = d[d >= -self.ACTIVE]
        if d.size:
            self.samples.append((world, float(t), d))

    def summary(self, steady=None):
        if not self.samples:
            return dict(pen_peak_mm=0.0, pen_p99_mm=0.0, pen_mean_mm=None, pen_mean_steady_mm=None, n_active=0,
                        n_active_steady=0)
        allv = np.concatenate([d for _, _, d in self.samples])
        st = [d for w, t, d in self.samples if steady is None or steady(w, t)]
        sv = np.concatenate(st) if st else np.zeros(0)
        return dict(
            pen_peak_mm=float(1e3 * allv.max()),
            pen_p99_mm=float(1e3 * np.percentile(allv, 99)),
            pen_mean_mm=float(1e3 * allv.mean()),
            pen_mean_steady_mm=float(1e3 * sv.mean()) if sv.size else None,
            n_active=int(allv.size),
            n_active_steady=int(sv.size),
        )


def health_update(h: dict, solver, contacts) -> None:
    """Track the step's contact count against its capacity and Steel's dense rows (count, dropped) per frame."""
    if contacts is not None:
        h["contacts_max"] = max(h.get("contacts_max", 0), int(contacts.rigid_contact_count.numpy()[0]))
        h["contact_capacity"] = int(contacts.rigid_contact_max)
    if hasattr(solver, "_row_dropped_dense"):
        h["rows_max"] = max(h.get("rows_max", 0), int(solver._constraint_count.numpy().max()))
        h["rows_dropped_max"] = max(h.get("rows_dropped_max", 0), int(solver._row_dropped_dense.numpy().max()))


def ds_phases(solver, worlds: int):
    """Mean per-world latency [us] of the sparse direct solve block's phases at the last launch: assembly, factor,
    solves + contact responses, contact responses alone (worlds 40.. only: worlds 1-39 share slots with world 0's
    level stamps)."""
    buf = getattr(solver, "_closure_direct_sparse", None)
    if buf is None or worlds <= 41:
        return None
    t = buf.timing.numpy()[: 4 * worlds].reshape(worlds, 4)[40:].astype(np.float64) / 1e3
    return [float(x) for x in t.mean(0)]


def profile(frame, nf: int = 6) -> dict:
    """Per-kernel GPU time [ms per frame] of ``nf`` eager frames (Warp timing)."""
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
    return dict(total_ms=tot / nf, ops=len(res) / nf, kernels=[(n, t / nf, k // nf) for n, (t, k) in top[:60]])


def _arrays(obj, prefix, seen, out, depth=0):
    if depth > 3 or id(obj) in seen:
        return
    seen.add(id(obj))
    items = obj.items() if isinstance(obj, dict) else (vars(obj).items() if hasattr(obj, "__dict__") else [])
    for k, v in items:
        name = f"{prefix}.{k}"
        if isinstance(v, wp.array):
            if id(v) in seen or v.ptr is None:
                continue
            seen.add(id(v))
            # Zero-stride views (stand-ins) own no storage of their own.
            nbytes = v.capacity if getattr(v, "capacity", None) else v.size * wp.types.type_size_in_bytes(v.dtype)
            if any(s == 0 for s in v.strides):
                nbytes = 0
            out.append((name, int(nbytes), tuple(v.shape)))
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                if isinstance(x, wp.array):
                    _arrays({f"{k}[{i}]": x}, prefix, seen, out, depth + 1)
                elif hasattr(x, "__dict__") and not isinstance(x, type):
                    _arrays(x, f"{name}[{i}]", seen, out, depth + 1)
        elif isinstance(v, dict):
            _arrays(v, name, seen, out, depth + 1)
        elif hasattr(v, "__dict__") and not isinstance(v, (type, wp.Kernel)) and not callable(v):
            mod = type(v).__module__ or ""
            if mod.startswith(("newton", "warp")) or "steel" in mod:
                _arrays(v, name, seen, out, depth + 1)


def buffer_breakdown(worlds: int, **objs) -> dict:
    """Bytes of every reachable Warp array per owner (solver, pipeline, contacts, model, states), MiB per world."""
    seen, rows = set(), []
    for owner, obj in objs.items():
        if obj is not None:
            _arrays(obj, owner, seen, rows)
    rows.sort(key=lambda r: -r[1])
    mib = 1.0 / 2**20
    by_owner = collections.defaultdict(float)
    for name, nb, _ in rows:
        by_owner[name.split(".")[0]] += nb * mib
    solver = objs.get("solver")
    m_d = getattr(solver, "_articulation_constraint_max", None)
    cap = int(getattr(objs.get("contacts"), "rigid_contact_max", 0) or 0)

    def category(name, shape):
        if name.startswith(("solver._J_by_size", "solver._Y_by_size", "solver._J_world", "solver._Y_world")):
            return "dense J and Y rows"
        if name.split(".")[-1] in ("cJ", "cY", "chead", "cbase") and "_closure_direct_sparse" in name:
            return "compact contact rows"
        if "_closure_direct_sparse" in name:
            return "sparse closure solve"
        if "_friction_patches" in name:
            return "friction patches (contact capacity)"
        if name.startswith("contacts."):
            return "contact buffer (contact capacity)"
        if name.startswith("pipe."):
            return "collision pipeline"
        if name.startswith(("model.", "s0.", "s1.")):
            return "model and states"
        if name.startswith("solver.") and len(shape) >= 1 and cap and shape[0] in (cap, 2 * cap, cap + 1):
            return "Steel per-contact arrays (contact capacity)"
        if name.startswith("solver.") and len(shape) == 2 and m_d and shape[0] == worlds and shape[1] == m_d:
            return "Steel row metadata (worlds x row slots)"
        return "other solver"

    by_cat = collections.defaultdict(float)
    for name, nb, shape in rows:
        by_cat[category(name, shape)] += nb * mib / max(1, worlds)
    return dict(
        by_category_mib_per_world={k: v for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
        total_mib=sum(r[1] for r in rows) * mib,
        per_world_mib=sum(r[1] for r in rows) * mib / max(1, worlds),
        by_owner={k: v for k, v in sorted(by_owner.items(), key=lambda kv: -kv[1])},
        top=[(n, round(b * mib, 3), list(s)) for n, b, s in rows[:40]],
    )


# ---------------------------------------------------------------------------------------------------------------
# framefix: precise body poses for far-placed worlds. body_q is float32 in world coordinates, so a world 256 m out
# carries ~1.5e-5 m of rounding per body (more after an FK chain): differences of nearby points measured from it (loop
# gaps) would be dominated by storage noise. Fk64 recomputes each world's body poses in float64 from its joint
# coordinates (the angles are exact; the root position's rounding is a rigid translation that cancels in every gap).
# ---------------------------------------------------------------------------------------------------------------


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def _qrot(q, v):
    u = q[:3]
    return v + 2.0 * np.cross(u, np.cross(u, v) + q[3] * v)


def _tmul(a, b):
    return np.concatenate([a[:3] + _qrot(a[3:], b[:3]), _qmul(a[3:], b[3:])])


def _tinv(a):
    qi = np.array([-a[3], -a[4], -a[5], a[6]])
    return np.concatenate([-_qrot(qi, a[:3]), qi])


class Fk64:
    """Float64 forward kinematics of one world's articulated bodies from its joint coordinates (world frame)."""

    def __init__(self, model, worlds):
        import newton  # noqa: PLC0415

        self.T = newton.JointType
        self.nj = model.joint_count // worlds
        self.nb = model.body_count // worlds
        g = lambda a: a.numpy()  # noqa: E731
        self.X_p, self.X_c = g(model.joint_X_p).astype(np.float64), g(model.joint_X_c).astype(np.float64)
        self.par, self.ch, self.art = g(model.joint_parent), g(model.joint_child), g(model.joint_articulation)
        self.jt, self.qs, self.ds = g(model.joint_type), g(model.joint_q_start), g(model.joint_qd_start)
        self.ax = g(model.joint_axis).astype(np.float64)
        self.X_c_inv = np.array([_tinv(x) for x in self.X_c])

    def _joint(self, j, q):
        t, qs, ax = self.jt[j], self.qs[j], self.ax[self.ds[j]] if self.ds[j] < len(self.ax) else None
        if t == self.T.REVOLUTE:
            a = ax / np.linalg.norm(ax)
            h = 0.5 * q[qs]
            return np.concatenate([np.zeros(3), np.sin(h) * a, [np.cos(h)]])
        if t == self.T.PRISMATIC:
            return np.concatenate([ax * q[qs], [0.0, 0.0, 0.0, 1.0]])
        if t == self.T.BALL:
            r = q[qs : qs + 4]
            return np.concatenate([np.zeros(3), r / np.linalg.norm(r)])
        if t == self.T.FREE:
            r = q[qs + 3 : qs + 7]
            return np.concatenate([q[qs : qs + 3], r / np.linalg.norm(r)])
        if t == self.T.FIXED:
            return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        raise NotImplementedError(f"joint type {t}")

    def world(self, joint_q, w, fallback):
        """Body poses [nb, 7] (p, quat xyzw) of world ``w``; bodies no articulated joint reaches keep ``fallback``."""
        q = np.asarray(joint_q, dtype=np.float64)
        b0 = w * self.nb
        out = np.array(fallback, dtype=np.float64, copy=True)
        pose = {}
        for j in range(w * self.nj, (w + 1) * self.nj):
            if self.art[j] < 0:
                continue
            p = self.par[j]
            X = self.X_p[j] if p < 0 else _tmul(pose[p] if p in pose else out[p - b0], self.X_p[j])
            X = _tmul(_tmul(X, self._joint(j, q)), self.X_c_inv[j])
            pose[self.ch[j]] = X
            out[self.ch[j] - b0] = X
        return out


def precise_world_poses(fk64, fk_dev, joint_q_all, w, bq32):
    """framefix: float64 FK poses of world ``w`` when they agree with the float32 body_q within 1 mm (joint_q is
    published); otherwise the float32 poses. ``fk_dev`` = [max deviation [m], fallbacks]."""
    bq64 = fk64.world(joint_q_all, w, bq32)
    dev = float(np.abs(bq64[:, :3] - bq32[:, :3]).max())
    fk_dev[0] = max(fk_dev[0], dev)
    if dev < 1.0e-3:
        return bq64
    fk_dev[1] += 1
    return np.asarray(bq32, dtype=np.float64)
