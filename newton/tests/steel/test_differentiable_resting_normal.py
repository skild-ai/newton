# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Normal-direction gradients of a single resting contact in differentiable Steel rollouts.

A resting contact's gradients along the normal match central differences for the implicit and unrolled adjoints.
Two places where the forward is not smooth make central differences with a large step disagree with them:

* a contact that starts the step at zero gap, where the forward switches between the speculative step (the gap
  closes in one step, ``d vz / d z0 = -1/dt``) and the position correction of an overlap (``-beta/dt``);
* a sliding contact that starts to stick (a ball that starts to roll) inside the rollout, where a step of a few
  tenths of a millimetre in the start height moves the switch to another step.

At both places the hard adjoints return the derivative on the side of the nominal state; the barrier adjoint
smooths the zero-gap kink.
"""

import unittest

import numpy as np
import warp as wp

import newton
from newton.solvers import SolverSteel
from newton.tests.unittest_utils import add_function_test, get_test_devices

_DT = 1.0 / 120.0
_BETA = 0.2  # Steel's default contact position-correction factor


def _resting_model(device, shape, margin, overlap):
    """A free sphere (radius 0.08) or cube (half size 0.05) on the ground plane, ``overlap`` into it."""
    builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
    cfg = newton.ModelBuilder.ShapeConfig(mu=0.5, restitution=0.0, margin=margin)
    half = 0.08 if shape == "sphere" else 0.05
    body = builder.add_body(xform=wp.transform((0.0, 0.0, half + 2.0 * margin - overlap), wp.quat_identity()), mass=1.0)
    if shape == "sphere":
        builder.add_shape_sphere(body, radius=half, cfg=cfg)
    else:
        builder.add_shape_box(body, hx=half, hy=half, hz=half, cfg=cfg)
    builder.add_ground_plane(cfg=cfg)
    return builder.finalize(device=device, requires_grad=True)


class _Rollout:
    """A taped or plain rollout of a resting-contact scene with start offsets along z."""

    def __init__(self, device, shape, margin, overlap, adjoint, steps, qd0=(0.0,) * 6):
        self.device, self.shape, self.margin, self.overlap = device, shape, margin, overlap
        self.adjoint, self.steps, self.qd0 = adjoint, steps, np.asarray(qd0, np.float64)

    def run(self, dz=0.0, dvz=0.0, dfz=0.0, tape=None):
        from newton._src.solvers.steel.differentiable import DifferentiableOptions  # noqa: PLC0415

        model = _resting_model(self.device, self.shape, self.margin, self.overlap)
        opts = DifferentiableOptions(
            pgs_adjoint=self.adjoint,
            forward="production",
            implicit_regularization=0.0,
            parameter_check="off",
            friction_gradients=False,
        )
        solver = SolverSteel(
            model,
            iterations=64,
            nesterov_momentum=False,
            contact_warmstart=False,
            friction_anchor_beta=0.0,
            enable_restitution=False,
            deterministic=wp.DeterministicMode.RUN_TO_RUN,
            differentiable=True,
            differentiable_options=opts,
        )
        pipeline = newton.CollisionPipeline(model, rigid_contact_max=16, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        taped = tape is not None
        states = [model.state(requires_grad=taped) for _ in range(self.steps + 1)]
        q = states[0].joint_q.numpy().astype(np.float64)
        q[2] += dz
        qd = self.qd0.copy()
        qd[2] += dvz
        states[0].joint_q.assign(q.astype(np.float32))
        states[0].joint_qd.assign(qd.astype(np.float32))
        newton.eval_fk(model, states[0].joint_q, states[0].joint_qd, states[0])
        control = model.control(requires_grad=taped)
        f = np.zeros(model.joint_dof_count, np.float32)
        f[2] = dfz
        control.joint_f.assign(f)
        for k in range(self.steps):
            contacts = pipeline.contacts()
            pipeline.collide(states[k], contacts)
            count = int(contacts.rigid_contact_count.numpy()[0])
            assert count > 0, "the resting contact must stay in the contact set"
            if taped:
                with tape:
                    solver.step(states[k], states[k + 1], control, contacts, _DT)
            else:
                solver.step(states[k], states[k + 1], control, contacts, _DT)
        return states, control

    def final(self, **kw):
        states, _ = self.run(**kw)
        return np.concatenate([states[-1].joint_q.numpy(), states[-1].joint_qd.numpy()]).astype(np.float64)

    def gradients(self, index):
        """AD of final coordinate/velocity ``index`` (q then qd) w.r.t. z0, vz0 and the z joint force."""
        tape = wp.Tape()
        states, control = self.run(tape=tape)
        nq = states[-1].joint_q.shape[0]
        gq = np.zeros(nq, np.float32)
        gqd = np.zeros(states[-1].joint_qd.shape[0], np.float32)
        if index < nq:
            gq[index] = 1.0
        else:
            gqd[index - nq] = 1.0
        tape.backward(
            grads={
                states[-1].joint_q: wp.array(gq, device=self.device),
                states[-1].joint_qd: wp.array(gqd, device=self.device),
            }
        )
        return (
            float(states[0].joint_q.grad.numpy()[2]),
            float(states[0].joint_qd.grad.numpy()[2]),
            float(control.joint_f.grad.numpy()[2]),
        )


def test_resting_normal_gradients_match_fd(test, device):
    """Final height and normal velocity w.r.t. start height, start normal velocity and normal joint force."""
    z, vz = 2, 7 + 2  # final z coordinate, final z velocity (7 coordinates, then 6 velocities)
    for adjoint in ("implicit", "unrolled"):
        for shape in ("sphere", "box"):
            for margin in (0.0, 0.004):
                r = _Rollout(device, shape, margin, 0.0015, adjoint, steps=3)
                fd = {}
                for name, kw, eps in (("z0", "dz", 1.0e-4), ("vz0", "dvz", 1.0e-4), ("fz", "dfz", 1.0e-2)):
                    fd[name] = (r.final(**{kw: eps}) - r.final(**{kw: -eps})) / (2.0 * eps)
                for out in (z, vz):
                    ad = dict(zip(("z0", "vz0", "fz"), r.gradients(out), strict=True))
                    for name in ("z0", "vz0", "fz"):
                        with test.subTest(adjoint=adjoint, shape=shape, margin=margin, out=out, wrt=name):
                            atol = 1.0e-5 if name == "fz" else 1.0e-3
                            test.assertLessEqual(abs(ad[name] - fd[name][out]), atol + 1.0e-3 * abs(fd[name][out]))
                # The rollout is not trivial: the overlap is corrected by beta per step.
                test.assertAlmostEqual(r.gradients(z)[0], (1.0 - _BETA) ** 3, delta=1.0e-4)


def test_zero_gap_kink_is_one_sided(test, device):
    """At zero start gap the hard adjoints give one side's derivative; the barrier adjoint gives about the mean."""
    z, vz = 2, 9
    sides = ((1.0 - _BETA, -_BETA / _DT), (0.0, -1.0 / _DT))  # overlap side, separated (speculative) side
    for margin in (0.0, 0.004):
        for adjoint in ("implicit", "unrolled"):
            r = _Rollout(device, "sphere", margin, 0.0, adjoint, steps=1)
            c, p, m = r.final(), r.final(dz=1.0e-4), r.final(dz=-1.0e-4)
            one_sided = {((c - m) / 1.0e-4)[z], ((p - c) / 1.0e-4)[z]}
            ad_z, ad_vz = r.gradients(z)[0], r.gradients(vz)[0]
            with test.subTest(margin=margin, adjoint=adjoint):
                test.assertTrue(any(abs(ad_z - s) < 1.0e-3 for s in one_sided), (ad_z, one_sided))
                side = min(sides, key=lambda s: abs(s[0] - ad_z))
                test.assertLess(abs(ad_z - side[0]), 1.0e-3)
                test.assertLess(abs(ad_vz - side[1]), 1.0e-3 * abs(side[1]))
                # Central differences straddle the kink and give the mean of the two sides.
                test.assertAlmostEqual(((p - m) / 2.0e-4)[z], 0.5 * (1.0 - _BETA), delta=1.0e-2)
        barrier = _Rollout(device, "sphere", margin, 0.0, "barrier", steps=1)
        with test.subTest(margin=margin, adjoint="barrier"):
            test.assertAlmostEqual(barrier.gradients(z)[0], 0.5 * (1.0 - _BETA), delta=1.0e-2)


def test_stick_slip_switch_is_one_sided(test, device):
    """A sliding ball that starts to roll in step 3: AD matches small-step and nominal-side differences.

    This is the scene of an earlier report of a 6x normal-direction error (sphere on a plane, 4 mm shape margin,
    sliding at (0.6, 0.3) m/s). The ball rolls at the end of step 3; raising it by 3e-4 m lowers the normal impulse
    enough that it still slides at the end of step 3, so a central difference with that step crosses the switch.
    """
    radius = 0.08 + 0.004
    x, qx = 0, 3
    for adjoint in ("implicit", "unrolled"):
        r = _Rollout(device, "sphere", 0.004, 0.0015, adjoint, steps=3, qd0=(0.6, 0.3, 0.0, 0.0, 0.0, 0.0))

        def slip(s):
            v, w = s[7:10], s[10:13]
            return float(np.linalg.norm(v[:2] - radius * np.array([w[1], -w[0]])))

        c = r.final()
        small = 3.0e-5
        p, m = r.final(dz=small), r.final(dz=-small)
        big_p, big_m = r.final(dz=3.0e-4), r.final(dz=-3.0e-4)
        for out in (x, qx):
            ad = r.gradients(out)[0]
            with test.subTest(adjoint=adjoint, out=out):
                fd_small = (p[out] - m[out]) / (2.0 * small)
                fd_back = (c[out] - big_m[out]) / 3.0e-4
                fd_big = (big_p[out] - big_m[out]) / 6.0e-4
                test.assertLessEqual(abs(ad - fd_small), 1.0e-2 * abs(fd_small))
                test.assertLessEqual(abs(ad - fd_back), 1.0e-2 * abs(fd_back))
                # The large central difference crosses the switch and is more than 5 % off.
                test.assertGreater(abs(fd_big - ad), 5.0e-2 * abs(ad))
        with test.subTest(adjoint=adjoint, check="switch"):
            test.assertLess(slip(c), 1.0e-3)  # rolls at the end of step 3
            test.assertLess(slip(big_m), 1.0e-3)
            test.assertGreater(slip(big_p), 5.0 * slip(c))  # still slides


class TestDifferentiableRestingNormal(unittest.TestCase):
    pass


devices = get_test_devices()
for _name, _fn in (
    ("test_resting_normal_gradients_match_fd", test_resting_normal_gradients_match_fd),
    ("test_zero_gap_kink_is_one_sided", test_zero_gap_kink_is_one_sided),
    ("test_stick_slip_switch_is_one_sided", test_stick_slip_switch_is_one_sided),
):
    add_function_test(TestDifferentiableRestingNormal, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
