"""Synthetic corner cases for location hypotheses and live replay."""
import unittest
from types import SimpleNamespace
import numpy as np
from field16 import memory
from match_guard import guard
from trail_vote import tracks, vote, policy, online, observations, handoff


class Fake:
    def predict(self, x):
        return np.clip(.2*x[:, 0], 0., 1.)


def walk(n):
    v = .61*np.exp(1j*np.linspace(-.8, .5, n))
    z = v.cumsum()[:, None]+np.array([1., 15., 32., 57.])[None, :]
    p = np.tile([.65, .33, .25, .13], (n, 1))
    return z, p, v


class TemporalTest(unittest.TestCase):
    def test_previous_strong_competes(self):
        z, p, v = walk(55)
        loc, x, m = tracks.history((z, p), np.zeros(len(v)), v)
        self.assertTrue(m.all())
        # The soft spatial kernel also assigns small weights to distant modes.
        d = abs(z[-1, :, None]-z[-1, None, :])
        w = p[-1]**1.45*np.exp(-.5*(d/3.6)**2)
        expected = (w*z[-1]).sum(1)/w.sum(1)
        np.testing.assert_allclose(loc[-1], expected, atol=1.e-9, rtol=0.)
        self.assertGreater(x[-1, 0, -4], 0.)
        self.assertLess(x[-1, 1, -4], 0.)

    def test_missing_evidence_flag(self):
        z, p, v = walk(55)
        p[:-1] = 0.
        _, x, m = tracks.history((z, p), np.zeros(len(v)), v)
        self.assertFalse(m[:-1].any())
        np.testing.assert_array_equal(x[-1, :, -1], 1.)
        self.assertTrue(np.isfinite(x).all())

    def test_temporal_truncation(self):
        z, p, v = walk(101)
        f = np.zeros(len(v))
        a = tracks.history((z, p), f, v)
        z[66:] += 14j
        p[66:] *= .1
        b = tracks.history((z, p), f, v, np.arange(66))
        for u, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(u[:66], y)

    def test_landing(self):
        z, p, v = walk(123)
        f = np.zeros(len(v))
        f[70:] = 1.
        p[65:] = 0.
        _, _, m = tracks.history((z, p), f, v)
        self.assertTrue(m[69].any())
        self.assertFalse(m[70:].any())

    def test_invalid(self):
        z, p, v = walk(10)
        with self.assertRaises(ValueError):
            tracks.history((z, -p), np.zeros(len(v)), v)
        with self.assertRaises(ValueError):
            tracks.history((z, p), np.zeros(len(v)), v, [10])
        with self.assertRaises(ValueError):
            tracks.score(Fake(), np.zeros((4, 5)), np.ones(4, bool))

    def test_prior_unchanged_before_delay(self):
        state = handoff.Smooth(18.)
        for j in range(49):
            row = np.array([.5*j, .3*j, 0.])
            z, p = np.array([.5*j+9j]), np.ones(1)
            y = state.step(row, j/2., .5+.3j, z, p)
            np.testing.assert_allclose(y, row)
        self.assertTrue(np.isnan(state.step(np.full(3, np.nan), 2., 0j, z, p)).all())

    def test_clipped_boundary_matches_across_roundoff(self):
        for delay in (0., 18.):
            states = [handoff.Smooth(delay), handoff.Smooth(delay)]
            prior = np.array([0., 0., 1.])
            z, p = np.zeros(3, complex), np.zeros(3)
            for s in states:
                s.step(prior, np.inf, .52, z, p)
            for i in range(1, 61):
                for sign, s in zip((-1., 1.), states, strict=True):
                    x = 1.5*i+sign*1.e-12*i
                    last = s.last
                    s.step(np.array([x, 0., 1.]), np.inf, .52, z, p)
                    self.assertLessEqual(abs(s.last-last), 1.5+1.e-12)
                self.assertLess(abs(states[0].last-states[1].last), 1.e-8)
            for s in states:
                prev = s.last
                s.step(np.array([93., 0., 1.]), np.inf, .52, z, p)
                self.assertLess(abs(s.last-prev), 1.5)

    def test_single_spike(self):
        state = handoff.Smooth(0.)
        z, p = np.array([15j]), np.array([.88])
        for k in range(30):
            y = state.step(np.zeros(3), np.inf, 0j, z, p if k == 10 else np.zeros(1))
            self.assertEqual(y, (0., 0., 0.))

    def test_action_reset(self):
        state = handoff.Smooth(0.)
        z, p = np.array([20.+0j]), np.array([.95])
        path = np.array([state.step(np.array([0., 0., float(i >= 31)]), np.inf, 0j, z,
                                    p if i < 31 else 0.*p) for i in range(64)])
        self.assertGreater(path[30, 0], 10.)
        self.assertLess(path[-1, 0], 1.)
        self.assertLessEqual(abs(np.diff(path[:, 0])).max(), 1.50001)
        self.assertIsNone(state.point)

    def test_stream(self):
        z, p, v = walk(115)
        f = np.zeros(len(v))
        f[86:] = 1.
        p[60:72] = 0.
        p[86:] = 0.
        y = v.cumsum()
        turn = np.full(len(v), .014)
        view = np.c_[y.real-7., y.imag, f]
        age = np.arange(len(v))*.5
        tree = Fake()
        index = guard.atlas(SimpleNamespace(z=y, floor=f))
        info = observations.summarize(tree, (z, p), f, v)
        pts, w = memory.consensus(z, p, f, v)
        for name in observations.BRANCHES:
            info[name+'_pos'], info[name+'_power'], info[name+'_leader'] = pts, w, p[:, 0]
        h = vote.hypotheses(info, f, v, turn)
        base = guard.render(index, view, age, v, (pts, w), True)
        rows = {k: vote.render(view, age, v, r) for k, r in h.items()}
        rows.update({k: handoff.render(k, base, age, v, h) for k in handoff.MODES})
        instance = online.Stream(tree, index)
        for i in range(len(y)):
            peaks = {k: (z[i], p[i]) for k in observations.BRANCHES}
            obs = instance.tick(view[i], age[i], v[i], turn[i], peaks)
            np.testing.assert_allclose(base[i], obs['cross_guard'], atol=1.e-8)
            for k in rows:
                np.testing.assert_allclose(rows[k][i], obs[k], atol=1.e-8)
        self.assertLessEqual(len(instance.clock), 65)
        lost = instance.tick(np.full(3, np.nan), np.inf, v[-1], 0., peaks)
        self.assertTrue(all(np.isnan(row).all() for row in lost.values()))
        self.assertEqual(len(instance.summary), 0)
        with self.assertRaises(ValueError):
            instance.tick(view[0], -1., v[0], turn[0], peaks)

    def test_any_loss_blocks(self):
        modes = {}
        for m in ('full', 'sparse', 'none'):
            scores = {k: dict(pass5=10, pass3=8) for k in (*vote.NAMES, *handoff.MODES, 'cross_guard')}
            modes[m] = dict(scores=scores, screens={k: dict(reverse_1=0) for k in scores})
        modes['none']['scores']['carry']['pass5'] = 100
        modes['full']['scores']['carry']['pass5'] = 9
        self.assertEqual(policy.choose(modes), 'cross_guard')
