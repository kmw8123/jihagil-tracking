"""Synthetic checks of the causal candidate ranker. No caches or labels."""
import unittest

import numpy as np

from history_rank import estimator as e


def scene(n=43):
    i = np.arange(n)
    v = (.43+.03*np.sin(i/5.))*np.exp(.04j*i)
    path = np.cumsum(v)
    raw = path+.52j*np.cos(.18*i)
    shown = path+.7*np.sin(.25*i)-.26j
    s = np.c_[raw.real, raw.imag, np.zeros(n)]
    view = np.c_[shown.real, shown.imag, np.zeros(n)]
    z = path[::2, None]+np.array([7.3+.5j, 2.71j, 1.4, 3.1j, -4., 0., 0., 0.])
    score = np.tile([.81, .71, .35, .2, .1, 0., 0., 0.], (len(z), 1))
    return s, view, v, z, score


def cut(data, n):
    s, view, v, z, score = data
    return s[:n], view[:n], v[:n], z[:(n+1)//2], score[:(n+1)//2]


class ToyRank:
    def predict(self, x):
        # Column zero is distance to the existing display. Only prefer
        # candidates in a particular annulus, independent of world coordinates.
        return np.where((x[:, 0] > 6.) & (x[:, 0] < 9.), .4, -.2)


def replay(data):
    target, gain = e.rank(ToyRank(), *data, True)
    shown, _ = e.adjust(*data[:3], target, gain, .2)
    return target, gain, shown


class Estimator(unittest.TestCase):
    def test_prefix_equivalence_including_odd_ticks(self):
        data = scene()
        whole = replay(data)
        self.assertTrue((whole[1] > .2).any())
        for n in (1, 2, 3, 8, 15, 16, 17, 26, 39, 42):
            short = cut(data, n)
            for left, right in zip(whole, replay(short), strict=True):
                np.testing.assert_allclose(left[:n], right, atol=1.e-9, rtol=0.)
            for left, right in zip(e.evidence(*data, True, [n-1]),
                                   e.evidence(*short, True, [n-1]), strict=True):
                np.testing.assert_array_equal(left, right)

    def test_rigid_transform_equivariance_and_invariant_features(self):
        data = scene()
        s, view, v, z, score = data
        rotation, offset = np.exp(.83j), 61.4-35.8j
        def transform(rows):
            moved = e.coord(rows)*rotation+offset
            return np.c_[moved.real, moved.imag, rows[:, 2]]
        rotated = transform(s), transform(view), v*rotation, z*rotation+offset, score
        ticks = np.arange(len(v))
        before, x, ok = e.evidence(*data, True, ticks)
        after, x2, ok2 = e.evidence(*rotated, True, ticks)
        np.testing.assert_allclose(after, before*rotation+offset, atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(x, x2, atol=2.e-5, rtol=1.e-6)
        np.testing.assert_array_equal(ok, ok2)
        target, gain, shown = replay(data)
        moved, score2, shown2 = replay(rotated)
        np.testing.assert_allclose(moved, target*rotation+offset, atol=1.e-8, rtol=0.)
        np.testing.assert_array_equal(gain, score2)
        np.testing.assert_allclose(transform(shown), shown2, atol=1.e-8, rtol=0.)

    def test_zero_padding_nonfinite_entries_and_one_vote_per_second(self):
        s, view, v, z, score = scene(17)
        ticks = np.arange(len(v))
        baseline = e.evidence(s, view, v, z, score, False, ticks)
        z[score == 0.] = 500.-900.j
        z[:, -1] = np.nan
        score[:, -1] = 1.  # A non-finite proposal still has no vote.
        score[:, -2] = np.nan
        for old, new in zip(baseline, e.evidence(s, view, v, z, score, False, ticks), strict=True):
            np.testing.assert_array_equal(old, new)
        score[:] = 0.
        z[:] = 0.
        options, x, valid = e.evidence(s, view, v, z, score, False, ticks)
        self.assertTrue(np.isfinite(x).all())
        self.assertFalse(valid[:, 4:].any())
        np.testing.assert_allclose(options[:, 4:], np.tile(e.coord(view)[:, None], (1, 8)))
        z[:, 0] = v.cumsum()[::2]+3.
        z[-1, :] += 1.
        score[:, 0] = .8
        center = e.evidence(s, view, v, z, score, False, [16])[0][0, 4]
        z[-1, :] = z[-1, 0]
        score[-1, :] = .8
        repeated = e.evidence(s, view, v, z, score, False, [16])[0][0, 4]
        self.assertAlmostEqual(abs(repeated-center), 0., places=10)

    def test_current_candidate_and_next_half_second_use_only_known_motion(self):
        s, view, v, z, score = scene(6)
        z[1, 0], z[2, 0] = 15.+3.j, -13.+8.j
        options, features, valid = e.evidence(s, view, v, z, score, True, [0, 2, 3, 4])
        self.assertFalse(valid[0].any())
        np.testing.assert_array_equal(valid[1:, 5], True)
        np.testing.assert_allclose(options[1:, 5], [z[1, 0], z[1, 0]+v[3], z[2, 0]])
        np.testing.assert_array_equal(features[:, 0, -2], [0., 0., 1., 0.])
        np.testing.assert_array_equal(features[:, :, -1], 1.)

    def test_floor_change_mismatch_and_gap_forget_prior_candidates(self):
        s, view, v, z, score = scene(18)
        s[5:, 2] = view[5:, 2] = 1.  # Reset on an odd tick.
        view[9, 2] = 2.              # Delayed handoff.
        s[13, :2] = np.nan
        v[16] = np.nan
        good, start = e.segments(s, view, v)
        np.testing.assert_array_equal(np.flatnonzero(~good), [9, 13, 16])
        np.testing.assert_array_equal(start, [0]*5+[5]*4+[9]+[10]*3+[13, 14, 14, 16, 17])
        ticks = np.arange(len(v))
        before = e.evidence(s, view, v, z, score, False, ticks)
        self.assertTrue(np.isfinite(before[1]).all())
        self.assertFalse(before[2][start == ticks].any())
        for reset in (5, 10, 14):
            changed = z.copy()
            changed[2*np.arange(len(z)) < reset] += 17.+7.j
            after = e.evidence(s, view, v, changed, score, False, ticks)
            for left, right in zip(before, after, strict=True):
                np.testing.assert_array_equal(left[reset:], right[reset:])

    def test_speed_cap_gap_and_confirmed_adjustment(self):
        s = np.zeros((16, 3))
        s[4:, 2] = 1.
        s[8] = np.nan
        s[9:, 0] = 14.
        old = s.copy()
        v = np.zeros(len(s), complex)
        gain = np.zeros(len(s))
        gain[[1, 2, 5, 6, 10, 11, 12]] = .6
        target = np.full(len(s), 8.+0j)
        target[11:] = 24.+0j
        result, count = e.adjust(s, s, v, target, gain, .3)
        self.assertEqual(count, 3)
        self.assertEqual(result[1, 0], 0.)
        self.assertGreater(result[2, 0], 0.)
        self.assertEqual(result[4, 0], 0.)
        self.assertTrue(np.isnan(result[8]).all())
        self.assertLessEqual(result[9, 0]-result[7, 0], 3.)
        ticks = np.flatnonzero(np.isfinite(result).all(axis=1))
        self.assertTrue((abs(np.diff(e.coord(result)[ticks])) <= 1.5*np.diff(ticks)+1.e-9).all())
        np.testing.assert_array_equal(result[:, 2], s[:, 2])
        np.testing.assert_array_equal(s, old)

    def test_old_floor_correction_is_rate_limited_but_never_relearned(self):
        view = np.zeros((11, 3))
        view[5:, 2] = -1.
        gain = np.r_[np.ones(5), np.zeros(6)]
        target = np.full(len(view), 20.+0j)
        result, count = e.adjust(view, view, np.zeros(len(view), complex), target, gain, .5)
        self.assertEqual(count, 4)
        # Reaching 3.4 m on floor 0 requires three capped steps back on -1.
        # The last 0.4 m must not become a new correction decaying at 85%.
        np.testing.assert_allclose(result[4:8, 0], [3.4, 1.9, .4, 0.], atol=1.e-12)
        np.testing.assert_array_equal(result[7:], view[7:])

    def test_toy_rank_baseline_and_utility(self):
        data = scene(10)
        target, gain = e.rank(ToyRank(), *data, False)
        self.assertEqual(gain[0], 0.)
        self.assertTrue((gain[1:] == .4).all())
        self.assertTrue((abs(target[1:]-e.coord(data[1])[1:]) > 6.).all())
        class Reject:
            def predict(self, x):
                return np.full(len(x), -.1)
        target, gain = e.rank(Reject(), *data, False)
        np.testing.assert_array_equal(target, e.coord(data[1]))
        np.testing.assert_array_equal(gain, 0.)
        value = e.utility(np.array([0., 3., 3.00001, 5., 5.00001, 100.]))
        self.assertAlmostEqual(value[0], 1.)
        self.assertTrue((np.diff(value) < 0.).all())
        self.assertAlmostEqual(value[1]-value[2], .25, places=5)
        self.assertAlmostEqual(value[3]-value[4], .45, places=5)

    def test_no_reference_inputs_and_malformed_clock(self):
        data = scene(9)
        for key in ('mark', 'POSI', 'truth', 'site'):
            with self.assertRaises(TypeError):
                e.rank(ToyRank(), *data, True, **{key: np.zeros(1)})
        for tick in (-1, 9):
            with self.assertRaises(ValueError):
                e.evidence(*data, False, [tick])
        with self.assertRaises(ValueError):
            e.evidence(*data[:3], data[3][:-1], data[4][:-1], True, [2])


if __name__ == '__main__':
    unittest.main()
