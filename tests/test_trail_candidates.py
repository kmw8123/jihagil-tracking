"""Synthetic candidate and display invariants. No model files or recordings required."""
import unittest

import numpy as np

from radius_trail import K, display, history, peaks


def walk(n):
    return dict(base=np.zeros((n, 3)), v=np.zeros(n, complex),
                z=np.zeros((n, K), complex), q=np.zeros((n, K)))


def query(a, *ticks):
    return history.features(history.tracks(a), np.asarray(ticks, dtype=int))


class PeakTests(unittest.TestCase):
    def test_same_xy_different_levels_and_unavailable_floor(self):
        atlas = peaks.Atlas(dict(centres=np.array([[-2., 0., 0.], [1., 0., 0.],
                                                  [1., 20., 7.]])))
        p = np.tile([.8, .05, .15], (4, 1))
        z, q = atlas.decode(p, np.array([-2., 1., 3., np.nan]))
        self.assertEqual(z.shape, (4, K))
        np.testing.assert_array_equal((q > 0).sum(1), [1, 2, 0, 0])
        # Zero is also a valid coordinate, so q, not z, signals availability.
        self.assertEqual(z[0, 0], 0j)
        self.assertAlmostEqual(z[1, 0], 20.+7.j)
        np.testing.assert_allclose(q[:, :2], [[.8, 0], [.15, .05], [0, 0], [0, 0]])
        self.assertFalse(z[q == 0].any())

    def test_suppression_uses_centres_and_keeps_exactly_six_metres(self):
        for gap, count in [(5.999, 1), (6., 2)]:
            with self.subTest(gap=gap):
                atlas = peaks.Atlas(dict(centres=np.array([[0., 0., 0.], [0., 0., gap]])))
                z, q = atlas.decode(np.array([[.75, .25]]), np.array([0.]))
                self.assertEqual(np.count_nonzero(q), count)
                if count == 2:
                    # Weighted output positions can be closer than their seed centres.
                    self.assertLess(abs(z[0, 0] - z[0, 1]), gap)

    def test_strongest_k_are_ranked_per_query(self):
        n = K + 3
        x = np.arange(n)*20.
        atlas = peaks.Atlas(dict(centres=np.c_[np.zeros(n), x, -x]))
        p = np.arange(1., n+1)
        p /= p.sum()
        z, q = atlas.decode(np.stack((p, p[::-1])), np.zeros(2))
        np.testing.assert_allclose(q, np.tile(p[::-1][:K], (2, 1)))
        np.testing.assert_allclose(z, (1.-1.j)*np.stack((x[::-1][:K], x[:K])))

    def test_reject_bad_posterior(self):
        atlas = peaks.Atlas(dict(centres=np.array([[1., 2., 3.]])))
        for p in (np.ones((2, 1)), np.ones((1, 2)), np.array([[-.2]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                atlas.decode(p, np.ones(1))


class HistoryTests(unittest.TestCase):
    def test_duplicate_peaks_do_not_multiply_support(self):
        n = len(history.LAGS)
        seeds = np.array([[1.+2.j]])
        z = np.full((1, n, K), seeds.item())
        valid = np.ones((1, n), bool)
        q = np.full(z.shape, .6)
        full = history.vote(z, q, seeds, valid)
        q[:, :, 1:] = 0.
        single = history.vote(z, q, seeds, valid)
        for left, right in zip(full, single, strict=True):
            np.testing.assert_allclose(left, right)
        _, power, stats = full
        self.assertAlmostEqual(power.item(), .6*np.exp(-history.LAGS/14.).sum())
        self.assertEqual(stats[4].item(), 13)
        self.assertEqual(stats[5].item(), 12.)

    def test_one_vote_per_lag_prefers_nearby_evidence(self):
        # A strong but more distant peak loses to the close one after distance weighting.
        z = np.zeros((1, len(history.LAGS), K), complex)
        q = np.zeros(z.shape)
        z[0, 0, :2] = [4., 0.]
        q[0, 0, :2] = [.8, .6]
        valid = np.ones(z.shape[:2], bool)
        aligned, power, stats = history.vote(z, q, np.zeros((1, 1), complex), valid)
        self.assertEqual(aligned.item(), 0j)
        self.assertAlmostEqual(power.item(), .6)
        self.assertEqual(stats[4].item(), 1)

    def test_limit_uses_travelled_distance_even_after_turnaround(self):
        a = walk(27)
        a['v'][1:12] = 1.j
        a['v'][12:23] = -1.j
        a['z'][0, 0], a['q'][0, 0] = 8.+3.j, .7
        # Exactly 12 seconds and 22 m must retain the old peak, but 13 seconds must not.
        points, ok, _ = query(a, 24, 26)
        self.assertTrue(ok[0, -1])
        self.assertAlmostEqual(points[0, -1], 8.+3.j)
        self.assertFalse(ok[1, 1:].any())
        a['v'][1] += .125j
        a['v'][12] -= .125j
        self.assertEqual(np.sum(a['v']), 0j)
        _, ok, _ = query(a, 24)
        self.assertFalse(ok[0, 1:].any())

    def test_history_resets_at_intervening_gap_or_floor_change(self):
        # At tick 10 the sampled lags miss tick 9. A one-tick break must still clear history.
        for stop in ([2., 0., 1.], [np.nan, 0., 0.]):
            with self.subTest(stop=stop):
                a = walk(26)
                a['v'][:] = .5+.25j
                a['base'][9] = stop
                a['z'][:, 0] = np.cumsum(a['v']) + 3.j
                a['q'][:, 0] = .8
                after = query(a, 10, 12, 22, 25)
                fresh = query({k: v[10:] for k, v in a.items()}, 0, 2, 12, 15)
                for x, y in zip(after, fresh, strict=True):
                    np.testing.assert_allclose(x, y, rtol=0., atol=1.e-6)
                self.assertEqual(after[1][0].sum(), 2)
                if not np.isfinite(stop).all():
                    self.assertFalse(query(a, 9)[1].any())

    def test_transport_preserves_prior_and_query_prefix(self):
        a = walk(44)
        a['v'][1:15] = .5
        a['v'][15:23] = -.5j
        a['v'][23:32] = -.5
        u = np.cumsum(a['v'])
        a['base'][:, :2] = np.c_[u.real, u.imag]
        a['z'][:, 0] = u + 2.j
        a['q'][:, 0] = .75
        ticks = [31, 0, 19, 31, 25]
        full = query(a, *ticks)
        prefix = query({k: v[:32] for k, v in a.items()}, *ticks)
        for x, y in zip(full, prefix, strict=True):
            np.testing.assert_array_equal(x, y)
        points, ok, _ = full
        np.testing.assert_array_equal(points[:, 0], u[ticks])
        np.testing.assert_allclose(points[:, 1], u[ticks]+2.j)
        self.assertTrue(ok[0, -1])
        self.assertAlmostEqual(points[0, -1], u[31]+2.j)

    def test_mask_inactive_slots_and_reject_malformed_input(self):
        a = walk(6)
        a['z'][:] = np.nan
        points, ok, feat = query(a, 4)
        self.assertEqual(ok.sum(), 1)
        self.assertTrue(np.isfinite(points).all() and np.isfinite(feat).all())
        state = history.tracks(a)
        for indices in ([1.5], [-1], [6], [[1]]):
            with self.assertRaises(ValueError):
                history.features(state, indices)
        for v in (np.zeros((2, 6)), np.full(6, np.inf)):
            with self.assertRaises(ValueError):
                history.tracks(dict(a, v=v))
        with self.assertRaises(ValueError):
            history.tracks(dict(a, q=np.full((6, K), .1)))
        a['z'][:] = 0j
        for q in (-.1, 1.5, np.nan):
            with self.assertRaises(ValueError):
                history.tracks(dict(a, q=np.full((6, K), q)))


class Column:
    """Stand in for a regressor with a prescribed output per available candidate."""
    def __init__(self, column):
        self.column = column

    def predict(self, rows):
        return rows[:, self.column]


def decide(gaps, gains, expected=.5, count=3, span=2., active=True):
    n = len(gaps)
    points = np.zeros((n, 2), complex)
    points[:, 1] = gaps
    ok = np.ones((n, 2), bool)
    ok[:, 1] = active
    x = np.zeros((n, 2, 8))
    x[:, 1, 1] = 2.
    x[:, 1, 4], x[:, 1, 5] = count, span
    x[:, 0, 6], x[:, 1, 6] = .5, expected
    x[:, 1, 7] = gains
    return display.choose((Column(6), Column(7)), points, ok, x)


class DecisionTests(unittest.TestCase):
    def test_gain_and_distance_cost_can_reverse_choice(self):
        out = decide([1., 1., 1., 20., 1.], [0., .1, -.5, .1, 1.],
                     expected=[.5, .5, .8, .5, 1.])
        # Same absolute reward and gain at 1 m and 20 m. The larger correction costs more.
        point, fraction, index = out['learned']
        np.testing.assert_array_equal(index, [0, 1, 0, 0, 1])
        np.testing.assert_array_equal(point, [0., 1., 0., 0., 1.])
        self.assertAlmostEqual(fraction[-1], .95)
        self.assertEqual(out['support'][2][2], 1)

    def test_both_rules_require_available_and_sustained_evidence(self):
        out = decide([2., 2., 2., .25, 2.], 1., expected=1.,
                     count=[3, 2, 3, 3, 3], span=[2., 2., 1., 2., 2.],
                     active=[True, True, True, True, False])
        for key in ('support', 'learned'):
            np.testing.assert_array_equal(out[key][2], [1, 0, 0, 0, 0])


class ScreenTests(unittest.TestCase):
    def test_stationary_then_sudden_discontinuities(self):
        screen = display.Screen()
        place = 7.+3.j
        self.assertEqual(screen.update(place, 0, 0j, 100.j, 1.), place)
        for _ in range(8):
            self.assertEqual(screen.update(place, 0, 0j, place, 1.), place)
        before = place
        for level, jump in [(0, 100j), (0, -100j), (1, 300+200j), (-1, -80.)]:
            after = screen.update(jump, level, 0j, -jump, 1.)
            self.assertLessEqual(abs(after-before), 1.500001)
            before = after

    def test_no_residual_correction_on_new_level(self):
        screen = display.Screen()
        screen.update(0j, 0, 0j, 0j, 1.)
        prev = screen.update(0j, 0, 0j, 4.j, 1.)
        self.assertGreater(abs(prev), 0.)
        self.assertEqual(screen.update(prev, 1, 0j, prev, 1.), prev)

    def test_supported_uturn_is_not_a_spurious_reversal(self):
        def flip(step):
            screen = display.Screen()
            screen.update(0j, 0, 0j, 0j, 1.)
            screen.update(.5j, 0, .5j, .5j, 1.)
            return screen.update(0j, 0, step, 0j, 1.)

        self.assertEqual(flip(-.5j), 0j)
        self.assertGreater(flip(.5j).imag, .25)
        self.assertGreater(flip(0j).imag, 0.)

    def test_bad_update_is_rejected_without_moving(self):
        screen = display.Screen()
        screen.update(3.j, 1, 0j, 3.j, 0.)
        for args in [(0j, 1, 0j, 0j, 1.1), (0j, np.nan, 0j, 0j, .5),
                     (0j, 1, 0j, np.inf, .5), (0j, 1, np.nan, 0j, .5)]:
            with self.assertRaises(ValueError):
                screen.update(*args)
        self.assertEqual(screen.update(3.j, 1, 0j, 3.j, .5), 3.j)


if __name__ == '__main__':
    unittest.main()
