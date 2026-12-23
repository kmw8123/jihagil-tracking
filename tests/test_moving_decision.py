"""Decision and recovery regressions using only synthetic half-second streams."""
import unittest

import numpy as np

from moving_grid import decision, recover


def walk(steps, offset=0j):
    v = np.asarray(steps, complex)
    n = len(v)
    here = v.cumsum()
    base = np.c_[here.real, here.imag, np.zeros(n)]
    z = here + offset
    x = np.tile([.8, .12, .1, .4, .75, .84, 1., .6, .2, .7, .02, 0., .3, .6], (n, 1))
    x[:, 11] = abs(z-here)
    return dict(t=.5*np.arange(1, n+1), v=v, base=base, z=z, x=x,
                peak=z.copy(), power=np.full(n, .5))


def outputs(a):
    return (decision.screen(a, decision.deterministic(a['x'])),
            recover.apply(a, a['peak'], a['power']))


def position(screen):
    return screen[:, 0] + 1j*screen[:, 1]


class CandidateSelection(unittest.TestCase):
    def test_gain_and_distance_gates_are_strict(self):
        a = walk(np.zeros(6), 8.)
        x = a['x']
        x[1, 11] = 19.
        x[2, 11] = 30.
        x[3, 5] = .15
        scores = np.tile([.25, .85], (6, 1))
        scores[4] = [.25, .50]
        scores[5] = [.01, .35]
        np.testing.assert_array_equal(decision.deterministic(x) > 0,
                                      [True, False, False, False, True, True])
        p = decision.request(x, scores, .25)
        np.testing.assert_array_equal(p > 0, [True, True, False, False, False, False])
        self.assertTrue(np.all(p <= .92))
        np.testing.assert_array_equal(decision.request(x, scores, 1.1), 0.)

    def test_lag_geometry_uses_displacement_instead_of_path_length(self):
        a = walk([0., 1., 1., -1., -1.], 3+4j)
        # From index 0 to 2, base overstates eastward travel by one metre.
        a['base'][2, 0] += 1.
        x = decision.features(a)
        self.assertEqual(x.shape, (5, 114))
        # Two-tick lag. Grid motion fits the steps, base motion differs by 1m.
        np.testing.assert_allclose(x[2, 18:21], [1., 0., 1.])
        np.testing.assert_allclose(x[2, 23:28], [2., 2., 2., 4., 1.])
        # Six-tick lag truncates at launch. A U-turn ends at the origin.
        np.testing.assert_allclose(x[-1, 39:43], [4., 0., 0., 0.])

    def test_rotation_translation_clock_and_floor_number_do_not_leak(self):
        a = walk([0j, .5j, .5+.5j, -.6]*20, 2-3j)
        before = decision.features(a)
        shifted = 7-10j
        a['t'] += 100.
        b = a['base']
        rotated = 1j*position(b)+shifted
        b[:, 0], b[:, 1], b[:, 2] = rotated.real, rotated.imag, -3
        a['v'] *= 1j
        a['z'] = 1j*a['z']+shifted
        np.testing.assert_allclose(decision.features(a), before, atol=1.e-5, rtol=0.)
        self.assertEqual(before[-1, 14], 60.)

    def test_lags_restart_at_missing_and_level_boundaries(self):
        a = walk(np.full(80, .4+.3j), 3j)
        a['base'][25] = np.nan
        a['base'][52:, 2] = 1.
        x = decision.features(a)
        self.assertTrue(np.isfinite(x).all())
        for start in (26, 52):
            tail = {k: y[start:] for k, y in a.items()}
            self.assertEqual(x[start, 14], 0.)
            np.testing.assert_allclose(x[start:], decision.features(tail), atol=1.e-5, rtol=0.)

    def test_malformed_observations_and_scores(self):
        for key in ('t', 'x', 'base', 'z', 'v'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                a = walk(np.zeros(6))
                a[key] = a[key][:-1]
                decision.features(a)
        a = walk(np.zeros(6))
        a['t'][2] += .25
        with self.assertRaises(ValueError):
            decision.features(a)
        for scores in (np.ones((6, 1)), np.full((6, 2), np.nan)):
            with self.assertRaises(ValueError):
                decision.request(a['x'], scores, .1)


class DisplayAndRecovery(unittest.TestCase):
    def assert_bounded(self, a, out):
        good = np.isfinite(a['base']).all(1)
        np.testing.assert_array_equal(np.isfinite(out).all(1), good)
        np.testing.assert_array_equal(out[:, 2], a['base'][:, 2])
        first = np.flatnonzero(good)[0]
        np.testing.assert_array_equal(out[first], a['base'][first])
        self.assertTrue(np.all(abs(np.diff(position(out)[good])) <=
                               1.5*np.diff(np.flatnonzero(good))+1.e-8))

    def test_stationary_and_one_spurious_distant_observation(self):
        a = walk(np.zeros(45))
        a['z'][20] = a['peak'][20] = 125-90j
        a['x'][20, 11] = abs(a['z'][20])
        for out in outputs(a):
            np.testing.assert_array_equal(out, a['base'])
        # Even an explicit request for full correction has a bounded first step.
        force = decision.screen(a, np.ones(45))
        self.assertLessEqual(abs(position(force)[20]), .96+1.e-8)
        # Continued fractional smoothing approaches the origin asymptotically.
        self.assertLess(abs(position(force)[-1]), 1.e-4)

    def test_invalid_tick_does_not_advance_votes_or_inflate_the_speed_budget(self):
        b = np.array([0., 0., 1.])
        x = walk([0.])['x'][0]
        simple = decision.Screen()
        robust = recover.Recovery()
        simple.tick(b, 0j, 0j, 0.)
        robust.tick(b, 0j, 0j, x, 0j, .8)
        for bad in (np.nan, -.1, 1.01):
            with self.assertRaises(ValueError):
                simple.tick(b, 0j, 0j, bad)
            with self.assertRaises(ValueError):
                robust.tick(b, 0j, 0j, x, 0j, bad)
        self.assertEqual(len(robust.history), 1)
        b[1] = 50.
        self.assertEqual(simple.tick(b, 0j, 50j, 0.), 1.5j)
        self.assertEqual(robust.tick(b, 0j, 50j, x, 50j, .8), 1.5j)

    def test_integer_diagonal_input_does_not_truncate_fractional_corrections(self):
        a = walk(np.r_[0j, np.full(29, 1+1j)], 8.)
        b = dict(a, base=a['base'].astype(np.int64))
        def evaluate(w):
            return decision.screen(w, np.ones(30)), recover.apply(w, w['peak'], w['power'])
        for expected, actual in zip(evaluate(a), evaluate(b), strict=True):
            self.assert_bounded(b, actual)
            np.testing.assert_allclose(actual, expected, atol=1.e-8, rtol=0.)

    def test_near_medium_and_long_recovery_require_consistent_votes(self):
        for distance, required in ((8., 3), (10., 5), (21., 5), (22., 8), (42., 8)):
            with self.subTest(distance=distance):
                a = walk(np.full(90, .5), distance)
                out = recover.apply(a, a['peak'], a['power'])
                self.assert_bounded(a, out)
                diff = position(out)-position(a['base'])
                np.testing.assert_array_equal(diff[:required-1], 0.)
                self.assertGreater(diff[required-1].real, 0.)
                self.assertAlmostEqual(diff[-1].real, .78*distance, places=5)

    def test_one_sensor_disagreement_and_inconsistent_motion_do_not_recover(self):
        a = walk(np.full(42, 1.+0j), 30.)
        for peak, power in ((a['z']+6j, a['power']), (a['z'], np.full(42, .1))):
            np.testing.assert_array_equal(recover.apply(a, peak, power), a['base'])
        # A fixed point clashes with a 1m/tick inertial trajectory. At most
        # five of the 12 votes agree, fewer than the eight required here.
        a['z'][:] = 100.
        np.testing.assert_array_equal(recover.apply(a, a['z'], a['power']), a['base'])

    def test_voting_window_cannot_reuse_old_votes(self):
        a = walk(np.zeros(35), 25j)
        a['power'][7:20] = 0.
        out = recover.apply(a, a['peak'], a['power'])
        np.testing.assert_array_equal(out[:27], a['base'][:27])
        self.assertGreater(position(out)[27].imag, 0.)

    def test_turn_follows_the_inertial_direction_despite_active_correction(self):
        a = walk(np.r_[0., np.ones(32), -np.ones(15), np.full(14, 1j)], 4j)
        for out in outputs(a):
            self.assert_bounded(a, out)
            step = np.diff(position(out))
            self.assertLess(step[32].real, -.95)
            self.assertGreater(step[47].imag, .95)

    def test_dropout_resets_votes_and_limits_first_valid_fix(self):
        a = walk(np.zeros(34), 25.)
        a['base'][7:10] = np.nan
        out = recover.apply(a, a['peak'], a['power'])
        self.assert_bounded(a, out)
        np.testing.assert_array_equal(out[10:17], a['base'][10:17])
        self.assertGreater(out[17, 0], 0.)
        a['base'][10:, 0] = 60.
        for out in outputs(a):
            self.assert_bounded(a, out)
            self.assertAlmostEqual(out[10, 0], 6.)

    def test_level_change_starts_a_new_vote_and_clears_active_offsets(self):
        a = walk(np.zeros(50), 12j)
        a['base'][15:, 2] = -1.
        a['z'][15:] = a['peak'][15:] = 0j
        a['x'][15:, 11] = 0.
        for out in outputs(a):
            self.assert_bounded(a, out)
            self.assertGreater(out[14, 1], 3.)
            self.assertAlmostEqual(out[14, 1]-out[15, 1], 1.5)
            np.testing.assert_array_equal(out[-1], a['base'][-1])
        b = walk(np.zeros(20), 25.)
        b['base'][7:, 2] = 1.
        recovered = recover.apply(b, b['peak'], b['power'])
        np.testing.assert_array_equal(recovered[:14], b['base'][:14])
        self.assertGreater(recovered[14, 0], 0.)

    def test_prefix_unchanged_by_future_inputs(self):
        a = walk(np.tile([.25, -.5j, .2j, .4], 27), 5+8j)
        a['base'][53:, 2] = 2.
        a['base'][76] = np.nan
        def sample(w):
            return (decision.features(w), *outputs(w))
        expected = sample(a)
        for stop in (1, 7, 53, 62, 77, 97):
            early = sample({k: y[:stop] for k, y in a.items()})
            b = {k: y.copy() for k, y in a.items()}
            b['v'][stop:] *= -1.
            b['base'][stop:] = [93., 55., -3.]
            b['peak'][stop:] = b['z'][stop:] = -10j
            b['x'][stop:] = b['power'][stop:] = 0.
            for left, right, later in zip(expected, early, sample(b), strict=True):
                np.testing.assert_array_equal(left[:stop], right)
                np.testing.assert_array_equal(left[:stop], later[:stop])
