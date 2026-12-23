"""Synthetic half-second displays. No stored paths, trained models or sensor logs."""
import unittest

import numpy as np

from radius_trail import follow, steady


def frame(z, level):
    return np.column_stack((z.real, z.imag, level))


def xy(screen):
    return screen[:, 0] + 1j*screen[:, 1]


def fixture():
    """Interleave turns, missing support choices, abrupt jumps and floor switches."""
    t = np.arange(48)
    v = np.tile([.8, .8, .8j, -.8j, -.8, -.8, 0., 0.], 6)
    z = 7.5 - 1.25j + np.cumsum(v)
    levels = np.repeat([-2., -1., 0., -2.], 12)
    direct = z.copy()
    direct[4::7] += 30.-40.j
    direct[11:16] -= 4.j
    support = (t % 3 == 1).astype(int)
    pool = np.column_stack((z, z+1.j, np.full(len(z), np.nan+1j*np.nan)))
    return (dict(base=frame(z, levels), v=v), dict(direct=frame(direct, levels)),
            dict(support=support), pool)


def advance(obj, point, step, level=0):
    if isinstance(obj, follow.Follower):
        return obj.update(point, level, step, point)
    return obj.tick(point, level, step)


class TargetTests(unittest.TestCase):
    def test_do_not_mix_distant_corridors(self):
        base, learned = 5.+7.j, 9.+7.j
        self.assertEqual(follow.target(base, learned, base), learned)
        self.assertEqual(follow.target(base, learned, learned+3.001j), learned)
        self.assertAlmostEqual(follow.target(base, learned, learned+3.j), learned+.6j)

    def test_support_only_correction_has_radial_bound(self):
        base = -3.+2.j
        self.assertEqual(follow.target(base, base, base), base)
        self.assertAlmostEqual(follow.target(base, base, base+2.j), base+.86j)
        axis = .6-.8j
        self.assertAlmostEqual(follow.target(base, base, base+90.*axis), base+.43*16.*axis)


class ControllerTests(unittest.TestCase):
    controllers = (follow.Follower, steady.Steady)

    def test_first_sample_anchors_start_and_zero_step_stays_put(self):
        start = 7.5-1.5j
        for limit in (False, True):
            follower = follow.Follower()
            self.assertEqual(follower.update(start, -3, 8.j, -50., limit), start)
        for cls in self.controllers:
            obj = cls()
            self.assertEqual(advance(obj, start, 10.j, -3), start)
            for _ in range(24):
                self.assertEqual(advance(obj, start, 0j, -3), start)

    def test_same_reverse_fix_with_and_without_inertial_uturn(self):
        # Both streams take the same measured step back. Only one IMU really turns.
        for cls in self.controllers:
            for axis in (1., .6+.8j, -1.j):
                with self.subTest(controller=cls.__name__, axis=axis):
                    true, spike = cls(), cls()
                    for x in (0., 1., 2.):
                        before = advance(true, x*axis, axis)
                        self.assertEqual(advance(spike, x*axis, axis), before)
                    backed = advance(true, axis, -axis)
                    rejected = advance(spike, axis, axis)
                    self.assertLess(((backed-before)*axis.conjugate()).real, -.7)
                    self.assertGreater(((rejected-before)*axis.conjugate()).real, 0.)
                    # The spike lasts one frame. Continue along the original direction.
                    for x in range(4, 12):
                        end = advance(spike, x*axis, axis)
                    self.assertLess(abs(end-11.*axis), .15)

    def test_one_frame_stationary_glitch_fades(self):
        for cls in self.controllers:
            obj = cls()
            advance(obj, 0j, 0j)
            trace = [advance(obj, .75j, 0j)]
            trace.extend(advance(obj, 0j, 0j) for _ in range(30))
            self.assertLess(max(map(abs, trace)), .75)
            self.assertLess(abs(trace[-1]), .01)

    def test_floor_crossing_discards_previous_direction(self):
        for cls in self.controllers:
            # Opposite approaches, followed by identical readings after changing floor.
            traces = []
            for direction in (1., -1.):
                obj = cls()
                advance(obj, -direction, 0j, -1)
                at_door = advance(obj, 0j, direction, -1)
                self.assertEqual(at_door, 0j)
                traces.append([advance(obj, x, 1., -2) for x in (-.5, -.7, -.4, .1)])
            self.assertEqual(traces[0][0], -.5)
            self.assertEqual(traces[0], traces[1])

    def test_vector_speed_limit_even_across_floor_change(self):
        for cls in self.controllers:
            obj = cls()
            before = advance(obj, 0j, 0j, 4)
            next_point = advance(obj, 30.+40.j, -35.j, -2)
            self.assertAlmostEqual(next_point-before, .9+1.2j)
            for point in (-500.j, 700.+200.j, -100.-80.j, 0j):
                before, next_point = next_point, advance(obj, point, point, -2)
                self.assertLessEqual(abs(next_point-before), 1.5000001)

    def test_bad_sample_leaves_controller_state_intact(self):
        for cls in self.controllers:
            control, obj = cls(), cls()
            for item in (control, obj):
                advance(item, 1.j, 0j)
                advance(item, 2.j, 1.j)
            for args in [(np.inf, 0j, 1), (1., np.nan, 1), (1., 0j, np.inf)]:
                with self.assertRaises(ValueError):
                    advance(obj, *args)
            self.assertEqual(advance(obj, 3.j, 1.j), advance(control, 3.j, 1.j))
        with self.assertRaises(ValueError):
            follow.Follower().update(0j, 0., 0j, np.nan)
        with self.assertRaises(ValueError):
            steady.emit(np.zeros((2, 3)), np.zeros(1))

    def test_interleaved_instances_match_independent_replay(self):
        a, views, _, _ = fixture()
        left = list(zip(xy(views['direct']), a['v'], a['base'][:, 2], strict=True))
        right = [(30.-p*1.j, -s*1.j, f+2) for p, s, f in reversed(left)]
        for cls in self.controllers:
            alone = []
            for stream in (left, right):
                obj = cls()
                alone.append([advance(obj, *args) for args in stream])
            one, two = cls(), cls()
            for i, (a1, a2) in enumerate(zip(left, right, strict=True)):
                self.assertEqual(advance(one, *a1), alone[0][i])
                self.assertEqual(advance(two, *a2), alone[1][i])


class DisplayReplayTests(unittest.TestCase):
    def test_limit_path_and_raw_excess_are_distinct(self):
        z = np.array([0j, 1.5j, 1.5j+3., 1.5j+3., 1.5j])
        base = frame(np.zeros_like(z), np.zeros(len(z)))
        direct = frame(z, base[:, 2])
        out, count = follow.emit(dict(base=base, v=np.zeros_like(z)), dict(direct=direct),
                                 dict(support=np.zeros(len(z), int)), z[:, None])
        self.assertEqual(count, 2)
        np.testing.assert_allclose(xy(out['limit']), [0j, 1.5j, 1.5+1.5j, 3.+1.5j, 1.5+1.5j])

    def test_future_edits_cannot_revise_already_displayed_positions(self):
        a, views, rank, pool = fixture()
        ref, _ = follow.emit(a, views, rank, pool)
        filtered = {key: steady.emit(s, a['v']) for key, s in ref.items()}
        for cut in (1, 11, 12, 25, 47):
            changed, proposals, indices, candidates = fixture()
            changed['base'][cut:] += [100., 3., 4.]
            changed['v'][cut:] *= -2.j
            proposals['direct'][cut:, :2] += [-40., 25.]
            indices['support'][cut:] = 1-indices['support'][cut:]
            candidates[cut:, :2] -= 80.j
            altered, _ = follow.emit(changed, proposals, indices, candidates)
            for key in ref:
                np.testing.assert_array_equal(altered[key][:cut], ref[key][:cut])
                next_screen = steady.emit(altered[key], changed['v'])
                np.testing.assert_array_equal(next_screen[:cut], filtered[key][:cut])

    def test_support_choice_only_affects_combined_follower(self):
        a, views, ranks, pool = fixture()
        ref, _ = follow.emit(a, views, ranks, pool)
        alt, _ = follow.emit(a, views, dict(support=np.zeros(len(pool), int)), pool)
        self.assertFalse(np.array_equal(ref['combined'], alt['combined']))
        for name in ('motion', 'limit'):
            np.testing.assert_array_equal(ref[name], alt[name])
        np.testing.assert_array_equal(alt['motion'], alt['combined'])

    def test_output_arrays_are_separate_and_retain_floor_and_start(self):
        a, views, ranks, pool = fixture()
        before = a['base'].copy()
        out, _ = follow.emit(a, views, ranks, pool)
        self.assertEqual(set(out), {'motion', 'limit', 'combined'})
        for name, values in out.items():
            filtered = steady.emit(values, a['v'])
            self.assertFalse(np.shares_memory(filtered, values))
            self.assertFalse(np.shares_memory(values, a['base']))
            for other in set(out)-{name}:
                self.assertFalse(np.shares_memory(values, out[other]))
            for screen in (values, filtered):
                np.testing.assert_array_equal(screen[:, 2], before[:, 2])
                np.testing.assert_array_equal(screen[0], before[0])
                self.assertTrue(np.isfinite(screen).all())
                self.assertLessEqual(np.max(abs(np.diff(xy(screen)))), 1.5000001)
        np.testing.assert_array_equal(a['base'], before)


if __name__ == '__main__':
    unittest.main()
