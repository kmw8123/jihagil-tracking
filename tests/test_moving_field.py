"""Synthetic moving-grid tests. No survey, cached model or recorded walk is read."""
import unittest

import numpy as np

from moving_grid import field, generate


def grid_at(z, levels=(0,)):
    centres = [[level, q.real, q.imag] for level in levels for q in z]
    return field.Grid(centres, np.full(len(centres), 1. / len(centres)))


class SpatialMemory(unittest.TestCase):
    def test_stationary_single_bad_observation_and_recovery(self):
        grid = grid_at([0j, 30j])
        p = np.tile([1., 0.], (85, 1))
        p[42] = [0., 1.]
        base = np.zeros((len(p), 3))
        for plain in (True, False):
            result = field.replay(grid, p, base, np.zeros(len(p), complex),
                                  np.zeros(len(p), bool), plain)
            np.testing.assert_allclose(result['z'], 0j, atol=1.e-6)
            self.assertTrue(np.isfinite(result['x']).all())
            self.assertEqual(result['x'][42, 7], 0.)
            self.assertGreater(result['x'][43, 7], .99)

    def test_motion_of_one_observation_with_turn_and_return(self):
        # No new evidence. Only transport can move the peak to the expected cell.
        step = field.CELL / 3
        forward = [step]*9 + [1j*step]*9 + [(-1+1j)*step]*9
        v = np.array([0j] + forward + [-s for s in reversed(forward)])
        expected = np.cumsum(v)
        grid = grid_at(np.unique(expected[::3]))
        seed = (grid.z == 0).astype(float)
        tracker = field.Memory(grid, plain=True)
        initial = tracker.index()
        for i, move in enumerate(v):
            w = tracker.tick(seed if not i else seed*0., move, False)
            if i % 3 == 0:
                self.assertGreater(w.max(), w.min())
                self.assertAlmostEqual(grid.z[w.argmax()], expected[i], places=7)
        np.testing.assert_array_equal(tracker.index(), initial)
        self.assertAlmostEqual(tracker.u, 0j)

    def test_floor_kernels_and_output_are_separate(self):
        grid = grid_at([0j, 20+0j], (-3, 4))
        evidence = grid.encode_block(np.eye(4))
        np.testing.assert_array_equal(evidence[0, grid.f == 4], 0.)
        np.testing.assert_array_equal((grid.readout @ evidence[0])[grid.f == 4], 0.)
        memory = field.Memory(grid)
        self.assertEqual(np.unique(memory.index()).size, memory.index().size)
        both = .85*evidence[0] + .15*evidence[3]
        w = memory.tick(both, 0j, False)
        for level, reference, agree in [(-3, 0j, 1.), (4, 20+0j, 0.)]:
            z, strongest, stats = field.decode(grid, w, both, level, 8j)
            self.assertEqual(strongest, -3)
            self.assertAlmostEqual(z, reference, places=5)
            self.assertEqual(stats[6], agree)
        z, strongest, stats = field.decode(grid, w, both, 77, 8j)
        self.assertEqual((z, strongest), (8j, -3))
        np.testing.assert_array_equal(stats, np.zeros(14))

    def test_all_drift_tracks_wrap_both_axes_and_retrace(self):
        grid = grid_at([0j, 5+2.5j], (-1, 2))
        memory = field.Memory(grid)
        empty = np.zeros_like(grid.z.real)
        initial = memory.index()
        # Traverse more than a full ring on each axis, then undo every step.
        for step in (1-1j, -1+1j):
            for _ in range(field.SIDE * 4):
                memory.tick(empty, step, False)
            ix = memory.index()
            self.assertEqual(np.unique(ix).size, ix.size)
            for row, rate in zip(ix, field.DRIFT, strict=True):
                d = memory.u*rate / field.CELL
                np.testing.assert_array_equal((row // field.SIDE) % field.SIDE,
                                              (grid.x - round(d.real)) % field.SIDE)
                np.testing.assert_array_equal(row % field.SIDE,
                                              (grid.y - round(d.imag)) % field.SIDE)
        self.assertEqual(memory.u, 0j)
        np.testing.assert_array_equal(memory.index(), initial)

    def test_expired_cell_cannot_reappear_after_wrap(self):
        grid = grid_at([0j])
        memory = field.Memory(grid, plain=True)
        seed = (grid.z == 0).astype(float)
        memory.tick(seed, 0j, False)
        for _ in range(field.SIDE * 2):
            weights = memory.tick(seed*0, field.CELL / 2, False)
        self.assertEqual(memory.u, field.CELL*field.SIDE)
        np.testing.assert_array_equal(weights, np.ones_like(weights))

    def test_age_is_time_since_the_last_visit_to_a_cell(self):
        grid = grid_at([0j])
        seed = (grid.z == 0).astype(float)
        for delay in (field.AGE, field.AGE+1):
            memory = field.Memory(grid, plain=True)
            memory.tick(seed, 0j, False)
            memory.tick(seed*0, 1.5, False)
            memory.tick(seed*0, 1.5, False)
            # Displacement 4.5 m puts the original key outside the 3x3 survey.
            memory.tick(seed*0, 1.5, False)
            for _ in range(delay-2):
                memory.tick(seed*0, 0j, False)
            weights = memory.tick(seed*0, -1.5, False)
            self.assertEqual(weights.max() > weights.min(), delay == field.AGE)

    def test_bad_tick_rejected_before_state_change_and_motion_capped(self):
        grid = grid_at([0j, 5j])
        memory = field.Memory(grid)
        e = grid.encode_block(np.array([[0., 1.]]))[0]
        memory.tick(e, 0j, False)
        before = memory.total.copy(), memory.last.copy(), memory.elapsed
        for bad, step in ((e, np.nan), (e, np.inf*1j), (-e, 1j),
                          (e[:-1], 1j), (np.full_like(e, np.nan), 1j)):
            with self.assertRaises(ValueError):
                memory.tick(bad, step, True)
        self.assertEqual((memory.j, memory.u, memory.elapsed), (1, 0j, before[2]))
        np.testing.assert_array_equal(memory.total, before[0])
        np.testing.assert_array_equal(memory.last, before[1])
        memory.tick(e, 3+4j, True)
        self.assertAlmostEqual(memory.u, .9+1.2j)

    def test_last_observation_is_decayed_once_even_when_stationary(self):
        grid = grid_at([0j, 20j])
        first, next_ = grid.encode_block(np.eye(2))
        for fresh in (False, True):
            memory = field.Memory(grid)
            memory.tick(first, 0j, False)
            memory.tick(next_, 0j, fresh)
            expected = (np.log1p(40*first*grid.scale)*np.exp(-.5/17.)
                        + (.025+.085*fresh)*np.log1p(40*next_*grid.scale))
            for row in memory.index():
                np.testing.assert_allclose(memory.total[row], expected, atol=1.e-6)

    def test_invalid_site_posterior_and_clock_lengths(self):
        with self.assertRaisesRegex(ValueError, 'ring'):
            grid_at([0j, complex(field.CELL * field.SIDE)])
        grid = grid_at([0j, 10j])
        for p in ([[.4, .7]], [[1.1, -.1]], [[np.nan, 1.]], [[1.]]):
            with self.assertRaises(ValueError):
                grid.encode_block(np.array(p))
        args = [np.eye(2), np.zeros((2, 3)), np.zeros(2, complex), np.zeros(2, bool)]
        for i in range(len(args)):
            short = list(args)
            short[i] = args[i][:1]
            with self.assertRaises(ValueError):
                field.replay(grid, *short)
        with self.assertRaises(ValueError):
            field.replay(grid, *args[:-1], np.zeros(2))


class CausalReplay(unittest.TestCase):
    @staticmethod
    def demo(n):
        t = .5*np.arange(1, n+1)
        w = dict(t=t, valid=np.ones(n, bool), mag=np.tile([42., -9., 26.], (n, 1)),
                 time=np.array([0., .45, .48, .51, 1.5, 2., 2.5, 200.]),
                 age=np.array([0., 0., 1., 0., 5.1, 0., 5., 0.]),
                 db=np.array([-60., -65., -60., -61., -60., -104., -70., -50.]),
                 source=np.arange(8) % 2, kind=np.arange(8) % 2,
                 mark=None, POSI=None, z=None)
        a = dict(t=t, v=np.full(n, .37+.2j), base=np.zeros((n, 3)))
        return w, a

    def test_sensor_whitelist_and_packet_clock(self):
        w, a = self.demo(16)
        for mode in ('phone', 'research'):
            inputs = generate.inputs(w, mode)
            wanted = {'t', 'mag', 'valid'}
            if mode == 'research':
                wanted.update(('time', 'age', 'db', 'kind', 'source'))
            self.assertEqual(set(inputs), wanted)
            keys = [np.array([0]), np.array([1])]
            x = generate.learn.features(inputs, a['v'], a['base'][:, 2], keys, mode)
            net = dict(A=np.zeros((x.shape[1], 1)), b=np.ones(1),
                       B=np.eye(1), c=np.zeros(1), C=np.zeros((1, 2)), d=np.zeros(2))
            p, fresh = generate.observations(inputs, a, net, mode, keys)
            np.testing.assert_allclose(p, .5)
            np.testing.assert_array_equal(np.flatnonzero(fresh),
                                          [0, 1, 4] if mode == 'research' else [])

    def test_neural_evidence_and_field_use_no_later_sensors(self):
        n, stop = 72, 35
        grid = grid_at([0j, 12+9j], (0, 1))
        keys = [np.array([0]), np.array([1])]
        rng = np.random.default_rng(510)
        for mode in ('phone', 'research'):
            w, a = self.demo(n)
            x = generate.learn.features(w, a['v'], a['base'][:, 2], keys, mode)
            net = dict(A=rng.normal(0, .15, (x.shape[1], 8)), b=np.ones(8),
                       B=np.eye(8), c=np.zeros(8), C=rng.normal(0, .4, (8, 4)), d=np.zeros(4))
            def infer():
                return generate.encode(w, a, net, grid, mode, keys, validation=True)
            first = infer()
            w['mag'][stop:] *= -1.
            w['valid'][stop::3] = False
            w['time'][-1] = w['t'][stop]
            a['v'][stop:] *= 1j
            a['base'][stop:, 2] = 1.
            changed = infer()
            for key in ('z', 'f', 'x', 'plain_z', 'plain_f', 'plain_x'):
                np.testing.assert_array_equal(first[key][:stop], changed[key][:stop])
            self.assertFalse(np.allclose(first['x'][stop:], changed['x'][stop:]))

    def test_prefix_at_block_boundary_and_changed_future(self):
        n = 207
        grid = grid_at([0j, 25+10j], (0, 1))
        rng = np.random.default_rng(29)
        p = rng.dirichlet(np.ones(grid.channels), n)
        base = np.zeros((n, 3))
        base[95:, 2] = 1.
        v = rng.normal(0., .45, n)+1j*rng.normal(0., .5, n)
        fresh = np.arange(n) % 7 == 0
        args = (p, base, v, fresh)
        for plain in (True, False):
            reference = field.replay(grid, *args, plain)
            for stop in (1, 95, 191, 192, 193):
                prefix = field.replay(grid, *(x[:stop] for x in args), plain)
                changed = tuple(x.copy() for x in args)
                changed[0][stop:] = [0., 1., 0., 0.]
                changed[1][stop:, 2] = 0.
                changed[2][stop:] *= -1.
                changed[3][stop:] ^= True
                alternate = field.replay(grid, *changed, plain)
                for key, series in reference.items():
                    np.testing.assert_allclose(series[:stop], prefix[key], atol=1.e-7, rtol=0.)
                    np.testing.assert_array_equal(series[:stop], alternate[key][:stop])
