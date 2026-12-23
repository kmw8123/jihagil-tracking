"""Synthetic walks only. No survey files, fitted graphs or measured tracks."""
import unittest

import numpy as np

from walk_graph import learn
from walk_graph.filter import Map, replay


def survey(path, level=0):
    """One synthetic marked walking session, with a mark after every step."""
    z = np.asarray(path, complex)
    floor = np.broadcast_to(level, z.shape)
    clock = np.arange(len(z)) * .5
    return dict(t=clock[1:], mark=np.c_[clock, z.real, z.imag, floor], z=z,
                f=floor[1:].astype(float), v=np.diff(z))


def corridors():
    x = np.arange(8) * 1.5
    rows = [survey(np.r_[0., x]+1j*y, f) for f in (0, 1) for y in (0., 1.5)]
    return learn.fit(rows)[0]


def building(data=None):
    if data is None:
        data = corridors()
    return Map(data, dict(points=data['points'].copy(), centres=data['points'].copy()))


def packet(n=12):
    points = corridors()['points']
    p = np.zeros((n, len(points)))
    p[:, 0] = 1.
    return p, np.zeros((n, 3)), np.zeros(n, complex), np.zeros(n, bool)


class Training(unittest.TestCase):
    def test_seen_and_edge_counts_are_per_walk_not_per_tick(self):
        repeated = survey([0., 0., 0., 1.5, 1.5, 0., 1.5, 0.])
        reverse = survey([1.5, 1.5, 0.])
        hold = survey([1.5] * 17)
        net, n = learn.fit([repeated, reverse, hold])
        self.assertEqual(n, 7+2+16)
        np.testing.assert_array_equal(net['seen'], [2, 3])
        np.testing.assert_array_equal(net['links'], [[0, 1]])
        np.testing.assert_array_equal(net['count'], [2])

    def test_no_link_across_session_floor_gap_or_unrounded_jump(self):
        a = survey([0., 0., 1.5, 1.5, 3.], [0, 0, 0, 1, 1])
        b = survey([4.5, 4.5, 6., 6., 7.5], 1)
        b['f'][1] = np.nan
        c = survey([0., 0., 2.1], 2)
        net, n = learn.fit([a, b, c])
        self.assertEqual(n, 9)
        edges = net['points'][net['links']]
        np.testing.assert_array_equal(edges, [[[0, 0., 0.], [0, 1.5, 0.]],
                                               [[1, 1.5, 0.], [1, 3., 0.]],
                                               [[1, 6., 0.], [1, 7.5, 0.]]])

    def test_rejects_training_clock_skips_and_nonfinite_marks(self):
        for key, value in [('t', 1.7), ('z', np.nan)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = survey([0., 0., 1.5, 3.])
                bad[key][-1] = value
                learn.fit([bad])

    def test_rejects_nonfinite_displacement_even_on_marked_tick(self):
        bad = survey([0., 0., 1.5, 3.])
        bad['v'][1] = np.nan
        with self.assertRaises(ValueError):
            learn.fit([bad])

    def test_rejects_nonfinite_final_mark_time(self):
        bad = survey([0., 0., 1.5, 3.])
        bad['mark'][-1, 0] = np.nan
        with self.assertRaises(ValueError):
            learn.fit([bad])


class CorridorFilter(unittest.TestCase):
    def setUp(self):
        self.b = building()

    def test_rejects_nonfinite_edge_count(self):
        data = corridors()
        data['count'] = data['count'].astype(float)
        data['count'][0] = np.nan
        with self.assertRaises(ValueError):
            building(data)

    def test_rejects_negative_edge_index_even_if_it_wraps_to_same_floor(self):
        data = corridors()
        data['links'][-1, 1] = -2
        with self.assertRaises(ValueError):
            building(data)

    def test_parallel_corridors_observed_edge_gets_more_mass(self):
        layer = self.b.layers[0]
        src = (layer.z == 0).astype(float)
        near = layer.advance(src, 1.5, False)
        graph = layer.advance(src, 1.5, True)
        across = layer.z.imag > 0
        self.assertGreater(graph[across].sum(), 0.)
        self.assertLess(graph[across].sum(), near[across].sum())
        self.assertGreater(graph[layer.z == 1.5].sum(), near[layer.z == 1.5].sum())
        for q in (near, graph):
            self.assertAlmostEqual(q.sum(), 1.)
            self.assertEqual(layer.z[q.argmax()], 1.5)
            self.assertFalse(q[abs(layer.z) > 3.5].any())
        reverse = layer.advance((layer.z == 3).astype(float), -1.5, True)
        self.assertEqual(layer.z[reverse.argmax()], 1.5)

    def test_only_graph_depends_on_training_edges(self):
        data = corridors()
        data.update(links=data['links'][:0], count=data['count'][:0])
        stripped = building(data)
        p, base, v, fresh = packet(20)
        v[1:] = .75
        original, _ = replay(self.b, p, base, v, fresh)
        empty, _ = replay(stripped, p, base, v, fresh)
        for key in ('near', 'raw_near'):
            np.testing.assert_allclose(original[key], empty[key])
        self.assertGreater(abs(original['raw_graph']-empty['raw_graph']).max(), 1.e-4)

    def test_neural_evidence_and_edges_cannot_jump_floors(self):
        p, *_ = packet(1)
        ev = self.b.encode(p)[0]
        self.assertEqual(ev[self.b.layers[0].ids].max(), 1.)
        self.assertFalse(ev[self.b.layers[1].ids].any())
        data = corridors()
        data['links'][0, 1] = self.b.layers[1].ids[0]
        with self.assertRaises(ValueError):
            building(data)

    def test_rejects_invalid_probability_motion_and_partial_position(self):
        for slot, index, bad in [(0, (0, 0), np.nan), (0, (0, 0), .8),
                                 (0, (0, 1), -.01), (1, (2, 2), np.nan),
                                 (1, (3, 0), np.inf), (2, 4, complex(0, np.nan))]:
            with self.subTest(slot=slot, index=index), self.assertRaises(ValueError):
                values = packet()
                values[slot][index] = bad
                replay(self.b, *values)

    def test_unknown_missing_and_changed_floor_flush_posterior(self):
        for floor in (np.nan, 99, 1):
            with self.subTest(floor=floor):
                p, base, v, fresh = packet()
                v[:] = .8j
                if np.isnan(floor):
                    base[5] = np.nan
                else:
                    base[5, 2] = floor
                full, stats = replay(self.b, p, base, v, fresh)
                tail, new_stats = replay(self.b, p[6:], base[6:], v[6:], fresh[6:])
                for key in ('graph', 'near'):
                    raw = full['raw_'+key]
                    np.testing.assert_allclose(raw[6:], tail['raw_'+key])
                    np.testing.assert_allclose(stats[key][6:], new_stats[key])
                    if floor != 1:
                        np.testing.assert_array_equal(raw[5], base[5])
                        self.assertFalse(stats[key][5].any())
                    np.testing.assert_array_equal(full[key][:, 2], base[:, 2])

    def test_causal_prefix_across_encoding_blocks(self):
        p, base, v, fresh = packet(206)
        v[:] = .35+.1j
        fresh[::4] = True
        cut = 183
        prefix = replay(self.b, p[:cut], base[:cut], v[:cut], fresh[:cut])
        p[cut:] = p[cut:, ::-1].copy()
        base[cut:] = [30., -30., 1.]
        v[cut:] = -2j
        fresh[cut:] = ~fresh[cut:]
        future = replay(self.b, p, base, v, fresh)
        for expected, actual in zip(prefix, future):
            for key in expected:
                np.testing.assert_allclose(actual[key][:cut], expected[key], atol=1.e-12, rtol=0.)

    def test_screen_speed_cap_across_floor_change_gap_and_integer_base(self):
        for missing in (True, False):
            with self.subTest(missing=missing):
                p, base, v, fresh = packet()
                base[1:] = [65, 45, 0]
                base[6:] = [-65, -45, 1]
                if missing:
                    base[3:5] = np.nan
                else:
                    base = base.astype(int)
                frozen = base.copy()
                curves, _ = replay(self.b, p, base, v, fresh)
                np.testing.assert_array_equal(base, frozen)
                for key in ('near', 'graph'):
                    result = curves[key]
                    np.testing.assert_array_equal(result[0], base[0])
                    np.testing.assert_array_equal(np.isnan(result), np.isnan(base))
                    keep = np.flatnonzero(np.isfinite(base[:, 2]))
                    jump = np.linalg.norm(np.diff(result[keep, :2], axis=0), axis=1)
                    self.assertTrue((jump <= 1.5*np.diff(keep)+1.e-10).all())
                    self.assertAlmostEqual(jump[0], 1.5)


if __name__ == '__main__':
    unittest.main()
