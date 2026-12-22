"""Synthetic survey and query checks. No maps, sensor files or model weights."""
import unittest
from unittest.mock import patch

import numpy as np

from route_transfer import field, train


def walk(n=121, level=1):
    t = np.arange(n)*.5
    pack = np.arange(1, n, 4)
    return dict(
        t=t, v=np.full(n, .75+0j), f=np.full(n, level),
        mark=np.array([[-.5, 0., 0., level], [t[-1], 0., 0., level]]),
        z=np.array([-.75, .75*(n-1)], complex),
        mag=np.column_stack((40.+np.sin(t), -10.+np.cos(t), t)),
        valid=np.ones(n, bool), time=t[pack], source=np.arange(len(pack)) % 2,
        kind=np.arange(len(pack)) % 2, db=np.full(len(pack), -50.),
        age=np.zeros(len(pack)))


def query(w, keys, radio=True):
    return field.profile(w, w['v'], w['f'], keys, radio)


def collect(q, banks):
    return {i: (z[k], ok[k], x[k]) for ids, z, ok, x in field.batches(q, banks)
            for k, i in enumerate(ids)}


class FieldProfile(unittest.TestCase):
    def test_future_cannot_change_prefix_even_across_batch_boundary(self):
        keys, banks = field.build([walk(), walk()])
        w = walk()
        q = query(w, keys)
        a = collect(q, banks)
        cut = 101
        w['mag'][cut:] = 999.
        w['f'][cut:] = 2
        w['v'][cut:] = -2j
        w['db'][w['time'] >= w['t'][cut]] = -110.
        # Remove all labels from the replay input.
        del w['mark'], w['z']
        other = query(w, keys)
        b = collect(other, banks)
        self.assertEqual(set(b), set(range((cut+1)//2)))
        for k in q:
            np.testing.assert_array_equal(q[k][:len(b)], other[k][:len(b)])
        for i in b:
            for x, y in zip(a[i], b[i], strict=True):
                np.testing.assert_array_equal(x, y)

    def test_receiver_mask_and_callback_clock(self):
        w = walk(17)
        keys, banks = field.build([w, walk(17)])
        q = query(w, keys)
        self.assertFalse(q['wifi'][0].any())
        self.assertTrue(q['wifi'][1].any())
        self.assertFalse(q['ble'][:3].any())
        self.assertTrue(q['ble'][3].any())
        q = query(w, keys, False)
        self.assertFalse(q['wifi'].any() or q['ble'].any())
        mag, radio, fresh = field.likelihood(q, banks[1])
        self.assertTrue(mag.any())
        self.assertFalse(radio.any() or fresh.any())

    def test_level_reset_and_distance_limit(self):
        w = walk(35)
        keys, banks = field.build([w, walk(35)])
        w['f'][9:13] = 2
        q = query(w, keys)
        self.assertFalse(set(collect(q, banks)) & {5, 6})
        old, _, use = field.shifts(q, np.array([7, 9]), banks[1])
        np.testing.assert_array_equal(old[0, use[0]], [7])
        np.testing.assert_array_equal(old[1, use[1]], [9, 8, 7])
        w['f'][:] = 1
        w['v'][:] = 1.
        q = query(w, keys)
        old, _, use = field.shifts(q, np.array([15]), banks[1])
        np.testing.assert_array_equal(old[0, use[0]], np.arange(15, 4, -1))
        w['v'][:] = .5j
        q = query(w, keys)
        old, cells, use = field.shifts(q, np.array([15]), banks[1])
        self.assertEqual(use.sum(), 13)
        np.testing.assert_array_equal(cells[0, -1], [0, -8])

    def test_no_evidence_and_bad_clock(self):
        w = walk(17)
        keys, banks = field.build([w])
        w['valid'][:] = False
        rows = collect(query(w, keys, False), banks)
        self.assertEqual(len(rows), 9)
        self.assertFalse(any(ok.any() for _, ok, _ in rows.values()))
        w['t'][3] += .1
        with self.assertRaises(ValueError):
            query(w, keys)


class SurveyGrid(unittest.TestCase):
    def test_pooling_ignores_invalid_measurements(self):
        bank = field.Floor(dict(
            z=np.array([.1j, -.1j, .2j, -3.+0j]),
            mag=np.array([[3., 2.], [5., 6.], [99., 99.], [50., 20.]]),
            ok=np.array([True, True, False, False]),
            wifi=np.array([[1., 0.], [0., 1.], [0., 0.], [0., 0.]]),
            ble=np.zeros((4, 1))))
        self.assertEqual(bank.n, 2)
        np.testing.assert_array_equal(bank.z, [-3., 0.])
        np.testing.assert_array_equal(bank.count, [1, 3])
        np.testing.assert_array_equal(bank.ok, [False, True])
        np.testing.assert_array_equal(bank.mag, [[0., 0.], [4., 4.]])
        np.testing.assert_allclose(bank.radio['wifi'][1], [2**-.5]*2)
        np.testing.assert_array_equal(bank.radio['ble'], 0.)
        idx, weight = bank.lookup((-2, 0))
        self.assertEqual(idx[1], 0)
        np.testing.assert_array_equal(weight, [0., 1.])
        idx, weight = bank.lookup((1, 1))
        self.assertTrue((weight > 0.).all() and (weight < 1.).all())

    def test_shortlist_separation_and_feature_shape(self):
        w = walk()
        keys, banks = field.build([w, walk()])
        q = query(w, keys)
        for _, z, ok, x in field.batches(q, banks):
            self.assertEqual(x.shape, (*z.shape, 31))
            self.assertTrue(np.isfinite(x).all())
            self.assertLessEqual(z.shape[1], 8)
            for positions, mask in zip(z, ok, strict=True):
                v = positions[mask]
                self.assertGreater(len(v), 1)
                distances = abs(v[:, None]-v[None, :])
                np.fill_diagonal(distances, np.inf)
                self.assertGreaterEqual(distances.min(), 3.)

    def test_missing_training_coverage_is_not_interpolated(self):
        w = walk(17)
        w['mark'][-1, 3] = 2
        keys, banks = field.build([w])
        self.assertEqual(set(banks), {2})
        np.testing.assert_array_equal(banks[2].z, w['z'][-1:])
        self.assertFalse(collect(query(w, keys), banks))
        with self.assertRaises(ValueError):
            field.build([])


class TrainingIsolation(unittest.TestCase):
    def test_target_position_only_affects_cost(self):
        keys, banks = field.build([walk(), walk()])
        w = walk()
        a, _ = train.examples(w, keys, banks, 'joint')
        w['z'] += 150j
        b, _ = train.examples(w, keys, banks, 'joint')
        self.assertTrue(a)
        for (x, y, wt), (xx, yy, ww) in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, xx)
            np.testing.assert_array_equal(wt, ww)
            self.assertTrue((y > yy).any())

    def test_worker_rejects_overlap_before_building_a_map(self):
        rows = [walk(), walk()]
        with (patch.object(train.p, 'ready', return_value={}),
              patch.object(train.p, 'train', return_value=rows),
              patch.object(train.split, 'split_indices', return_value=[(0, [0], [0])]),
              patch.object(field, 'build') as build):
            with self.assertRaisesRegex(ValueError, 'Fold leak'):
                train.worker('synthetic')
            build.assert_not_called()
