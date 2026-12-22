"""Offline behavioral checks. All packets, trajectories and training labels are synthetic."""
import unittest
from unittest.mock import patch

import numpy as np

from . import extract, features, stress, train, validate


def packets(rows):
    """(receipt time, slot, kind, RSS) with no auxiliary clock."""
    a = np.array([(t, 0., db, i, k) for t, i, k, db in rows], float).reshape(-1, 5)
    return extract.compress(a, np.empty((0, 5)))


class Extraction(unittest.TestCase):
    def test_memory_only_slots_are_locked_after_training(self):
        # Same text is two independent slots across radio types. Names are not keys.
        train_blob = (b'WIFI;3;0;name;alpha;2412;-51;\r\n'
                      b'BLE4;2;0;alpha;-60;\n'
                      b'WIFI;2;0;renamed;alpha;-70;\n'
                      b'WIFI;1;0;name;beta;2412;-66;\n')
        index = {}
        raw, seen = extract.packets(train_blob, index, True)
        self.assertEqual(seen, [3, 1])
        self.assertEqual(len(index), 3)
        np.testing.assert_array_equal(raw[:, 0], [1, 2, 2, 3])
        np.testing.assert_array_equal(raw[:, 3], [2, 1, 0, 0])
        fixed = index.copy()
        obs = (b'WIFI;3;0;name;new;2412;-20\n'
               b'BLE4;4;0;beta;-21\n'
               b'BLE4;5;0;alpha;-42\n'
               b'WIFI;6;0;x;beta;5000;-65\n')
        raw, seen = extract.packets(obs, index, False)
        self.assertEqual(index, fixed)
        self.assertEqual(seen, [2, 2])
        np.testing.assert_array_equal(raw[:, 3:], [[1, 1], [2, 0]])
        a = extract.compress(raw, np.empty((0, 5)))
        self.assertEqual(set(a), {'time', 'age', 'source', 'kind', 'db'})
        self.assertTrue(all(v.dtype.kind in 'fi' for v in a.values()))

    def test_invalid_packets_never_create_training_slots(self):
        bad = (b'WIFI;1;2;name;-55\nWIFI;1;0;x;-50;\n'
               b'WIFI;1;0;x;;2412;-22\nWIFI;no;1;x;s;2412;-30\n'
               b'WIFI;nan;2;x;s;2412;-22\nWIFI;2;inf;x;s;2412;-22\n'
               b'BLE4;1;0;b;nan\nBLE4;1;0;b;0\nBLE4;1;0;b;-115\n'
               b'BLE4;1;0;b\nBLE4;1;0;;-65\nUNKNOWN;1;0;b;-55\n')
        index = {}
        raw, seen = extract.packets(bad, index, True)
        self.assertEqual((raw.shape, seen, index), ((0, 5), [0, 0], {}))
        a = extract.compress(raw, np.empty((0, 5)))
        self.assertTrue(all(v.shape == (0,) for v in a.values()))

    def test_wifi_age_from_last_received_clock(self):
        raw = np.array([[2, 90, -45, 0, 0], [2, 89.99, -50, 1, 0],
                        [2, 12, -55, 2, 1], [4, 90, -50, 3, 0]], float)
        mag = np.array([[1.5, 100.], [2.01, 102.]])
        a = extract.compress(raw, mag)
        np.testing.assert_array_equal(a['age'], [10., 0., 0.])
        np.testing.assert_array_equal(a['source'], [0, 2, 3])
        before = extract.compress(raw[:3], mag[:1])
        for key in a:
            np.testing.assert_array_equal(a[key][:2], before[key])

    def test_scope_guard_precedes_io(self):
        for job in [('2025', 'test', 0), ('2025', 'validation', 2),
                    ('2020', 'train', -1), ('2020', 'train', False), ('1999', 'train', 0)]:
            with self.assertRaises(ValueError):
                extract.file(job)
        with self.assertRaises(ValueError):
            extract.file(('2020', 'train', 0), '../')
        with patch.object(extract, 'OUT', extract.ROOT):
            with self.assertRaises(ValueError):
                extract.file(('2020', 'train', 0))
        for fn in (validate.step, stress.one):
            with self.assertRaises(ValueError):
                fn(('2020', 'test', 0))


class Observations(unittest.TestCase):
    def test_dictionary_counts_records_not_retries(self):
        common = [(1, 1, 0, -52), (1, 3, 0, -52), (1, 2, 1, -35),
                  (1, 4, 0, -100), (1, 5, 0, -60)]
        retry = [(1, 0, 0, -1)] * 30 + [(1, 5, 0, -60)] * 30
        data = [packets(common + retry), packets(common + retry), packets(common)]
        np.testing.assert_array_equal(features.dictionary(data), [1, 3, 5, 2])
        self.assertEqual(features.dictionary([]).size, 0)
        self.assertEqual(features.dictionary([packets([])]).size, 0)

    def test_capacity_is_per_radio_and_energy_is_age_weighted(self):
        a = packets([(1, i, int(i >= 194), -45) for i in range(326)])
        a['age'][0] = 9.
        a['db'][325] = -30.
        keys = features.dictionary([a, a, a])
        np.testing.assert_array_equal(keys, np.r_[1:193, 325, 194:321])

    def test_callbacks_are_right_closed_and_unknown_slots_ignored(self):
        a = packets([(0., 9, 0, -1), (.1, 2, 1, -55), (.1, 2, 1, -40),
                     (.2, 1, 0, -2), (.2, 4, 0, -2), (.2, 10, 0, -2),
                     (.5, 9, 0, -50), (.500001, 2, 1, -35), (1.001, 9, 0, -1)])
        a['age'][6] = 5.
        keys = np.array([9, 2])
        out = features.events(a, [.5, 1.], keys)
        np.testing.assert_allclose(out, [[54. * np.exp(-1.), 64.], [0., 69.]], atol=1.e-5)
        self.assertEqual(features.events(a, [.5], np.array([], int)).shape, (1, 0))

    def test_context_decay_average_expiry_and_prefix(self):
        x = np.zeros((25, 2), np.float32)
        x[0] = [50., 42.]
        x[12] = [7., 7.]
        r, ready = features.context(x)
        np.testing.assert_allclose(r[:6, :2], x[0] * np.exp(-np.arange(6)[:, None]/12.))
        np.testing.assert_allclose(r[5, 2:], r[:6, :2].mean(0), atol=1.e-5)
        np.testing.assert_allclose(r[17, 2:], r[2:18, :2].mean(0), atol=1.e-5)
        np.testing.assert_array_equal(np.flatnonzero(ready), [0, 1, 2, 3, 4, 5, 12])
        self.assertGreater(r[6, 2], 0.)
        for n in (1, 6, 12, 20):
            sx, ok = features.context(x[:n])
            np.testing.assert_array_equal(sx, r[:n])
            np.testing.assert_array_equal(ok, ready[:n])

    def test_invalid_clock_and_missing_signal(self):
        a = packets([(.3, 1, 0, -40)])
        for bad in ([], [np.inf], [.5, .5], [.5, 1.1]):
            with self.assertRaises(ValueError):
                features.events(a, bad, np.array([1]))
        for bad in (np.ones(3), np.array([[-1.]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                features.context(bad)
        with self.assertRaises(ValueError):
            features.events(a, [.5], np.array([-1]))
        empty, ready = features.context(np.empty((3, 0)))
        self.assertEqual(empty.shape, (3, 0))
        self.assertFalse(ready.any())


class ForestAndFallback(unittest.TestCase):
    def test_mobile_uses_only_motion_summaries_and_radio(self):
        x = np.arange(60.).reshape(3, 20)
        r = np.arange(12.).reshape(3, 4)
        z = train.causal(x, np.array([1+0j, 0+1j, 1+0j]), 'combined')
        mobile = train.mix(z, r, 'mobile')
        np.testing.assert_array_equal(mobile[:, :4], r)
        np.testing.assert_allclose(mobile[-1, 4:], [1, 1, np.sqrt(2), 2,
                                                   2, 1, np.sqrt(5), 3,
                                                   2, 1, np.sqrt(5), 3])
        z[:, :-12] = -1234.
        np.testing.assert_array_equal(train.mix(z, r, 'mobile'), mobile)
        np.testing.assert_array_equal(train.mix(z, r, 'full'), np.c_[r, z])
        with self.assertRaises(ValueError):
            train.mix(z, r, 'unknown')

    def test_supported_cells_keep_original_indices(self):
        # Fit real models entirely in memory. Only cells 1 and 3 have eligible packets.
        y = np.repeat([0, 1, 2, 3, 4], 16)
        ready = (y == 1) | (y == 3)
        x = np.zeros((len(y), 14))
        x[:, 0] = ~ready
        r = np.c_[y, y, y, y].astype(float)
        frozen = {}
        def capture(name, **weights):
            frozen[name] = weights
        with patch.object(train, 'prepare', return_value=(x, r, np.ones(len(y)), y, ready)), \
             patch.object(train, 'fitted') as fitted, patch.object(train, 'checksum', return_value=None), \
             patch.object(train.np, 'savez_compressed', side_effect=capture), patch('builtins.print'):
            from unittest.mock import Mock
            paths = {k: Mock() for k in train.VARIANTS}
            for f in paths.values():
                f.exists.return_value = False
            fitted.side_effect = lambda yr, variant: paths[variant]
            train.fit('2020')
        for variant in train.VARIANTS:
            model = frozen[paths[variant]]
            mixed = train.mix(x, r, variant)
            self.assertEqual(int(model['keep'].sum()), 4)
            out = train.infer(model, mixed[:, model['keep']])
            self.assertEqual(out.shape, (len(y), 5))
            np.testing.assert_array_equal(out[:, [0, 2, 4]], 0.)
            np.testing.assert_array_equal(out[ready].argmax(1), y[ready])
            np.testing.assert_allclose(out.sum(1), 1.)

    def test_alternatives_use_unchanged_prior_without_two_sources(self):
        p = np.array([[.4, .6], [.8, .2]])
        a = np.array([[1., 0.], [1., 0.]])
        b = np.array([[0., 1.], [0., 1.]])
        use = np.array([True, False])
        result = validate.alternatives(p, dict(mobile=a, full=b), use)
        self.assertEqual(set(result), {'prior', 'mobile', 'full', 'half_mobile', 'half_full', 'all'})
        for item in result.values():
            np.testing.assert_array_equal(item[1], p[1])
            np.testing.assert_allclose(item.sum(1), 1.)
        np.testing.assert_allclose(result['all'][0], (p[0]+a[0]+b[0])/3.)
        np.testing.assert_allclose(result['half_full'][0], [.2, .8])
        np.testing.assert_array_equal(result['mobile'][0], a[0])
        with self.assertRaises(ValueError):
            validate.combine(p, a[:1], use, .5)
        with self.assertRaises(ValueError):
            validate.combine(p, b, use[:1], .5)

    def test_combined_observations_do_not_backfill_a_late_source(self):
        t = np.arange(1, 11)*.5
        packets_at = packets([(.2, 2, 1, -40), (.3, 99, 1, -25),
                              (1.01, 3, 0, -40), (3.49, 2, 1, -42)])
        keys = np.array([2, 3])
        grid = np.zeros((2, 3))
        weights = {k: (k, grid) for k in ('prior', 'mobile', 'full')}
        def emission(model, obs):
            xx, ok = obs
            probability = np.tile([.3, .7] if model[0] == 'prior' else [.9, .1], (len(xx), 1))
            probability[~ok] = 0.
            return model[1], probability
        def signal(job, times):
            return {'combined': (np.ones((len(times), 4)), np.ones(len(times), bool))}
        def replay(times):
            d = dict(t=times, v=np.ones(len(times)))
            _, p, r, ready, new = validate.probabilities(('2020', 'validation', 0), d)
            return r, ready, validate.alternatives(p, new, ready)['half_full']
        with patch.object(validate, 'assets', return_value=(weights, keys)), \
             patch.object(validate, 'load', return_value=packets_at), patch.object(validate, 'file'), \
             patch.object(validate, 'observations', side_effect=signal), \
             patch.object(validate, 'likelihood', side_effect=emission):
            x, ready, pred = replay(t)
            np.testing.assert_array_equal(np.flatnonzero(ready), [2, 3, 4, 5, 6, 7])
            np.testing.assert_allclose(pred[0], [.3, .7])
            np.testing.assert_allclose(pred[2], [.6, .4])
            np.testing.assert_allclose(pred[-1], [.3, .7])
            for n in (1, 2, 6, 9):
                for a, b in zip(replay(t[:n]), (x, ready, pred), strict=True):
                    np.testing.assert_array_equal(a, b[:n])


class Stress(unittest.TestCase):
    def test_filter_by_radio_type_even_at_same_time(self):
        a = packets([(1, 0, 0, -45), (1, 1, 1, -45), (2, 2, 1, -40), (2, 3, 0, -42)])
        observed = dict(WIFI=np.array([[1.]]), BLE4=np.array([[2.]]))
        np.testing.assert_array_equal(stress.restrict(a, observed, 'cycle')['source'], [0, 2])
        self.assertEqual(len(stress.restrict(a, observed, 'unknown')['source']), 0)
        with self.assertRaises(ValueError):
            stress.restrict(a, observed, 'typo')

    def test_schedules_apply_before_features(self):
        t = np.array([1., 1., 5., 30., 31., 60., 61.])
        aux = {'WIFI': t[:, None], 'BLE4': np.array([[1.], [31.], [60.]])}
        data = packets([(v, i, 0, -54) for i, v in enumerate(t)] +
                       [(v, i+7, 1, -55) for i, v in enumerate(aux['BLE4'][:, 0])])
        allowed = {'full': range(10), 'unknown': [], 'none': [], 'half_map': range(0, 10, 2),
                   'wifi': range(7), 'ble': [7, 8, 9], 'sparse': [0, 1, 4, 6],
                   'sparse_ble': [0, 1, 4, 6, 7, 8, 9], 'cycle': [0, 1, 2, 5, 6, 7, 9]}
        self.assertEqual(set(allowed), set(stress.CASES))
        for case, expected in allowed.items():
            with self.subTest(case=case):
                cfg = 'full' if case in ('unknown', 'half_map') else case
                ob = stress.withhold(aux, 0., cfg)
                selected = stress.restrict(data, ob, case)
                np.testing.assert_array_equal(selected['source'], list(expected))
                if not len(expected):
                    e = features.events(selected, [.5, 1.], np.arange(10))
                    self.assertFalse(features.context(e)[1].any())

    def test_field_only_when_radio_missing(self):
        pts = np.array([[0., 1., 0.], [1., 0., 0.]])
        field = np.array([[0., 0., 1.]])
        p = np.tile([.3, .7], (3, 1))
        q = np.ones((3, 1))
        has = np.array([True, False, True])
        joint, scores = stress.fallback((pts, p), (field, q), has)
        np.testing.assert_array_equal(joint, np.vstack([pts, field]))
        np.testing.assert_array_equal(scores, [[.3, .7, 0.], [0., 0., 1.], [.3, .7, 0.]])
        with self.assertRaises(ValueError):
            stress.fallback((pts, p), (field, q), has[:1])
