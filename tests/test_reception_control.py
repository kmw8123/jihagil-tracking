"""Synthetic edge cases and published summaries. No recordings or model caches."""
import unittest
from unittest.mock import patch
import numpy as np
from reception_control import replay as run, verify, read


class Controls(unittest.TestCase):
    def test_development_only(self):
        for job in (('2018', 'train', 2), ('unknown','validation',0), ('2018','validation',999)):
            with self.assertRaises(ValueError):
                run.forecast(job, {})

    def test_decomposition(self):
        v = np.array([0, 1, 1, 1, 1, 0], dtype=complex)
        delta = np.array([.001, .7, 1, .7, .7, .0009])
        active = np.array([.001, .7, 0, 1j, 1, .0018])
        take = np.array([False, False, True, True, True, True])
        q = run.difference(v, delta, active, take)
        verify.check_motion(q)
        self.assertEqual(q['different'], 4)
        for key in ('stride_only', 'heading_only', 'both', 'cancelled', 'accumulated', 'held_zero'):
            self.assertEqual(q[key], 1)
        with self.assertRaises(ValueError):
            run.difference(v, delta, active, take & False)
        with self.assertRaises(ValueError):
            run.difference(v, delta, active[:-1], take)
        with self.assertRaises(ValueError):
            run.difference(v * np.nan, delta, active, take)

    def test_transmitter_and_summary_masks(self):
        # Both technologies may arrive at the same instant.
        aux = dict(WIFI=np.array([[1,2],[2,3]]), BLE4=np.array([[1,4],[3,5]]),
                   MAGN=np.array([[2,4]]))
        raw = dict(time=np.array([1,1,2,3]),kind=np.array([0,1,0,1]),source=np.arange(4))
        for case, ids in [('full',[0,1,2,3]), ('wifi',[0,2]), ('ble',[1,3]), ('none',[])]:
            obs, reg = run.mask(aux, raw, 0., case)
            np.testing.assert_array_equal(reg['source'], ids)
            self.assertEqual(len(obs['WIFI']) + len(obs['BLE4']), len(ids))
            np.testing.assert_array_equal(obs['MAGN'], aux['MAGN'])
        with self.assertRaises(ValueError):
            run.mask(aux, raw, 0., 'extra')
        with patch.object(run.r, 'restrict', return_value=raw), self.assertRaises(AssertionError):
            run.mask(aux, raw, 0., 'ble')

    def test_stage_discards_previous_heading(self):
        raw = np.array([1., .5, .5])
        stride = raw * .8
        plain = np.zeros((3, 3))
        state = dict(v=raw, delta=stride, pts=np.zeros((2, 3)))
        p = np.zeros((3,2))
        with patch.object(run.r, 'isolated', return_value=raw) as call:
            q = run.fixed(state, plain, p)
        self.assertIs(call.call_args.args[0]['v'], stride)
        self.assertIs(call.call_args.args[0]['prior'], plain)
        self.assertIs(q['active'], stride)
        self.assertFalse(q['take'].any())
        self.assertIs(q['p'], p)


class Publication(unittest.TestCase):
    def test_published(self):
        verify.verify()

    def test_corrupt_count(self):
        example = read('metrics')
        example['motion']['all']['both'] += 1
        with self.assertRaises(ValueError):
            verify.verify(example)

    def test_corrupt_pair(self):
        example = read('metrics')
        example['groups']['all']['paired']['wifi_to_full']['5']['gain'] += 1
        with self.assertRaises(ValueError):
            verify.verify(example)

    def test_corrupt_mask(self):
        example = read('metrics')
        example['reception']['ble']['wifi_callbacks'] += 1
        with self.assertRaises(ValueError):
            verify.verify(example)

    def test_registered_floor_control(self):
        example = read('registered')
        example['groups']['ble_present']['scores']['full']['change_floor'] += 1
        with self.assertRaises(ValueError):
            verify.check_registered(read('metrics'), example)
