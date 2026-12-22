"""Synthetic checks for the aggregate route_transfer diagnostic."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from history_rank import diagnose as d


class Diagnostic(unittest.TestCase):
    def test_generator_orders_walks_and_never_reads_references(self):
        t = np.arange(1, 10)*.5
        a = dict(t=t)
        w = dict(t=t)
        manifest = object()
        view = object()
        with patch.object(d.p, 'YEARS', ('demo',)), \
                patch.object(d.p, 'ready', return_value=manifest), \
                patch.object(d.p, 'train', return_value=[{}]), \
                patch.object(d.p, 'load', return_value=w), \
                patch.object(d.p.pm, 'cache', return_value='pressure'), \
                patch.object(d.infer.rec, 'N', {'demo': 2}), \
                patch.object(d.infer, 'get', return_value=a), \
                patch.object(d.levels.h, 'channels', return_value=()), \
                patch.object(d.levels.h, 'marker', return_value={}), \
                patch.object(d.levels.h, 'join', return_value={'floor': [1, 2]}), \
                patch.object(d.combined, 'project', return_value=view) as project, \
                patch.object(d.ev, 'truth', side_effect=AssertionError), \
                patch.object(np, 'load', side_effect=lambda *args, **kw: nullcontext({'pressure': False})):
            for mode in ('research', 'phone'):
                out = list(d.inputs(mode, {}))
                self.assertEqual(out, [('demo', 0, a, view), ('demo', 1, a, view)])
                self.assertEqual(project.call_args.args[-1], mode == 'research')
            w['mark'] = np.ones((1, 4))
            with self.assertRaisesRegex(ValueError, 'reference'):
                list(d.inputs('research', {}))
        with self.assertRaises(ValueError):
            list(d.inputs('unknown', {}))

    def test_external_weak_device_handoff(self):
        a = dict(t=np.array([.5]))
        with patch.object(d.site17, 'SITES', ('demo',)), \
                patch.object(d.site17, 'ready', return_value={}), \
                patch.object(d.site17, 'training', return_value=[{}]), \
                patch.object(d.site17, 'codes', return_value=['first', 'second']), \
                patch.object(d.site17, 'validation', return_value=iter([
                    ('first', dict(a, gyro=False)), ('second', dict(a, gyro=True))])), \
                patch.object(d.infer, 'get', return_value=a), \
                patch.object(d.levels.h, 'channels', return_value=()), \
                patch.object(d.levels.h, 'marker', return_value={}), \
                patch.object(d.levels.h, 'join', return_value={'floor': [0, 1]}), \
                patch.object(d.combined, 'project', return_value=None) as project, \
                patch.object(d.ev, 'truth', side_effect=AssertionError):
            self.assertEqual(len(list(d.inputs('external', {}))), 2)
            self.assertEqual([call.args[-1] for call in project.call_args_list], [True, False])

    def test_heading_rotation_turn_and_motionless(self):
        for direction in (1., -1j, np.exp(.34j)):
            v = np.full(13, .5*direction, complex)
            for label, error in [('side', 7j), ('lag', 6.), ('lead', -6.)]:
                row = d.motion(v, v.cumsum()*.4, 12, direction*error)
                self.assertEqual(row['group'], label)
                self.assertTrue(row['slip'] and row['slow'])
                self.assertEqual(row['advance'], label == 'lag')
            v[7:] *= 1j
            self.assertEqual(d.motion(v, v.cumsum(), 12, 9j)['group'], 'turn')
            v[:] = 0.
            self.assertEqual(d.motion(v, v.cumsum(), 12, 9j)['group'], 'still')
            v[::2] = direction
            v[1::2] = -direction
            self.assertEqual(d.motion(v, v.cumsum(), 12, 9j)['group'], 'curve')

    def test_candidate_times_padding_and_no_future(self):
        a = dict(z=np.zeros((11, 8), complex), score=np.zeros((11, 8)))
        cum = np.arange(22)*1j
        # Odd tick 17 must transport the most recent point by one half-second.
        a['z'][8, 0] = -6j
        a['score'][8, 0] = .75
        a['score'][0] = a['score'][9] = .99
        a['z'][0, 0], a['z'][9, 0] = -17j, 1j
        item = d.candidates(a, cum, 17, 20., 0.)
        self.assertTrue(item['gap70'] and item['current'] and item['top'])
        a['z'][8, 0] = -12j
        item = d.candidates(a, cum, 17, 20., 0.)
        self.assertFalse(item['history'])
        a['score'][1, 0] = .5
        a['z'][1, 0] = -15j
        item = d.candidates(a, cum, 17, 20., 0.)
        self.assertTrue(item['history'] and not item['current'])

    def test_same_floor_partition_missing_and_swaps(self):
        a = dict(t=np.arange(1, 62)*.5, v=np.full(61, .5+0j), origin=None,
                 z=np.zeros((31, 8), complex), score=np.zeros((31, 8)))
        a['score'][:, 0] = .9
        a['z'][6, 0] = 12.
        view = np.c_[np.arange(61)*.5, np.zeros((61, 2))]
        y = np.array([[0., 0., 0., 0.], [6.5, 12., 0., 0.], [12.5, 12., 0., 0.],
                      [20.5, 26., 0., 1.], [40., 35., 0., 0.]])
        coverage = SimpleNamespace(classify=lambda rows: {'adjacent': np.zeros(len(rows)-1, bool)})
        with patch.object(d, 'xy', side_effect=lambda q, _: q[:, 1:3]), \
                patch('tracking.evaluate.xy', side_effect=lambda q, _: q[:, 1:3]):
            errors, rows = d.classify(a, view, y, coverage)
        self.assertEqual(len(errors), 4)
        self.assertEqual(len(rows), 3)
        result = d.summary(rows)
        self.assertEqual(result['classes']['lag']['horizontal_misses'], 2)
        self.assertEqual(result['classes']['lag']['same_floor_misses'], 1)
        self.assertEqual(result['classes']['lag']['later4'], 1)
        swap = result['top1_swap']['gap70']
        self.assertEqual((swap['gains'], swap['losses']), (1, 1))


if __name__ == '__main__':
    unittest.main()
