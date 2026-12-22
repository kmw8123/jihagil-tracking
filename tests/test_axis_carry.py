"""Synthetic rotation fixtures and offline paired-result checks."""
import json
import unittest
from unittest.mock import Mock

import numpy as np

from axis_carry import study as s
from axis_carry import drift


def spinning(n=36):
    rotation = np.exp(1j*.12*np.arange(n))
    axes = np.tile([1.+0j, 1j, 0j], (n, 100, 1))*rotation[:, None, None]
    local = 18j*rotation.conj()
    field = np.repeat(np.c_[local.real, local.imag, np.full(n, -40.)][:, None], 100, 1)
    return axes, field, rotation


class RotationTests(unittest.TestCase):
    def test_no_extra_logs(self):
        with self.assertRaises(ValueError):
            s.local_only(4, 'ref.mat')
        with self.assertRaises(ValueError):
            s.local_only(1, 'magnetometer.txt')
        reader = Mock()
        with self.assertRaises(ValueError):
            s.permitted(reader, 'Test')
        reader.pairs.assert_not_called()
        reader.pairs.return_value = [('a', 'b')]*5
        with self.assertRaises(ValueError):
            s.permitted(reader, 'running')

    def test_direction_and_common_frame_alignment(self):
        a, m, angle = spinning()
        for phase in (1., -1j, np.exp(.3j)):
            pred, missing = s.rotation(a, 2, phase*angle, m)
            self.assertEqual(sum(missing.values()), 0)
            for x in pred.values():
                np.testing.assert_allclose(x, angle*angle[1].conjugate(), rtol=0., atol=1.e-9)

    def test_starts_only_once(self):
        q = np.r_[0., .1, .2, 1.3, 2., 100.] * 1j
        live = np.ones(len(q), bool)
        first = s.launch(q, 1, live)
        self.assertEqual(first, (3, 1j))
        q[4:] = -1.e6
        live[4:] = False
        self.assertEqual(first, s.launch(q, 1, live))
        with self.assertRaises(ValueError):
            s.launch(q, 1, np.zeros(len(q), bool))

    def test_fallback_and_no_relock(self):
        a, m, angle = spinning()
        # The phone's Y axis is now vertical and cannot define a heading.
        a = a[:, :, [0, 2, 1]]
        pred, loss = s.rotation(a, 2, np.zeros_like(angle), m*0.)
        self.assertEqual(loss['best_axis'], 0)
        for name in ('screen', 'bearing', 'bearing_gyro', 'field_gyro'):
            self.assertEqual(loss[name], len(a)-2)
            np.testing.assert_array_equal(pred[name], pred['gyro'])

    def test_prefix_and_24s_memory(self):
        a, m, angle = spinning(65)
        hd = angle*np.exp(1j*np.arange(len(angle))*.03)
        u, _ = s.rotation(a, 2, hd, m)
        v, _ = s.rotation(a[:40], 2, hd[:40], m[:40])
        s.prefix(u, v)
        x = np.r_[np.ones(12), np.zeros(24)]
        self.assertAlmostEqual(s.recent(x)[-1], 0.)
        self.assertAlmostEqual(s.recent(x)[23], .5)

    def test_stream_checks(self):
        a, m, angle = spinning()
        with self.assertRaises(ValueError):
            s.rotation(a, 0)
        with self.assertRaises(ValueError):
            s.rotation(a, 2, angle, m[:-1])
        with self.assertRaises(ValueError):
            s.magnetic(np.zeros(101), m[0], m[0], m[0], 1, 0.)

    def test_count_missing_and_zero(self):
        y = np.arange(13.)+0j
        ok = np.ones(len(y), bool)
        ok[6] = False
        record = s.scores('sample', y, ok, 1, 2, 1., {'gyro':np.zeros(12, complex)}, {})
        self.assertEqual(record['spans']['1']['n'], 8)
        self.assertEqual(record['spans']['3']['excluded'], 1)
        self.assertEqual(record['spans']['5']['excluded'], 1)
        np.testing.assert_array_equal(record['spans']['1']['errors']['gyro']['angle_deg'], 180.)

    def test_checked_aggregates(self):
        record = json.loads((s.HERE/'results.json').read_text('utf8'))
        self.assertEqual(record['source'], s.stamp())
        s.validate(record['tyrex'])
        self.assertEqual(set(record['oxiod']), set(s.ALLOWED))
        self.assertEqual(set(record['tyrex']), {'pocket', 'hand'})
        for origin, expected in [('tyrex', 1), ('oxiod', 5)]:
            for group in record[origin].values():
                self.assertEqual(group['logs'], expected)
                self.assertEqual(group['prefix_checks'], expected)
                for h, stats in group['intervals'].items():
                    self.assertEqual((stats['n']+stats['excluded'])*int(h)+stats['leftover'],
                                     group['seconds'])
                    self.assertLessEqual(stats['angle_n'], stats['n'])
                    self.assertEqual(set(stats['scores']), set(group['turn_deg']))
                    for cell in stats['scores'].values():
                        self.assertTrue(0. <= cell['angle_deg']['mae'] <= 180.)
                        self.assertGreaterEqual(cell['vector_m']['mae'], 0.)
                        self.assertLessEqual(cell['vector_gain_logs'], expected)
                if origin == 'tyrex':
                    self.assertNotIn('bearing', group['turn_deg'])
                else:
                    self.assertIn('bearing', group['turn_deg'])


class AccumulationTests(unittest.TestCase):
    def test_displacements_accumulate_through_all_intervals(self):
        y = np.arange(13.)+0j
        commands = {'gyro': np.ones(12, complex)*.5}
        errors, _ = drift.positions(y, 2, 1, 1.+0j, commands)
        np.testing.assert_allclose(errors['gyro'], np.arange(1, 11)*.5)
        np.testing.assert_allclose(errors['stationary'], np.arange(1, 11))
        y[7] = np.nan
        with self.assertRaises(ValueError):
            drift.positions(y, 2, 1, 1.+0j, commands)

    def test_gate_holds_small_changes_and_rejects_missing_signal(self):
        omega = np.ones(50, complex)
        for phase, expected in [(0., 0.), (8., 0.), (25., .5), (-55., 1.)]:
            field = omega.copy()
            field[2:] = np.exp(1j*np.deg2rad(phase))
            fixed, weights, valid = drift.correct(omega, field, 2)
            self.assertTrue(valid.all())
            self.assertAlmostEqual(weights[-1], expected)
            self.assertAlmostEqual(abs(fixed[-1]-np.exp(1j*np.deg2rad(phase*expected))), 0.)
        fixed, weights, valid = drift.correct(omega, np.zeros_like(omega), 2)
        self.assertFalse(valid.any() or weights.any())
        np.testing.assert_array_equal(fixed, omega)

    def test_all_complete_seconds_counted(self):
        registered = json.loads((s.HERE/'results.json').read_text('utf8'))['oxiod']
        results = json.loads((s.HERE/'drift.json').read_text('utf8'))
        self.assertEqual(results['source'], drift.code())
        self.assertEqual(set(results['oxiod']), set(registered))
        for key, group in results['oxiod'].items():
            r = group['position']
            self.assertEqual(r['n'], registered[key]['seconds'])
            self.assertEqual(r['n'], sum(c['n'] for c in r['periods'].values()))
            self.assertEqual(r['n'], sum(r['drift_gain'].values()))
            self.assertEqual(set(r['errors_m']), set(registered[key]['turn_deg']) | {'adaptive','stationary'})
            for score in r['errors_m'].values():
                self.assertLessEqual(score['within3'], score['within5'])
                for radius in ('3','5'):
                    n = score['within'+radius]
                    self.assertTrue(0 <= n <= r['n'])
                    self.assertEqual(round(100.*n/r['n'], 3), score['pct'+radius])


if __name__ == '__main__':
    unittest.main()
