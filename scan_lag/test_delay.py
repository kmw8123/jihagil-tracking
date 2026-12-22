"""Synthetic clock and motion tests plus offline regression of the measured summary."""
import json
import unittest
from unittest.mock import patch
import numpy as np

from .delay import batches, adjustment
from .validate import HERE, ROOT, replay, signature


def walk():
    t = np.arange(.5, 7., .5)
    return dict(t=t, v=np.full(len(t), .5+0j), floor=np.zeros(len(t)), start_floor=0.,
                eligible=np.ones(len(t), bool), w=np.array([[3., 102.], [3., 102.]]),
                m=np.c_[t, t+100.], seen=np.array([3.]))


class TestClock(unittest.TestCase):
    def test_one_second_and_no_extra_lead_during_hold(self):
        d = walk()
        delta, recent, lag, status = adjustment(**d)
        self.assertEqual(status.tolist(), ['delay'])
        np.testing.assert_allclose(lag, 1.)
        use = (d['t'] >= 3.) & (d['t'] < 6.)
        np.testing.assert_allclose(delta, .5*use)
        np.testing.assert_array_equal(np.isfinite(recent), use)
        d['v'] *= 10j
        np.testing.assert_allclose(adjustment(**d)[0], 1.5j*use)

    def test_ambiguous_and_old_scans(self):
        d = walk()
        w, m = d['w'], d['m']
        for shift, expected in [(1.25, 'invalid'), (.99, 'short'), (-11., 'few'), (-102., 'invalid')]:
            msg = w.copy()
            msg[:, 1] += shift
            delta, _, _, why = adjustment(**dict(d, w=msg))
            self.assertEqual(why.tolist(), [expected])
            np.testing.assert_array_equal(delta, 0.)
        for subset in (m[:0], m[:4], m[6:]):
            self.assertEqual(batches(w, subset)[2].tolist(), ['clock'])
        altered = m.copy()
        altered[5, 1] += 1.
        self.assertEqual(batches(w, altered)[2].tolist(), ['clock'])

    def test_callback_before_tick_and_floor_guard(self):
        d = walk()
        d['w'][:, 0] += .125
        d['seen'] += .125
        delta = adjustment(**d)[0]
        np.testing.assert_array_equal(delta[:6], 0.)
        self.assertAlmostEqual(delta[6], .5)
        d['floor'][5] = 1.
        np.testing.assert_array_equal(adjustment(**d)[0], 0.)
        d = walk()
        np.testing.assert_array_equal(adjustment(**dict(d, seen=np.array([])))[0], 0.)
        d['eligible'][:] = False
        np.testing.assert_array_equal(adjustment(**d)[0], 0.)

    def test_prefix_equivalence_including_future_reset(self):
        d = walk()
        d['w'] = np.vstack([d['w'], [[4.1, 0.], [4.1, 0.]]])
        d['v'][7:] = .1-1j
        d['floor'][9:] = 1.
        delta, recent, *_ = adjustment(**d)
        for n, cut in enumerate(d['t'], 1):
            prefix = dict(d)
            for k in ('t','v','floor','eligible'):
                prefix[k] = d[k][:n]
            for k in ('w','m'):
                prefix[k] = d[k][d[k][:, 0] <= cut]
            prefix['seen'] = d['seen'][d['seen'] <= cut]
            a, b, *_ = adjustment(**prefix)
            np.testing.assert_array_equal(a, delta[:n])
            np.testing.assert_array_equal(b, recent[:n])

    def test_validation_partition(self):
        with patch('scan_lag.validate.step') as step:
            for part in ('train','test'):
                with self.assertRaises(ValueError):
                    replay(('2018',part,0))
            step.assert_not_called()


class TestSummary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((HERE/'validation.json').read_text('utf8'))

    def test_baseline_and_fixed_population(self):
        self.assertEqual(signature(), json.loads((HERE/'lock.json').read_text('utf8')))
        base = json.loads((ROOT/'slot_signal/realtime.json').read_text('utf8'))
        for year, s in self.data['scores'].items():
            for k in ('pass5','pass3','references','floor_count','changes_joint','median_m','p90_m'):
                self.assertEqual(s['prior'][k], base['scores'][year]['live'][k])
            self.assertEqual(s['prior']['floor_count'], s['adjusted']['floor_count'])
            r = self.data['timing'][year]
            self.assertEqual(r['clock']['batches'], sum(r['clock'][k] for k in
                                                       ('clock','invalid','few','short','delay')))
            for groups in (('joint','five_to_seven','seven_to_fifteen','far','floor_miss'),
                           ('no_clock_or_stale','recent_short','recent_delayed')):
                for k in ('n','prior','adjusted','gained','lost','direct','output_changed'):
                    self.assertEqual(sum(r[g][k] for g in groups), r['all'][k])
            self.assertEqual(r['all']['adjusted'], s['adjusted']['pass5'])
            self.assertEqual(r['all']['prior'] + r['all']['gained'] - r['all']['lost'], r['all']['adjusted'])
            self.assertEqual(r['no_clock_or_stale']['direct'] + r['recent_short']['direct'], 0)

    def test_near_misses(self):
        r = self.data['timing']['all']
        self.assertEqual((r['timeline']['records'],r['timeline']['ticks']), (63, 56533))
        self.assertEqual((r['all']['n'],r['all']['prior'],r['five_to_seven']['n']), (691, 595, 27))
        self.assertEqual(r['timeline']['prefix_ticks'], 5415)
        self.assertEqual((r['all']['adjusted'],r['all']['gained'],r['all']['lost']), (592, 0, 3))
        self.assertEqual(r['five_to_seven']['gained'], 0)
        self.assertEqual(r['five_to_seven']['direct'], 6)
        self.assertEqual(r['recent_delayed']['lost'], 3)
        self.assertEqual(self.data['scores']['all']['adjusted']['pass3'], 476)


if __name__ == '__main__':
    unittest.main()
