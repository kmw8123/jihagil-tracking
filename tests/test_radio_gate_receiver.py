"""Synthetic parity and aggregate-only checks. Never import a development reader."""
import unittest
import numpy as np

from radio_gate import parity as p
from radio_gate.receiver import signals


def make(n):
    return np.arange(n)*.5+4., np.zeros((n,2),bool)


class RadioGateReceiverTest(unittest.TestCase):
    def test_cold_start_and_both_receivers(self):
        t,rx = make(44)
        out = signals(t,rx)
        self.assertTrue((out['age']==20.).all())
        self.assertTrue((out['scale'][:10]==0.).all())
        self.assertTrue((out['scale'][10:]==1.).all())
        rx[:4] = True
        out = signals(t,rx)
        self.assertEqual(out['count'][3],4)
        self.assertEqual(out['recent'][12],1)
        self.assertEqual(out['recent'][13],0)
        self.assertEqual(out['trust'][23],1.)
        self.assertEqual(out['trust'][33],.5)
        self.assertEqual(out['count'][42],1)
        self.assertEqual(out['count'][43],0)
        self.assertEqual(out['age'][43],20.)

    def test_clock_discontinuity_and_prefix(self):
        t,rx = make(50)
        rx[:20,1] = True
        t[20:] += 5.e-7
        t[21:] += 3.e-6
        result = signals(t,rx)
        self.assertEqual(result['age'][20],.5)
        self.assertEqual(result['age'][21],20.)
        self.assertEqual(result['count'][21],0)
        self.assertEqual(result['scale'][30],0.)
        self.assertEqual(result['scale'][31],1.)
        for n in (1,20,21,24,32):
            cut = signals(t[:n],rx[:n])
            for key in p.FIELDS:
                np.testing.assert_array_equal(result[key][:n],cut[key])

    def test_mixed_schedules_in_one_pipe(self):
        t,rx = make(601)
        t[52:] += 1.
        t[87:] -= .05
        t[123:] += 4.e-7
        rx[::27,0] = True
        rx[::9,1] = True
        stats = p.empty()
        with p.bridge() as send:
            for q in (rx,np.zeros_like(rx),np.ones_like(rx),rx):
                p.compare(stats,t,q,send)
        self.assertEqual(stats['walks'],4)
        self.assertEqual(stats['ticks'],4*len(t))
        self.assertEqual(stats['received'],len(t)+2*int(rx.any(1).sum()))
        self.assertEqual(stats['different_ticks'],0)
        self.assertEqual(sum(stats['max_abs'].values()),0.)

    def test_reports_each_disagreement_and_counts_each_tick_once(self):
        t,rx = make(3)
        rows = [dict(age=20,recent=0,count=0,trust=0.,scale=0.) for _ in t]
        rows[0].update(age=19.5,recent=1,trust=1.e-13)
        rows[1].update(scale=.25,trust=.05)
        stats = p.empty()
        p.compare(stats,t,rx,lambda *_:rows)
        self.assertEqual(stats['different_ticks'],2)
        self.assertEqual(stats['different'],dict(age=1,recent=1,count=0,trust=2,scale=1))
        self.assertEqual(stats['max_abs'],dict(age=.5,recent=1,count=0,trust=.05,scale=.25))

    def test_malformed_input_and_output(self):
        t,rx = make(1)
        row = dict(age=20,recent=0,count=0,trust=0.,scale=0.)
        for bad in ([],[{}],[row,row],[dict(row,trust=None)],[dict(row,age=np.inf)],
                    [dict(row,scale=False)]):
            with self.assertRaises(ValueError):
                p.compare(p.empty(),t,rx,lambda *_:bad)
        for invalid in (rx.astype(float),rx[:,:1]):
            with self.assertRaises(ValueError):
                signals(t,invalid)

    def test_offline_report(self):
        report = p.read('parity')
        p.verify(report)
        self.assertEqual(sum(m['ticks'] for m in report['modes'].values()),169599)
        self.assertEqual([report['modes'][k]['received'] for k in p.MODES],[0,870,9703])
        report['modes']['none']['different']['trust'] = 1
        with self.assertRaises(ValueError):
            p.verify(report)
        report = p.read('parity')
        report['source']['receiver.py'] = ''
        with self.assertRaises(ValueError):
            p.verify(report)


if __name__=='__main__':
    unittest.main()
