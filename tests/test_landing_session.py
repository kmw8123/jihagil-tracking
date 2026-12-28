"""Regression tests on ideal map inputs and raw simulated samples, never field marks."""
import unittest
from pathlib import Path
from map_filter.evaluate import read

ROOT=Path(__file__).resolve().parents[1]


class FloorConnection(unittest.TestCase):
    def setUp(self):
        d=read(ROOT/'app_stream/renderer.json')
        self.assertFalse(d['fieldVerified'] or d['realDevice'])
        self.q=d['counts']

    def test_matrix(self):
        q=self.q
        self.assertEqual(q['directions'],258)
        for mode in ('strict','diagnostic'):
            for outcome in ('hit','held','wrongFloor','wrongKind','wrongDoor'):
                self.assertEqual(q.get(mode+'_'+outcome,0),sum(
                    q.get('_'.join([name,kind,mode,outcome]),0)
                    for name in ('gangnam','ddp','wangsimni')
                    for kind in ('stairs','escalator','elevator')))
            self.assertEqual(q[mode+'_hit']+q[mode+'_held'],q['directions'])
        self.assertGreaterEqual(q['strict_hit'],148)
        self.assertGreaterEqual(q['diagnostic_hit'],q['strict_hit'])
        self.assertEqual(sum(q.get(k+'_escalator_strict_hit',0) for k in
                             ['gangnam','ddp','wangsimni']),0)

    def test_negative_controls(self):
        for name,n in [('opposite',258),('flat',258),('drop',258),('noLift',66)]:
            self.assertEqual(self.q[name+'_held'],n)

    def test_raw_to_panel(self):
        q=self.q
        self.assertEqual(q['deviceTrials'],6)
        self.assertEqual(q['deviceStill'],3)
        self.assertEqual(q['deviceFalse'],0)
        self.assertGreaterEqual(q['deviceLanding'],1)
        self.assertLessEqual(q['deviceLanding'],q['devicePending'])
