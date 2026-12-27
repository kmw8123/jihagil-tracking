"""Offline replay checks cannot substitute for station-level ground truth."""
import unittest
import numpy as np
from map_filter.evaluate import stamp,read
from corridor_alarm import physics,pc


class Delay(unittest.TestCase):
    def test_feasible_and_impossible(self):
        base=np.array([[0.,0.],[1.,0.],[0.,1.]])
        q=np.array([[0.,1.],[0.,0.]])
        values=physics.distance(q,base)
        good=physics.check(q,base,values)
        self.assertEqual(good['contradictorySites'],0)
        self.assertEqual(good['medianAbsoluteMismatchCm'],0)
        values[1,2]=12.
        bad=physics.check(q,base,values)
        self.assertEqual(bad['contradictorySites'],1)
        self.assertEqual(bad['overOneSample'],1)
        with self.assertRaises(ValueError):
            physics.check(q,base,values[:1])

    def test_diagnostic(self):
        d=read(pc.HERE/'physics.json')
        self.assertTrue(d['assumesPlanarGeometry'] and d['diagnostic'])
        self.assertFalse(d['modelChanged'])
        self.assertEqual(d['after'],stamp(pc.HERE/'radio.json'))
        self.assertEqual(d['source'],stamp(pc.HERE/'physics.py'))
        for s in d['stats'].values():
            self.assertLessEqual(s['overOneSample'],s['contradictorySites'])
            self.assertLessEqual(s['contradictorySites'],s['locations'])
            self.assertLessEqual(s['contradictorySites'],s['contradictoryPairs'])


class Sites(unittest.TestCase):
    def setUp(self):
        d=read(pc.HERE/'pc.json')
        self.assertTrue(d['synthetic'])
        self.assertFalse(d['fieldVerified'] or d['deployed'] or d['released'])
        self.r=d['results']

    def test_reader(self):
        reader=self.r['reader-curve']
        self.assertEqual(reader['checks']['independentReaderGeometries'],1)
        self.assertEqual(reader['checks']['rejectedAblations'],24)
        self.assertEqual(reader['checks']['verifiedAdded'],0)
        self.assertEqual(len(reader['conditions']),2)
        for c in reader['conditions']:
            self.assertEqual(c['originalDisplayed'],0)
            self.assertEqual(c['preservedDisplayed'],4)
            self.assertEqual(c['driftRecovered'],8)
            self.assertEqual(c['priorCollisionRoutes'],4)
            self.assertGreaterEqual(c['minClearanceDiameterMicrons'],1000*c['diameterMm'])

    def test_unchanged(self):
        s=self.r['entry-precision']
        self.assertEqual(s['remaining'],4)
        self.assertGreater(s['rejected']['wouldMove'],s['accepted']['moving'])
        self.assertLess(s['rejected']['netBlocks'],0)
        self.assertGreater(s['rejected']['worstDirection'],0)

    def test_displays(self):
        d=self.r['landing-step']
        self.assertEqual(d['ordinary']['rides'],0)
        self.assertGreater(d['lift']['rides'],0)
        self.assertEqual(sum(d['residual'].values()),d['ordinary102']['after'])
        self.assertEqual(d['ordinary102']['before']-d['ordinary102']['after'],
                         d['ordinary']['before']-d['ordinary']['after'])
        self.assertEqual(d['ordinary']['extraUnknown']+d['lift']['extraUnknown'],349)
        self.assertEqual(d['movement']['newStepFreeCrossings'],0)
