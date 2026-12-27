"""Physical walking checks for a step that fits inside one display frame."""
import unittest
from corridor_alarm import guard


class Steps(unittest.TestCase):
    def test_intermediate_height(self):
        w=dict(reachedThroughControl=1,witness=dict(heights=[0,66,0],netRise=0,peakStep=66,
                     blockedAfter=True,goalOnReplan=True,recovered=True))
        self.assertEqual(guard.witness(w)['peakMm'],66)
        w['witness'].update(heights=[0,65,0],peakStep=65)
        with self.assertRaises(ValueError):
            guard.witness(w)
        w['witness'].update(heights=[0,83,0],peakStep=83,recovered=False)
        with self.assertRaises(ValueError):
            guard.witness(w)

    def test_aggregate(self):
        d=guard.read(guard.HERE/'guard.json')
        self.assertTrue(d['synthetic'])
        self.assertFalse(d['fieldVerified'] or d['deployed'])
        self.assertEqual(d['newFailures'],0)
        self.assertEqual(d['witness']['peakMm'],83)
        self.assertEqual(d['stations'],102)
        self.assertEqual(sum(r['attempts'] for r in d['results'].values()),3658)
        self.assertEqual(d['results']['ordinary']['rides'],0)
        self.assertGreater(d['results']['lift']['rides'],0)
        for r in d['results'].values():
            self.assertEqual(r['attempts'],r['arrivals']+r['failed'])
            self.assertEqual(r['arrivals'],r['gates'])
            self.assertEqual(r['arrivals'],r['replayed'])
            self.assertLessEqual(r['diversions'],r['replayed'])
        self.assertEqual(d['probes']['ordinaryEqual'],1842)
        self.assertEqual(d['probes']['normalFrameChange'],0)
