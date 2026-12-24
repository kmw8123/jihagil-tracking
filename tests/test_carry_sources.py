import json
import unittest
from types import SimpleNamespace

import numpy as np

from carry_sources.study import OUT, continuity, launch, previous, verify, windows


class OpticalCoverage(unittest.TestCase):
    def test_fixed_windows_miss_early_turnaround(self):
        z = np.r_[np.arange(6), np.arange(4,-1,-1), np.zeros(10)]
        ok = np.ones(len(z)-1, bool)
        self.assertEqual(previous(z, ok)['block10'], (1,0))
        self.assertEqual(windows(z, ok, 5., .9), [(0,5),(5,10)])

    def test_missing_segment_blocks_shortcut(self):
        ok = np.ones(5, bool)
        ok[2] = False
        self.assertEqual(windows(np.arange(6), ok, 5., .9), [])
        with self.assertRaises(ValueError):
            windows(np.array([0., np.nan, 4.]), np.ones(2, bool), 3., .8)

    def test_clock_and_frame_gap(self):
        w = SimpleNamespace(xy=np.zeros((101,2)), t=np.arange(101)/100., valid=np.ones(101,bool))
        ok = np.ones(2,bool)
        jump = np.array([False, True])
        w.valid[3] = False
        self.assertFalse(continuity(w,ok,jump)[0].any())
        w.valid[3] = True
        self.assertEqual(continuity(w,ok,jump)[0].tolist(), [True, False])
        w.t[10:19] = .19
        self.assertFalse(continuity(w,ok,jump)[0].any())

    def test_disjoint_threshold_and_long_arc(self):
        z = np.array([0.,1.,2.,3.,2.,3.,4.,5.])
        ok = np.ones(len(z)-1, bool)
        self.assertEqual(windows(z,ok,5.,.9), [])
        self.assertEqual(windows(z,ok,5.,0.), [(0,7)])
        self.assertEqual(windows(np.linspace(0,5,62),np.ones(61,bool),5.,.9), [])

    def test_launch_once_and_latest_eligible_start(self):
        z = np.r_[0.,1.,2.,2.,2.,3.,4.,5.,6.,7.]
        ok = np.ones(len(z)-1, bool)
        self.assertEqual(launch(z,ok), 6)
        self.assertEqual(windows(z[2:],ok[2:],5.,.9), [(2,7)])

    def test_public_regression(self):
        doc = json.loads(OUT.read_text('utf8'))
        verify(doc)
        doc['rows']['all']['straight5'] += 1
        with self.assertRaises(ValueError):
            verify(doc)
