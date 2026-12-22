"""Checks that require neither the external recordings nor a network connection."""
import json
import unittest
import numpy as np
from .audit import HERE,score,estimates


class SourceChecks(unittest.TestCase):
    def test_sec_clock_uses_previous_update(self):
        # At 31.99 s the output at 32 s is not available.
        cum=np.arange(34.)[:,None]*np.ones((1,3))
        cum[32:]+=100
        labels=np.array([[1.99,0.,0.,0.],[31.99,30.,0.,2.]])
        out=score(labels,cum)
        self.assertEqual(out['blocks']['n'],1)
        self.assertEqual(out['models_m'],[30.]*3)
        self.assertEqual(out['blocks_z_span_ge_1_5m']['bias_m'],[0.]*3)
        with self.assertRaises(ValueError):score(labels[::-1],cum)
        with self.assertRaises(ValueError):score(labels-2,cum)

    def test_gap(self):
        imu=np.zeros((100,7))
        imu[:,0]=np.arange(100)/50
        imu[50:,0]+=.1
        with self.assertRaises(ValueError):estimates(imu)

    def test_report(self):
        s=json.loads((HERE/'summary.json').read_text('utf8'))
        files=json.loads((HERE/'manifest.json').read_text('utf8'))
        self.assertLess(sum(v[0] for v in files.values()),40_000_000)
        for each in s['accord'].values():
            self.assertEqual(each['android']['refs'],each['android']['matched'])
            self.assertLess(each['iphone']['matched'],each['iphone']['refs'])
            for r in each.values():
                self.assertLessEqual(r['blocks_z_span_ge_1_5m']['n'],r['blocks']['n'])
                self.assertLess(r['max_imu_gap_ms'],80.)
        self.assertTrue(all(v['unique']<v['refs'] for v in s['pocket'].values()))
