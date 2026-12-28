import unittest
import sys, numpy as np
from .audit import capture,reason,p,HERE,HOME

def dummy():
    i=12
    level=3
    pos=np.array([2+3j,2+2j])
    wt=np.array([.6,.4])
    center=pos@wt
    last=0j
    dif=center-last
    pos[:]=25
    wt[:]=.5
    return dif

class Audit(unittest.TestCase):
    def test_capture(self):
        if sys.gettrace() is not None:self.skipTest('Already tracing')
        output,rows=capture(dummy)
        self.assertIsNone(sys.gettrace())
        self.assertEqual(output,dummy())
        np.testing.assert_array_equal(rows[12][0],[2+3j,2+2j])
        np.testing.assert_array_equal(rows[12][1],[.6,.4])

    def test_exclusive(self):
        def sample(a,c=22):return np.array([1,14]),np.array([a,1-a]),c,2
        self.assertEqual(reason(0,[sample(.1)],[5]),'branch_hit')
        self.assertEqual(reason(0,[sample(.1,3)],[14]),'center_hit')
        self.assertEqual(reason(0,[sample(.1)],[14]),'present')
        self.assertEqual(reason(0,[sample(.001)],[14]),'under_one_pct')
        self.assertEqual(reason(-20,[sample(.1)],[14]),'absent')

    def test_identity(self):
        d=p.read(HERE/'audit.json')
        self.assertEqual(d['prediction'],p.read(HOME/'joint.json')['prediction'])
        for f,h in d['source'].items():self.assertEqual(p.sha(HERE/f),h)
        self.assertTrue(d['post_hoc'])
        self.assertFalse(d['field_verified'])
        rows=d['counts']
        self.assertEqual((rows['total']['points'],rows['xy']['points'],rows['transition']['points']),(607,326,39))
        for row in rows.values():
            self.assertEqual(row['points'],sum(row.get(k,0) for k in
                            ('branch_hit','center_hit','absent','under_one_pct','present')))
            self.assertEqual(row['branches'],row.get('branch_hit',0))

if __name__=='__main__':unittest.main()
