import unittest
import numpy as np

from route_transfer import policy
from route_transfer.evaluate import check_cut,motion


def track(n=51):
    s=np.zeros((n,3))
    v=np.full(n,.45j)
    s[:,1]=np.arange(n)*.45
    z=s[::2,1,None]*1j+np.array([13.,-4.])
    return s,v,dict(z=z,score=np.tile([.91,.42],(len(z),1)))


class GridDisplay(unittest.TestCase):
    def test_two_queries(self):
        s,v,w=track()
        out,m=policy.choose(s,v,w,False)
        self.assertEqual(np.flatnonzero(m['standard'])[0],2)
        self.assertFalse(m['standard'][1::2].any())
        self.assertGreater(out['standard'][-1,0],10.)
        self.assertLess(out['standard'][-1,0],12.)

    def test_single_query(self):
        s,v,w=track()
        w['score'][:]=0.
        w['score'][2,0]=.99
        out,m=policy.choose(s,v,w,False)
        self.assertFalse(m['standard'].any())
        self.assertTrue(m['single'][4])
        np.testing.assert_allclose(out['standard'],s)

    def test_level_change(self):
        s,v,w=track()
        s[12:,2]=-1
        out,m=policy.choose(s,v,w,True)
        self.assertFalse(m['strict'][12])
        self.assertTrue(m['strict'][14])
        for path in out.values():
            motion(s,path)

    def test_return_after_gap(self):
        # Last correction is far from the original estimate. A hard reset
        # after a single missing sample used to violate the display bound.
        s,v,w=track()
        s[21]=np.nan
        out,m=policy.choose(s,v,w,False)
        self.assertGreater(out['standard'][20,0],10.)
        for path in out.values():
            self.assertEqual(motion(s,path)['missing'],1)
        self.assertFalse(m['strict'][22])
        self.assertTrue(m['strict'][24])
        s[:]=np.nan
        for path in policy.choose(s,v,w,False)[0].values():
            self.assertEqual(motion(s,path)['missing'],len(s))

    def test_prefixes(self):
        s,v,w=track(34)
        s[9:20,2]=1
        s[26:29]=np.nan
        choose=lambda a,b,c:policy.choose(a,b,c,False)
        out,m=choose(s,v,w)
        for n in range(1,len(s)+1):
            check_cut(choose,s,v,w,out,m,n)

    def test_bounds(self):
        s,v,w=track()
        for bad in [np.nan,1.1,-.3]:
            w['score'][1,0]=bad
            with self.assertRaises(ValueError):
                policy.choose(s,v,w,False)
