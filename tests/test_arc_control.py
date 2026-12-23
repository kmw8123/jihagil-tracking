"""Controlled regressions for accumulated motion and station transfer."""
import unittest
from types import SimpleNamespace
import numpy as np
from arc_match import steady,verify,transfer
from tests.test_arc_match import survey
from tests.test_future_risk import example


class Control(unittest.TestCase):
    def test_debounce_and_floor_reset(self):
        a,old=example()
        target=old[:,0]+5j
        gain=np.full(len(old),.2)
        a['s'][10:,2]=old[10:,2]=2.
        q=steady.confirm(a,old,target,gain,4)
        self.assertTrue(q[4:10].all())
        self.assertFalse(q[:4].any())
        self.assertFalse(q[10:14].any())
        self.assertTrue(q[14:].all())
        gain[5]=0.
        q=steady.confirm(a,old,target,gain,4)
        self.assertFalse(q[5:9].any())
        paths,_=steady.display(a,old,target,gain)
        for k,v in paths.items():
            np.testing.assert_array_equal(v[:,2],old[:,2])
            self.assertLessEqual(np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).max(),1.50001)
        self.assertLessEqual(abs(paths['steady'][4,1]),.17501)

    def test_three_metre_boundary_uses_current_step(self):
        a,old=example()
        a['v'][1]=65.
        a['v'][2]=.2
        point=np.zeros(len(old),dtype=complex)
        point[1]=2.8
        strength=np.ones(len(old))
        self.assertEqual(abs(point[1]+a['v'][2]-point[2]),3.)
        # Summing and subtracting a large displacement changes this tie.
        u=np.cumsum(a['v'])
        self.assertGreater(abs(point[1]+(u[2]-u[1])-point[2]),3.)
        self.assertTrue(steady.confirm(a,old,point,strength,2)[2])
        point[1]+=.000001
        self.assertFalse(steady.confirm(a,old,point,strength,2)[2])

    def test_transfer_retains_error_and_no_target(self):
        w=survey()
        w['v']*=.75
        rows=list(transfer.donors(w))
        self.assertTrue(rows)
        for length,v in rows:
            self.assertAlmostEqual(abs(sum(v)),length*.75)
            class NoneAllowed:
                def propose(self,*args):
                    return SimpleNamespace(status='unsupported',choices=())
            before,after,reason,n=transfer.run(NoneAllowed(),0j,1,v)
            self.assertEqual(before,after)
            self.assertEqual((reason,n),('unsupported',0))

    def test_unavailable_stays_in_total(self):
        counts=transfer.summary([(7.,7.),(8.,1.),(4.,7.),(2.,2.)])
        self.assertEqual(counts['5'],dict(raw=2,mapped=2,gain=1,loss=1))
        self.assertEqual(counts['n'],4)

    def test_full_aggregate(self):
        verify.main()


if __name__=='__main__':
    unittest.main()
