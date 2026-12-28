"""No archives required. Verify scoring, no ground truth in the replay pipe."""
from unittest import TestCase, mock
import numpy as np
from . import nist as n


class NistScoring(TestCase):
    def test_consecutive_cutoff_and_missing(self):
        # A mark exactly on 500 ms receives the first output. The last 500 ms
        # slot was never published and cannot silently pass the 3/5 m targets.
        xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,0.,3.]])
        rows=n.intervals(xyz,np.array([0,500,1501]),[(1,0,'moving'),(0,0,'stopped')],
                         [(0,1,'flat'),(1,2,'vertical')])
        self.assertEqual(rows[0]['path'],1.)
        self.assertEqual(rows[1]['horizontal'],0.)
        s=n.summary(rows)
        self.assertEqual((s['ticks'],s['moving'],s['stopped'],s['missing']),(3,1,1,1))
        self.assertEqual(s['net']['over3'],0)
        self.assertEqual(s['net']['within3_complete'],1)
        self.assertEqual(s['path']['within5_complete'],1)
        self.assertEqual(s['affected_by_missing'],1)

    def test_turning_path_is_not_net(self):
        xyz=np.array([[0.,0.,0.],[0.,0.,3.]])
        ticks=np.array([0,1000])
        blocks=[(0,1,'vertical')]
        a=n.intervals(xyz,ticks,[(3.,0.,'moving'),(-3.,0.,'moving')],blocks)
        b=n.intervals(xyz,ticks,[(1.5,0.,'moving'),(-1.5,0.,'moving')],blocks)
        result=n.paired([a,b])
        self.assertEqual(result['baseline']['path']['over5'],1)
        self.assertEqual(result['candidate']['path']['over3'],0)
        self.assertEqual(result['candidate']['net']['mae_m'],0.)
        self.assertEqual(result['change']['net']['same'],1)
        self.assertEqual(result['change']['path']['better'],1)

    def test_underprediction_and_boundary(self):
        base=[dict(kind='flat',ticks=3,moving=0,missing=0,horizontal=5.,path=0.,net=0.)]
        result=n.summary(base)['path']
        self.assertEqual((result['over3'],result['over5'],result['bias_m'],result['mae_m']),
                        (1,0,-5.,5.))

    def test_ambiguous_and_stationary_gaps(self):
        xyz=np.zeros((19,3))
        xyz[:,2]=np.repeat(np.arange(7),3)[:19]*3.
        self.assertEqual(len(n.groups(xyz,'AS5')),18)
        xyz[1,2]=.8
        with self.assertRaises(ValueError):
            n.groups(xyz,'AS5')
        with self.assertRaises(ValueError):
            n.intervals(xyz[:2],np.array([0,500]),[(.1,0.,'missing')],[(0,1,'flat')])

    def test_equal_receipts_and_bad_pressure(self):
        v=n.a.PACK.pack(0,1,2,3,4)+n.a.PACK.pack(300,4,2,3,4)
        t=np.array([0,0,250,250,350])
        p=np.array([200.,1010.,1010.,1009.,1200.])
        with mock.patch.object(n,'select',return_value=(v,{})),mock.patch.object(n,'pressure',return_value=(t,p)):
            raw,stats=n.observed(b'',0)
        self.assertEqual(stats,dict(pressure=3,invalidPressure=2))
        rows=np.frombuffer(raw,dtype='<f8').reshape(-1,5)
        np.testing.assert_array_equal(rows[:,0],[0,0,250,250,300])
        np.testing.assert_array_equal(rows[:,1],[1,6,6,6,4])
        self.assertEqual(rows[rows[:,1]!=6].tobytes(),v)

    def test_device_limits_use_unrounded_mae(self):
        base=[dict(kind='landing',ticks=1,moving=1,missing=0,horizontal=1.,path=2.,net=2.)]
        close=[dict(base[0],net=2.01000001)]
        # Rounding to five decimals would hide the regression above the 1% rule.
        change=n.paired([base,close])['change']
        self.assertFalse(change['net']['at_most_one_pct_loss'])
        self.assertTrue(change['path']['at_most_one_pct_loss'])
        self.assertFalse(change['path']['improved'])
