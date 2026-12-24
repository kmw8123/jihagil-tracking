"""Generated walks and offline report checks, no dependency on recorded streams."""
import unittest
import numpy as np
from survey_reverse import train,fusion,cross,verify,pair


def data(n=16):
    b=np.zeros((n,3))
    r=b.copy()
    r[:,0]=8
    d={k:r.copy() for k in ('previous','augmented','raw_previous','raw_augmented')}
    d['v']=np.zeros(n,complex)
    for k in ('q_previous','q_augmented'):
        d[k]=np.tile([.9,.15,.8,.9,.91,8.],(n,1))
    return b,d


class SurveyTests(unittest.TestCase):
    def test_reports(self):
        self.assertTrue(verify.verify())

    def test_reverse_is_training_only(self):
        t=np.arange(1,6)*.5
        v=np.array([0j,1j,1,2,.5j])
        w=dict(t=t,v=v,valid=np.ones(5,bool),mag=np.arange(15).reshape(5,3),
            f=np.zeros(5),time=np.array([-.25,.4,.7,1.4,2.5,2.55]),age=np.zeros(6),
            source=np.arange(6),kind=np.zeros(6),db=-np.ones(6))
        with self.assertRaises(ValueError):
            train.reverse(w)
        r=train.reverse(w|dict(mark=[],z=[]))
        np.testing.assert_array_equal(r['time'],[.5,1.5,2.,2.5])
        np.testing.assert_array_equal(r['source'],[4,3,2,1])
        np.testing.assert_array_equal(r['mag'],w['mag'][::-1])
        points=v.cumsum()[::-1]
        np.testing.assert_allclose(r['v'].cumsum(),points-points[0])
        self.assertFalse({'mark','z'}&set(r))

    def test_equal_compute(self):
        rng=np.random.default_rng(1)
        x=rng.normal(size=(90,14)).astype('f')
        y=np.eye(7,dtype='f')
        labels=np.arange(90)%7
        reference=train.learn.fit(x,y,labels)
        actual,n=train.train(x,x,y,labels)
        self.assertTrue(0<n<90*24)
        for k,v in actual.items():
            np.testing.assert_array_equal(v,reference[k])

    def test_duration_and_cross_level(self):
        b,d=data()
        for arm in ('follow','agree'):
            r=fusion.apply(b,d,arm)
            self.assertTrue((r[:3]==0.).all())
            self.assertGreater(r[3,0],.1)
            self.assertLessEqual(abs(np.diff(r[:,0])).max(),1.50001)
        d['raw_previous'][2,2]=1.
        r=fusion.apply(b,d,'follow')
        self.assertTrue((r[:6]==0.).all())
        self.assertGreater(r[6,0],0.)

    def test_disagreement_and_prefix(self):
        b,d=data()
        d['raw_previous'][:,0]=-8.
        np.testing.assert_array_equal(fusion.apply(b,d,'agree'),b)
        r=fusion.apply(b,d,'follow')
        prefix=fusion.apply(b[:6],{k:a[:6] for k,a in d.items()},'follow')
        np.testing.assert_array_equal(prefix,r[:6])
        self.assertGreater(r[5,0],0.)
        with self.assertRaises(ValueError):
            fusion.apply(b,d|dict(target=b),'follow')

    def test_no_fix(self):
        b,d=data()
        b[5:7]=np.nan
        for k in fusion.ARMS:
            out=fusion.apply(b,d,k)
            np.testing.assert_array_equal(np.isfinite(out),np.isfinite(b))
            np.testing.assert_array_equal(out[:,2],b[:,2])

    def test_damp(self):
        b,_=data(5)
        b[:,0]=[0.,1.,0.,-1.,-2.]
        r=cross.damp(b)
        np.testing.assert_allclose(r[:4,0],[0.,1.,1.,-.5])
        np.testing.assert_array_equal(cross.damp(b[:3]),r[:3])

    def test_joint_exchange(self):
        a=np.array([[1.,0.,1.],[5.,1.,0.],[np.inf,0.,0.],[9.,1.,0.]])
        b=np.array([[1.,1.,1.],[6.,1.,0.],[np.inf,0.,0.],[5.,1.,0.]])
        stat=pair.changes(a,b)
        self.assertEqual((stat['joint5_gain'],stat['joint5_loss'],stat['invalid']),(2,1,1))
