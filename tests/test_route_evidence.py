import unittest
import numpy as np
from route_evidence import fit,bank,replay,verify


def data(n=45):
    b=np.zeros((n,3))
    ticks=np.arange(n)
    q=ticks[::2]
    b[:,0]=.4*ticks
    z=np.array([5+0j,12j,14j,22j,25j,28j,31j,34j])[None,:]+b[::2,:1]
    score=np.tile([.9,.2,.2,0.,0.,0.,0.,0.],(len(q),1))
    d=dict(t=ticks*.5,z=z,ok=score>0,level=b[:,2].copy(),score=score,
           x=np.zeros((len(q),8,31),'f4'),v=np.full(n,.4+0j))
    return d,b


class TestEvidence(unittest.TestCase):
    def test_report(self):
        self.assertEqual(verify.verify()['previous'],(353,477))

    def test_unseen_route(self):
        rows=[dict(mark=np.array([[i,x,3.,0.] for i,x in enumerate(track)]))
              for track in [[1,2,3],[3,2,1],[1,3,2]]]
        self.assertEqual(list(bank.folds(rows)),[(0,[2],[0,1]),(1,[0,1],[2])])

    def test_future(self):
        d,b=data()
        a=fit.features(d)
        d['score'][10:]=0.
        np.testing.assert_array_equal(a[:10],fit.features(d)[:10])
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            fit.features(d|dict(mark=np.zeros((1,4))))

    def test_rotation(self):
        d,b=data()
        s=1j
        offset=13.-8j
        rot=d|dict(z=d['z']*s+offset,v=d['v']*s)
        np.testing.assert_allclose(fit.features(rot),fit.features(d),atol=1e-6)
        out=b.copy()
        out[:,0]=13.
        out[:,1]=b[:,0]-8.
        before=replay.consensus(d,d['score'],b,False)
        after=replay.consensus(rot,d['score'],out,False)
        np.testing.assert_allclose(after,before*s+offset,equal_nan=True)

    def test_floor_and_gap(self):
        d,b=data()
        b[18]=np.nan
        b[30:,2]=1.
        d['level']=b[:,2].copy()
        a=replay.consensus(d,d['score'],b,False)
        self.assertTrue(np.isfinite(a[6:9]).all() and np.isnan(a[:6]).all())
        self.assertTrue(np.isnan(a[9:21]).all())
        q=replay.follow(d,b,a)
        self.assertGreater(q[17,0],b[17,0]+1.)
        np.testing.assert_array_equal(q[:,2],b[:,2])
        self.assertTrue(np.isnan(q[18]).all())
        valid=np.where(np.isfinite(q[:,2]))[0]
        self.assertTrue((abs(np.diff(q[valid,0]))<=1.50001*np.diff(valid)).all())

    def test_competitor_and_no_support(self):
        d,b=data()
        d['score'][:,1]=.9
        self.assertTrue(np.isnan(replay.consensus(d,d['score'],b,False)).all())
        d['ok'][:]=False
        for r in replay.display(d,b,fit.load()).values():
            np.testing.assert_allclose(r,b)

    def test_heading_limit(self):
        from route_evidence.motion import follow
        _,b=data()
        q=b.copy()
        q[1:,0]-=8.
        q[8:,0]+=13.
        h=follow(b,q,'heading')
        step=np.diff(h[:,0])
        self.assertTrue((step>=.09999).all() and (step<=.70001).all())
        self.assertLess(follow(b,q,'coast')[1,0],0.)
        q[10:,2]=1.
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            follow(b,q,'heading')

    def test_heading_at_rest(self):
        from route_evidence.motion import follow
        b=np.zeros((12,3))
        b[5]=np.nan
        q=b.copy()
        q[1:,0]+=6.
        a=follow(b,q,'heading')
        self.assertLessEqual(np.max(abs(np.diff(a[:5,0]))),.050001)
        self.assertTrue(np.isnan(a[5]).all())
        self.assertAlmostEqual(a[6,0],0.)

    def test_measurement_clock(self):
        d,b=data()
        d['level'][5:]=1.
        y=np.array([[2.4,0.,0.,0.],[2.5,0.,0.,0.],[2.6,0.,0.,1.]])
        _,(_,ok,_,r)=fit.examples(d,y,np.array([6.6,7.,7.]))
        np.testing.assert_array_equal(ok.any(1),[True,False,False])
        self.assertAlmostEqual(r[0,0],0.)
        bad=y.copy()
        bad[0,0]=-1.
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            fit.examples(d,bad,np.zeros(3))


if __name__=='__main__':
    unittest.main()
