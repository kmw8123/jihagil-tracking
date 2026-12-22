import unittest
import numpy as np
from signal_sequence import control as c,history as h,pair,predict,evaluate


def scene(n=80):
    return dict(t=np.arange(n)*.5,valid=np.ones(n,bool),mag=np.full((n,3),24.),
        time=np.array([1.5,2.55,8.,20.,20.3,24.,27.,28.]),kind=np.array([0,1,1,1,0,0,0,1]),
        source=np.array([3,2,2,2,3,5,3,2]),age=np.zeros(8),db=np.full(8,-51.),
        selected=np.array([True]+[False]*7))


def stream(n=60):
    s=np.c_[np.arange(n)*.5,np.zeros((n,2))]
    v=np.full(n,.5+0j)
    z=s[:,0,None]+np.arange(h.TOP)[None,:]*8+0j
    return s,v,dict(z=z,valid=np.ones(z.shape,bool),score=np.zeros(z.shape))


class Inputs(unittest.TestCase):
    def test_no_future_filter(self):
        w=scene()
        a,b=h.streams(w,'full',[np.array([3]),np.array([2])])
        np.testing.assert_array_equal(np.flatnonzero(a[:,0]),np.r_[3:13,41:51,54:64])
        self.assertEqual(np.flatnonzero(b[:,0])[0],6)
        self.assertGreater(b[6,0],0.)

    def test_hidden(self):
        w=scene()
        keys=h.channels([w,w])
        a,b=h.streams(w,'none',keys)
        self.assertFalse(a.any() or b.any())
        a,b=h.streams(w,'sparse',keys)
        self.assertFalse(b.any())
        np.testing.assert_equal(np.flatnonzero(a.sum(1)),np.arange(3,13))

    def test_future_packets(self):
        w=scene()
        short=predict.truncate(w,31)
        self.assertTrue((short['time']<=15).all())
        for mode in ('full','sparse','none'):
            keys=h.channels([w,w])
            a=h.streams(w,mode,keys)
            b=h.streams(short,mode,keys)
            for long,first in zip(a,b,strict=True):
                np.testing.assert_allclose(long[:31],first)

    def test_one_only(self):
        keys=h.channels([scene()])
        self.assertFalse(any(len(k) for k in keys))

    def test_shape_uses_only_previous_ticks(self):
        w=scene()
        f=np.zeros(80)
        v=np.full(80,.42+.11j)
        ticks=np.arange(37)
        a=h.shape(w,v,f,ticks)
        v[37:]=100
        w['mag'][37:]=500
        f[37:]=16
        b=h.shape(w,v,f,ticks)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])

    def test_radio_alone(self):
        w=scene()
        w['valid'][:]=False
        v=np.full(80,.6+0j)
        f=np.ones(80)
        keys=h.channels([w,w])
        x=h.encode(w,v,f,np.array([4]),keys,'full')
        b=dict(x,z=np.array([1+2j]))
        _,z,mask,features=next(pair.batches(x,b))
        self.assertTrue(mask[0,0])
        self.assertEqual(mask.sum(),1)
        self.assertTrue(np.isfinite(features).all())
        self.assertFalse(next(pair.batches(x,b,False))[2].any())

    def test_rank_unique_positions(self):
        w=scene()
        x=h.encode(w,np.ones(80),np.ones(80),np.arange(22),h.channels([w,w]),'full')
        b=dict(x,z=np.repeat(np.array([1+2j,4+0j]),11))
        ix,score,active=h.shortlist(x,b)
        np.testing.assert_array_equal(active.sum(1),2)
        for idx,a in zip(ix,active,strict=True):
            self.assertEqual(len(np.unique(b['z'][idx[a]])),2)
        empty=h.shortlist(dict(x,floor=np.zeros(22)),b)
        self.assertFalse(empty[-1].any())

    def test_clock(self):
        w=scene()
        w['t'][3]=1.
        with self.assertRaises(ValueError):
            h.streams(w,'full',h.channels([w,w]))


class Display(unittest.TestCase):
    def test_no_scores(self):
        s,v,r=stream()
        for a in c.solve(s,v,r)[0].values():
            np.testing.assert_allclose(a,s)

    def test_from_start(self):
        s,v,r=stream()
        r['score'][:,1]=.95
        views,diag=c.solve(s,v,r)
        for a in views.values():
            np.testing.assert_equal(a[0],s[0])
            self.assertLessEqual(np.linalg.norm(np.diff(a[:,:2],axis=0),axis=1).max(),1.50001)
            np.testing.assert_array_equal(a[:,2],s[:,2])
        self.assertGreater(views['consensus'][10,0],s[10,0]+3.)

    def test_ties(self):
        s,v,r=stream()
        r['score'][:,1:3]=.96
        views,diag=c.solve(s,v,r)
        self.assertFalse(diag['trust'].any())
        np.testing.assert_array_equal(views['consensus'],s)

    def test_floor_change(self):
        s,v,r=stream()
        r['score'][:18,1]=.9
        s[18:,2]=1
        q=c.history(s,v,r)
        self.assertFalse(q['scores'][18:].any())
        out,_=c.solve(s,v,r)
        np.testing.assert_allclose(out['consensus'][28:],s[28:])

    def test_prefix(self):
        s,v,r=stream()
        r['score'][:,:]=np.random.default_rng(78).uniform(size=r['score'].shape)
        views,diag=c.solve(s,v,r)
        a,b=c.solve(s[:17],v[:17],{k:z[:17] for k,z in r.items()})
        evaluate.prefix(views,diag,a,b,17)

    def test_no_reuse_of_hidden_level(self):
        s,v,r=stream()
        s[:,2]=np.arange(len(v))
        r['score'][:,1]=.92
        views,diag=c.solve(s,v,r)
        self.assertFalse(diag['trust'].any())
        np.testing.assert_allclose(s,views['single'])


if __name__=='__main__':
    unittest.main()
