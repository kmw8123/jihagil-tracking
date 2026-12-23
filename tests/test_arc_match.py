"""Synthetic invariants, offline accounting and early-cut regressions."""
import unittest
import numpy as np
from arc_match import trace,features as ft,diagnose
from tests.test_future_risk import example


def straight(n=52):
    z=np.arange(n,dtype=float)*.5+0j
    return dict(z=z,floor=np.ones(n),delta=np.broadcast_to(trace.BACK,(n,5)).astype(complex),
                depth=np.full(n,5),error=np.zeros(n))


def survey():
    a,v=example(44)
    times=np.array([-.5,5.,12.,21.5])
    floors=np.array([1.,1.,1.,1.])
    y=np.column_stack((times,np.zeros((4,2)),floors))
    return dict(t=a['t'],mark=y,v=a['v'],z=np.array([-.5,5.,12.,21.5])+0j,f=v[:,2])


class Directed(unittest.TestCase):
    def test_real_order_and_gaps(self):
        w=survey()
        got=trace.encode(w)
        self.assertGreater(len(got['z']),0)
        self.assertTrue(np.allclose(got['delta'][:,:2],trace.BACK[:2]))
        w['f'][18:21]=np.nan
        got=trace.encode(w)
        self.assertFalse(((got['z'].real>=9)&(got['z'].real<16)).any())
        w['t'][8]+=.05
        with self.assertRaises(ValueError):
            trace.encode(w)

    def test_distance_not_speed(self):
        out=[]
        for step in (.5,1.):
            arc=np.r_[np.arange(0.,10.,step),10.,10.,np.arange(10.,20.+step,step)]
            p=np.minimum(arc,10.)+1j*np.maximum(0.,arc-10.)
            d,ok,*_=trace.behind(p,arc,np.zeros(len(p),int),np.array([len(p)-1]))
            self.assertTrue(ok.all())
            out.append(d)
        np.testing.assert_allclose(*out)
        self.assertEqual(out[0][0,-1],6+10j)

    def test_wrong_floor_reverse_and_duplicates(self):
        # The only measured corridor runs east. Opposite and cross-floor queries cannot use it.
        a,v=example(44)
        atlas=trace.Atlas([straight()])
        ticks=np.arange(len(v))
        out=ft.gather(atlas,a,v,v,True,ticks)
        self.assertTrue(out['valid'][-1,ft.BASE:].any())
        for pos,flags in zip(out['points'],out['valid'],strict=True):
            ex=pos[ft.BASE:][flags[ft.BASE:]]
            prev=pos[:ft.BASE][flags[:ft.BASE]]
            self.assertTrue((abs(ex[:,None]-prev)>.35).all())
            self.assertTrue((abs(ex[:,None]-ex)+np.eye(len(ex))*100>=2.5).all())
        a['v']*=-1
        self.assertFalse(ft.gather(atlas,a,v,v,True,ticks)['valid'][:,ft.BASE:].any())
        a['v']*=-1
        a['s'][:,2]=v[:,2]=2.
        self.assertFalse(ft.gather(atlas,a,v,v,True,ticks)['valid'][:,ft.BASE:].any())

    def test_two_directions_at_same_intersection(self):
        a,v=example(44)
        east=straight()
        north=straight()
        north['z']=v[-1,0]+1j*(north['z']-v[-1,0])
        north['delta']*=1j
        atlas=trace.Atlas([north,east])
        out=ft.gather(atlas,a,v,v,True,np.array([43]))
        new=out['points'][0,ft.BASE:][out['valid'][0,ft.BASE:]]
        self.assertGreater(len(new),0)
        self.assertTrue((new.imag==0.).all())

    def test_prefix_and_current_floor(self):
        a,v=example(45)
        atlas=trace.Atlas([straight()])
        a['s'][29:,2]=v[29:,2]=2.
        full=ft.gather(atlas,a,v,v,True,np.arange(45))
        for n in (26,27):
            short={k:r[:(n+1)//2] if k in ('z','score') else r[:n] for k,r in a.items()}
            part=ft.gather(atlas,short,v[:n],v[:n],True,np.arange(n))
            for key in full:
                np.testing.assert_array_equal(full[key][:n],part[key])
        self.assertFalse(full['valid'][29:,ft.BASE:].any())

    def test_equal_size_counterfactual(self):
        a,v=example(44)
        atlas=trace.Atlas([straight()])
        out=ft.gather(atlas,a,v,v,True,np.arange(len(v)))
        for tick in range(1,len(v)):
            options=diagnose.groups(out,tick)
            self.assertEqual(len(options['near']),len(options['paired']))

    def test_no_direct_use_of_future_labels(self):
        a,v=example(44)
        w=survey()
        atlas=trace.Atlas([straight()])
        b,_=ft.examples(atlas,a,v,v,w,True)
        w['z'][1:]+=11j
        c,_=ft.examples(atlas,a,v,v,w,True)
        for name in b:
            np.testing.assert_array_equal(b[name][0],c[name][0])
            np.testing.assert_array_equal(b[name][2],c[name][2])
            self.assertFalse(np.array_equal(b[name][1],c[name][1]))


if __name__=='__main__':
    unittest.main()
