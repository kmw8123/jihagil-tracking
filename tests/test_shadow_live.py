import unittest
import numpy as np
from radio_shadow.live import LiveBlend
from radio_shadow import phone
from radio_shadow.field import enforce


class ShadowLive(unittest.TestCase):
    def test_online_motion_matches_vector_batch(self):
        rng=np.random.default_rng(714320)
        n=220
        v=.55*np.exp(.03j*np.arange(n))
        pos=np.cumsum(v)
        other=pos+np.minimum(np.arange(n),9)*np.exp(.02j*np.arange(n))
        floor=np.arange(n)//60
        gps=np.column_stack((pos.real,pos.imag,floor))
        off=np.column_stack((other.real,other.imag,floor))
        z=np.where(np.arange(n)%30<15,pos,other)+rng.normal(size=n)*.8j
        score=rng.uniform(.4,1.,n)
        r=dict(z=z[:,None],valid=np.ones((n,1),bool),multi=score[:,None],radio=np.zeros(n,bool))
        out,w=phone.choose(gps,off,v,r)
        c=LiveBlend()
        for i in range(n):
            actual=c.update(pos[i],other[i],floor[i],v[i],(z[i],score[i]))
            self.assertAlmostEqual(c.weight,w['conservative'][i],places=7)
            self.assertAlmostEqual(c.magnetic,complex(*out['conservative'][i,:2]),places=6)
            self.assertAlmostEqual(actual,complex(*out['conservative_turn'][i,:2]),places=6)
            self.assertLessEqual(len(c.evidence),11)

    def test_reset_and_invalid_measurement(self):
        c=LiveBlend()
        for _ in range(12):
            c.update(4,0,1,0,(4,.9))
        self.assertGreater(c.weight,0.)
        c.update(4,0,2,0)
        self.assertEqual(c.weight,0.)
        self.assertEqual(len(c.evidence),1)
        c.reset()
        self.assertEqual(c.update(41.,39.,2,0.),39.)
        with self.assertRaises(ValueError):
            c.update(1.,np.nan,1,0.)
        with self.assertRaises(ValueError):
            c.update(1.,1.,1,0.,(0.,1.1))
        self.assertEqual(c.i,0)

    def test_gap_does_not_make_a_fix(self):
        a=np.array([[4.,0,1],[np.nan]*3,[28.,0,1],[30.,0,1]])
        view=enforce(a,np.arange(1,5)*.5,0.,0j)
        np.testing.assert_allclose(view[:,0],[1.5,np.nan,4.5,6.])
        with self.assertRaises(ValueError):
            enforce(a,np.zeros(4),0.,0j)
