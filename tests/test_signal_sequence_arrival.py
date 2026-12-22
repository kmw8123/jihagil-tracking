import unittest
import numpy as np
from signal_sequence import arrival,lag,control as c,evaluate as e
from .test_signal_sequence import stream


class Arrival(unittest.TestCase):
    def test_origin_and_turn(self):
        s,v,r=stream()
        r['score'][:,0]=.91
        q=s[:,0]+8.
        lead=dict(r,z=r['z']+11.)
        trust=np.ones(len(v),bool)
        f,m=arrival.gates(s,v,lead,q,trust)
        self.assertTrue(f[6:].all() and m[6:].all())
        self.assertFalse(m[:6].any())
        s[13:,2]=1.
        back,m=arrival.gates(s,v,lead,s[:,0]-8.,trust)
        self.assertFalse(back.any() or m.any())
        f,m=arrival.gates(s,v,lead,q,trust)
        self.assertFalse(m[13:19].any())
        self.assertTrue(m[19:].all())

    def test_partial_decision(self):
        s,v,r=stream()
        r['score'][:,1]=.97
        lead=dict(r,z=r['z']+3.,score=r['score'].copy())
        x,d=arrival.solve(s,v,r,lead)
        self.assertTrue(d['paired'][10])
        lead['score'][12:]=0.
        y,a=arrival.solve(s,v,r,lead)
        e.prefix(x,d,{k:v[:12] for k,v in y.items()},{k:v[:12] for k,v in a.items()},12)
        for q in x.values():
            np.testing.assert_array_equal(q[:,2],s[:,2])
            self.assertLessEqual(abs(np.diff(q[:,0]+1j*q[:,1])).max(),1.500001)

    def test_cap_separate(self):
        s,v,r=stream()
        r['score'][:13,1]=.98
        views,d=c.solve(s,v,r)
        free=lag.uncapped(s,v,d)
        self.assertTrue(np.max(np.abs(np.diff(free)))>1.5)
        pos=free[0]
        for i,x in enumerate(free):
            pos+=c.cap(x-pos,1.5)
            self.assertAlmostEqual(pos,complex(*views['consensus'][i,:2]))

    def test_expiry(self):
        s,v,r=stream()
        z=s[:,0]+0j
        out=arrival.carry(s,v,z,z+8.,np.arange(len(s))==3)
        self.assertGreater(out[10,0],s[10,0]+7.)
        np.testing.assert_allclose(out[20:],s[20:])
        s[5:,2]=2.
        out=arrival.carry(s,v,z,z+8.,np.arange(len(s))==3)
        np.testing.assert_allclose(out[7:],s[7:])


if __name__=='__main__':
    unittest.main()
