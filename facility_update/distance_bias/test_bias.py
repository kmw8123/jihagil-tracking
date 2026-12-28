import unittest
import json
from unittest.mock import patch
import numpy as np
from .learn import blocks,basis,robust,proposal,scale
from .run import pins,HERE,m


class DistanceBiasTest(unittest.TestCase):
    def test_signed_projection_and_same_floor_only(self):
        # Half-second samples. The sequence goes forward and back by one step.
        raw=np.zeros((20,3))
        raw[:,0]=np.cumsum([.6,.6,-.6,.6,.6,.6,.6,.6,.6,.6]*2)
        t=np.arange(1,21)*.5
        marks=np.array([[0.,0,0,2],[5.,6,0,2],[10.,10,0,1]])
        with patch(__package__+'.learn.xy',lambda a,p:a[:,1:3]):
            rows=list(blocks(t,raw,marks))
            self.assertEqual(len(rows),1)
            x,z,y=rows[0]
            self.assertEqual(x.shape,(10,10))
            self.assertLess(z[2],0)
            self.assertAlmostEqual(z.sum(),4.8/5.)
            self.assertAlmostEqual(y,1.2/5.)
            raw[5]=np.nan
            self.assertEqual(list(blocks(t,raw,marks)),[])

    def test_scaling_limits_and_prefix(self):
        z=np.array([.6,.7j,.85+.2j,1.48,0j,.2j,.3j]*9)
        def reg(c):return (c,np.zeros(10),np.ones(10))
        w=np.linspace(-.1,.1,21)
        v=scale(z,reg(w))
        np.testing.assert_array_equal(v[:33],scale(z[:33],reg(w)))
        self.assertTrue((abs(z*v)<=1.5+1.e-8).all())
        self.assertTrue((v<=1.2).all() and (v>=.8).all())
        np.testing.assert_array_equal(scale(z,reg(np.zeros(21))),np.ones(len(z)))
        self.assertEqual(basis(np.zeros((6,10)),*reg(w)[1:]).shape,(6,21))

    def test_robust_solver(self):
        a=robust(np.ones((11,1)),np.array([.12]*10+[-20]),np.ones(11)/11)
        self.assertTrue(.05<a[0]<.13)
        np.testing.assert_array_equal(robust(np.ones((12,2)),np.zeros(12),np.ones(12)),np.zeros(2))

    def test_zero_coefficients_and_missing(self):
        from ..anchor_guard.stream import play
        states=[(i/2,.5j,1 if i!=2 else np.nan,{1},.21,None,None,{},True) for i in range(20)]
        out=proposal(1,states,(np.zeros(21),np.zeros(10),np.ones(10)))
        np.testing.assert_array_equal(out[0],play(1,states,True,False)[0])
        self.assertTrue(np.isnan(out[0][2]).all())

    def test_separation_and_pins(self):
        read=lambda f:json.loads((HERE/f).read_text('utf8'))
        for name,n in [('validation',83),('development',607)]:
            seal=read(name+'_lock.json')
            self.assertEqual(seal['source'],pins())
            self.assertEqual(seal['training']['walks'],{'2018':22,'2022':89,'2025':72})
            self.assertEqual(seal['prefixes'],9)
            d=read(name+'.json')
            self.assertEqual(d['seal'],m.p.sha(HERE/(name+'_lock.json')))
            self.assertFalse(d['independent'])
            g=d['overall']['guard']['metrics']
            self.assertEqual(g,read('../anchor_guard/'+name+'.json')['guard']['metrics'])
            v=d['overall']['adaptive']
            a=v['metrics']
            self.assertEqual(n,sum(a[c] for c in ('missing','xy_only','floor_only','hit5','both')))
            move=v['paired']['same5']
            self.assertEqual(g['hit5']+move['gain']-move['loss'],a['hit5'])
            self.assertEqual(g['floor_only']+g['both'],a['floor_only']+a['both'])
