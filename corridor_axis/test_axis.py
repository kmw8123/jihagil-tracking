"""Direction ambiguity, missing-map, causality and fixed baseline checks."""
import json
import unittest
import numpy as np
from .map import segments,field,parallel
from .filter import locate
from .consensus import centre,lock
from .run import manifest,HERE
from paired.bridge import locate as frozen

class Checks(unittest.TestCase):
    def setup_map(self):
        x=np.arange(-15,15.1,.5)
        g=dict(xyz=np.c_[x,x*0,x*0],levels=np.array([0.]),height=3.)
        axis=field(g,[(0.,(-15.,0.),(15.,0.))])
        return g,axis

    def test_axis(self):
        g,f=self.setup_map()
        xx=np.full(4,30)
        cost,delta=parallel(f,0,xx,np.array([15,15,15,27]),np.array([1.,-1.,1j,1j]))
        np.testing.assert_allclose(cost[[0,1,3]],0.)
        self.assertGreater(cost[2],1.)
        self.assertEqual(delta[3],0.)

    def test_map_excludes_vertical(self):
        p=np.array([[0.,0.,0.,0.],[1.,0.,.001,1.],[2.,0.,0.,1.],[3.,0.,.001,1.]])
        self.assertEqual(len(segments([p],np.array([0.,0.]))),1)

    def test_consensus(self):
        q=np.array([[0.,0.,1.],[1.,2.,1.]])
        r=q.copy();r[0,0]=75.
        out=centre([q,q,r])
        self.assertLess(out[0,0],4.)
        self.assertEqual(out[1,0],1.)
        r[1,2]=0.
        with self.assertRaises(ValueError):centre([q,q,r])

    def test_filter_prefix(self):
        g,field0=self.setup_map()
        def data(n):
            t=np.arange(1,n+1)*.5
            return dict(t=t,floor=t*0,ref=-10+0j,old=np.ones(n),gyro=np.exp(1j*.1*np.sin(t)),
                        turn=.05*np.cos(t),valid=t>0,az=np.ones(n,complex),gps=np.full((n,3),np.nan))
        np.testing.assert_array_equal(locate(data(60),g,{},0.)[0],frozen(data(60),g,{},0.)[0])
        for steer in (False,True):
            path=locate(data(61),g,{},0.,atlas=field0,steer=steer)[0]
            np.testing.assert_array_equal(path[:23],locate(data(23),g,{},0.,atlas=field0,steer=steer)[0])

    def test_scores(self):
        self.assertEqual(json.loads((HERE/'lock.json').read_text()),manifest())
        self.assertEqual(json.loads((HERE/'fusion_lock.json').read_text()),lock())
        v=json.loads((HERE/'fusion.json').read_text())
        for site,r in v.items():
            for key,g in r.items():
                for method,q in g.items():
                    self.assertEqual(q['floor_count'],g['base']['floor_count'])
                    self.assertEqual(q['pass5'],g['base']['pass5']+q['joint_gain']-q['joint_loss'])
