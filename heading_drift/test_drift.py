"""Offline checks without validation inputs or any real route coordinates."""
import json
import unittest
import numpy as np
from .model import variants,track_offset
from .arbiter import feats,fuse,infer
from .compare import weights,fingerprint
from .run import HERE

class Check(unittest.TestCase):
    def test_no_vector(self):
        n=18
        t=np.arange(1,n+1)*.5
        d=dict(t=t,turn=np.zeros(n),az=np.zeros(n,complex),gyro=np.exp(.1j*t))
        o=dict(X=np.zeros((n,88)),t=t)
        states,active=variants(o,d,np.empty((0,4)))
        self.assertFalse(active.any())
        for item in states.values():
            for k in d:np.testing.assert_array_equal(item[k],d[k])

    def test_moving_offset(self):
        t=np.arange(160)*.5
        gyro=np.exp(1j*t)
        conf=np.ones(len(t))
        s=track_offset(gyro,gyro,conf)
        self.assertFalse(s.any())
        hd=gyro*np.exp(.02j*t)
        s=track_offset(hd,gyro,conf)
        self.assertFalse(s[:60].any())
        self.assertTrue(s[70:].all())
        for i in (1,22,58,60,64,75,121):
            np.testing.assert_array_equal(s[:i],track_offset(hd[:i],gyro[:i],conf[:i]))

    def test_full_prefix(self):
        # Includes a late difference in GPS reliability and a missing sensor frame.
        n=152
        t=np.arange(n)*.5
        d=dict(turn=np.zeros(n),gyro=np.exp(.02j*t),az=np.ones(n,complex),old=np.ones(n),
               gps=np.column_stack([t,t,np.where(t<49,25.,100.)]))
        a=np.c_[t,np.sin(t),np.zeros(n)]
        b=np.c_[t,np.sin(t)+t/4,np.zeros(n)]
        b[95]=a[95]=np.nan
        g=dict(levels=np.array([0]),height=4.,xyz=np.array([[0.,0.,0.],[60.,0.,0.]]))
        def eval_to(i):
            obs={k:v[:i] for k,v in d.items()}
            x=feats(a[:i],b[:i],obs,dict(obs,gyro=np.ones(i,complex)),g)
            self.assertTrue(np.isfinite(x).all())
            self.assertEqual(x.shape[1],json.loads((HERE/'fit.json').read_text())['features'])
            p=infer(x,weights())
            self.assertTrue((abs(p)<=1.).all())
            return fuse(a[:i],b[:i],p)
        path=eval_to(n)
        self.assertFalse(np.isfinite(path[95,0]))
        for k in (1,13,63,95,96,122):
            np.testing.assert_allclose(eval_to(k),path[:k],atol=1e-8,equal_nan=True)

    def test_far_hypotheses(self):
        a=np.zeros((80,3))
        b=a.copy()
        b[:,0]=22.
        s=np.r_[np.zeros(30),np.full(50,.6)]
        out=fuse(a,b,s)
        self.assertTrue(np.isin(out[:,0],[0.,22.]).all())
        self.assertEqual(out[-1,0],22.)
        b[-1,2]=3
        with self.assertRaises(ValueError):fuse(a,b,s)

    def test_counts(self):
        self.assertEqual(fingerprint(),json.loads((HERE/'validation_lock.json').read_text()))
        v=json.loads((HERE/'rank_validation.json').read_text())
        self.assertEqual(v['previous']['all']['base']['pass5'],291)
        self.assertEqual(v['assisted']['all']['base']['pass5'],311)
        self.assertEqual(v['2018']['all']['direct']['pass5'],104)
        for k,r in v.items():
            for name,group in r.items():
                for m,row in group.items():
                    self.assertEqual(row['pass5'],group['base']['pass5']+row['joint_gain']-row['joint_loss'])
                    self.assertEqual(row['floor_count'],group['base']['floor_count'])
                    self.assertLessEqual(row['pass3'],row['pass5'])

    def test_motion_limit_and_gap(self):
        from .stable import stable
        t=np.arange(1,18)*.5
        q=np.c_[t*16,t*7,t>5.]
        q[5]=np.nan
        steps=np.exp(.1j*t)
        for deltas in (None,steps):
            path=stable(q,t,0.,0j,deltas)
            self.assertTrue(np.isnan(path[5]).all())
            np.testing.assert_array_equal(q[:,2],path[:,2])
            self.assertLessEqual(np.nanmax(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)),1.5000001)
            sub=stable(q[:6],t[:6],0.,0j,deltas)
            np.testing.assert_allclose(sub,path[:6],equal_nan=True)

    def test_stable_report(self):
        from .replay import manifest
        self.assertEqual(json.loads((HERE/'stable_lock.json').read_text()),manifest())
        q=json.loads((HERE/'stable_validation.json').read_text())
        for site,row in q.items():
            base=row['all']['raw']
            for m in ('limit','motion'):
                v=row['all'][m]
                self.assertEqual(v['jumps_over_3m'],0)
                self.assertEqual(base['floor_count'],v['floor_count'])
                self.assertEqual(v['pass5'],base['pass5']+v['joint_gain']-v['joint_loss'])
