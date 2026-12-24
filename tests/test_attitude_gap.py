"""Synthetic regressions and aggregate checks. No source recordings needed."""
import hashlib
import json
import unittest
import numpy as np
from attitude_gap import model as m
from attitude_gap.data import HERE, ROOT, paths, jobs
from attitude_gap.run import generate,errors
from attitude_gap.backup import training_cloud,align,cKDTree


class AttitudeGap(unittest.TestCase):
    def test_support(self):
        self.assertEqual(len(list(jobs('train'))),311)
        self.assertEqual(len(list(jobs('validation'))),63)
        for job in (('2019','test',0),('2017','train',0),('2022','validation',24),
                    ('2025','train',-1),('2025','validation',True)):
            with self.assertRaises(ValueError):
                paths(job)

    def test_axes_and_tilt(self):
        u=np.array([[0,0,1.],[0,0,1.],[0,.6,.8],[0,0,1.]])
        b=np.array([[0,30.,-30.],[-30.,0.,-30.],[0.,6.,-42.],[0.,0.,55.]])
        z=m.bearing(u,b)
        np.testing.assert_allclose(m.unit(z[:3]),[1j,1,1j],atol=1.e-8)
        self.assertEqual(z[3],0.)

    def test_training_rotation_and_clock(self):
        x=np.array([[1.,1.,1.],[1j,1j,1j]])
        w=m.fit([(x,np.array([1j,-1.]))])
        np.testing.assert_allclose(m.unit(x@w),[1j,-1],atol=1.e-8)
        np.testing.assert_array_equal(m.hidden(np.array([0.,14.99,15,44.999,45,60,75.])),
                                      [False,False,True,True,False,False,True])
        with self.assertRaises(ValueError):
            m.fit([])

    def test_proximity_and_floor(self):
        s=np.array([0.,0.,1.])
        samples=[(s,1j),(s+[0,0,1],-1j),(s+[.01,0,0],-1j)]
        z,ok=m.seed(s,samples)
        self.assertTrue(ok)
        self.assertAlmostEqual(z,1j)
        self.assertFalse(m.seed(s,[(s,1j),(s,-1j)])[1])
        self.assertFalse(m.seed(s,[])[1])

    def test_masked_rows_are_unused(self):
        t=.5*np.arange(1,121)
        # Dense rows to make direct active throughout visible intervals.
        q=.02*np.arange(1,3001)
        a=np.column_stack([q,np.zeros((len(q),3))])
        d=dict(t=t,turn=np.zeros(len(t)),rel=np.ones(len(t),complex),x=np.ones((len(t),3),complex))
        step=.5*np.ones(len(t))
        f=lambda a:generate(d,step,a,np.zeros(4),np.full(3,1/3),1j,True)
        before=f(a)
        a[m.hidden(q),3]=.7
        after=f(a)
        for case in ('blind','periodic','no_compass'):
            for k in ('direct','magnetic','learned'):
                np.testing.assert_array_equal(before[case][0][k],after[case][0][k])
        self.assertFalse(np.array_equal(before['visible'][0]['direct'],after['visible'][0]['direct']))
        self.assertTrue(np.allclose(before['no_compass'][0]['learned'],1j*np.cumsum(step)))

    def test_future_gravity_and_gyro(self):
        t=.5*np.arange(1,81)
        q=.02*np.arange(1,2001)
        acc=np.column_stack([q,np.tile([0.,0.,9.81],(len(q),1))])
        gyro=np.column_stack([q,np.zeros((len(q),3))])
        mag=np.column_stack([q,q,np.tile([0.,32.,-34.],(len(q),1))])
        before=m.sensors(t,0,acc,gyro,mag)
        acc[q>20,1:]=[1.,5.,7.]
        gyro[q>20,3]=1.
        mag[q>20,2:]=[30.,0.,-10.]
        after=m.sensors(t,0,acc,gyro,mag)
        for k in before:
            np.testing.assert_allclose(before[k][:40],after[k][:40],atol=1.e-8)
        self.assertTrue(np.allclose(m.unit(before['x']),1j))

    def test_missed_and_continuous(self):
        t=np.array([.5,1.,1.5,2.])
        p=dict(estimated=np.array([1.,3.,5.,8.]))
        marks=np.array([0.,.99,1.51,2.])
        result=errors(t,p,marks,np.array([0.,2.,6.,9.]))
        np.testing.assert_allclose(result['estimated'],[[1.,1.],[1.,0.],[1.,0.]])

    def test_only_short_same_level_training_segments(self):
        p=np.array([[0.,0.,0.,0.],[1.,0.,.0001,0.],[2.,0.,.0001,1.],
                    [3.,0.,.001,1.],[4.,.0001,.001,1.]])
        z=training_cloud(p,np.array([0.,0.]))
        self.assertEqual([len(z[l]) for l in (0,1)],[1,1])
        self.assertAlmostEqual(z[0][0][-1].real,11.132)
        self.assertAlmostEqual(z[1][0][-1].imag,11.132)

    def test_support_direction_does_not_rewrite_history(self):
        tree=cKDTree(np.c_[np.zeros(161),.5*np.arange(161)])
        v=np.full(200,.5+0j)
        hd=align(v,0j,tree)
        self.assertTrue(np.allclose(hd[:3],1.))
        self.assertTrue(np.allclose(hd[3:],1j))
        v[61:]*=-1j
        changed=align(v,0j,tree)
        np.testing.assert_array_equal(hd[:61],changed[:61])
        self.assertTrue(np.allclose(changed[120:],changed[119]))
        self.assertTrue(np.allclose(align(v,0j,None),1.))
        with self.assertRaises(ValueError):
            align(np.array([np.nan]),0j,tree)

    def test_supplement(self):
        a=json.loads((HERE/'aggregate.json').read_text(encoding='utf8'))
        b=json.loads((HERE/'supplement.json').read_text(encoding='utf8'))
        self.assertEqual(a['scoring_inputs'],b['scoring_inputs'])
        for name,sha in b['source'].items():
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)
        for k,v in b['results'].items():
            prev=a['conditions'][k]
            self.assertEqual(v['direct'],prev['direct'])
            if k in ('blind','periodic'):
                self.assertEqual(v['magnetic'],prev['magnetic'])
            for name in ('learned','contour'):
                if name in v:
                    self.assertEqual(v['direct']['pass5']+v[name]['gain']-v[name]['loss'],v[name]['pass5'])

    def test_frozen(self):
        d=json.loads((HERE/'aggregate.json').read_text(encoding='utf8'))
        model=json.loads((HERE/'model.json').read_text(encoding='utf8'))
        for doc in (d,model):
            for name,sha in doc['source'].items():
                self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),sha)
            self.assertEqual(doc['counts']['empty'],doc['missing']['checked'])
            for k in ('AHRS','MAGN','PRES'):
                self.assertEqual(doc['missing'][k+'_rows'],0)
        self.assertEqual((model['counts']['marks'],model['counts']['ticks']),(4032,139021))
        self.assertEqual((d['counts']['walks'],d['counts']['ticks']),(63,56533))
        r=d['conditions']
        self.assertEqual(r['natural']['marks'],9)
        for k,c in r.items():
            if k!='natural':
                self.assertEqual((c['walks'],c['marks']),(62,682))
            for name in ('direct','magnetic','learned'):
                u=c[name]
                self.assertEqual(c['direct']['pass5']+u['gain']-u['loss'],u['pass5'])
                self.assertLessEqual(u['pass3'],u['pass5'])
                self.assertLessEqual(u['pass5'],c['marks'])
        self.assertEqual(sum(s['marks'] for s in d['blind_by_site'].values()),682)


if __name__=='__main__':
    unittest.main()
