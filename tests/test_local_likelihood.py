"""Synthetic and committed aggregate checks only."""
import json
import unittest
import numpy as np

from local_likelihood import filter as f,replay,study,recovery
from local_radio17 import model


class TestLikelihood(unittest.TestCase):
    def test_joint_targets(self):
        rows = [dict(mark=np.array([[0.,0.,0.,1.],[.5,0.,0.,1.],[1.,0.,0.,2.]]),
                     z=np.array([0j,1j,1j]))]
        maps = {}
        for level in (1.,2.):
            data = np.full((2,1),level),np.full((2,1),level)
            maps[level] = model.ridge(data,np.full(2,1j))
        net = f.fit_site(rows,([],maps))
        k = model.kernel(net['data'],net['data'])['fused']
        values = (k+.4*np.eye(4))@net['alpha']
        np.testing.assert_allclose(values,[[1,0],[1,0],[0,1],[0,1]],atol=1.e-8)

    def test_direction_of_transport(self):
        z = np.array([-4.,4.])+0j
        a = f.space(z,np.zeros(2))
        b = np.zeros((6,3))
        scores = np.ones((6,2))
        scores[:4,1] = 0.
        now,future = f.posterior(scores,b,np.full(6,2.+0j),a)
        np.testing.assert_array_equal(now[:4],future[:4])
        np.testing.assert_array_equal(now[4],[.5,.5])
        self.assertGreater(future[4,1],.8)
        b[2] = np.nan
        now,after = f.posterior(scores,b,np.full(6,2.+0j),a)
        np.testing.assert_array_equal(now,after)
        self.assertFalse(after[2].any())

    def test_global_reentry_and_bad_floor(self):
        z = np.array([0j,18.+0j])
        a = f.space(z,np.arange(2))
        b = np.zeros((32,3))
        scores = np.ones((32,2))
        scores[:6,1] = 0.
        scores[6:,0] = .025
        _,dyn = f.posterior(scores,b,np.zeros(32,complex),a)
        self.assertGreater(dyn[6,1],.8)
        for allowed in (True,False):
            delta,level = f.goals(b,dyn,scores,a,allowed)
            np.testing.assert_array_equal(level[:8],0.)
            np.testing.assert_array_equal(level[8:],float(allowed))
            out = f.screen(b,(delta,level))
            self.assertLessEqual(abs(out[-1,0]),7.)
            if allowed:
                self.assertGreater(out[-1,0],5.)
            else:
                np.testing.assert_array_equal(out,b)

    def test_prefix_rotation_and_zero_updates(self):
        rng = np.random.default_rng(7130)
        b = np.c_[rng.uniform(-1.,1.,(51,2)),np.zeros(51)]
        b[9] = np.nan
        z = np.arange(-8,8)+.5j
        geometry = f.space(z,np.arange(16)%2)
        v = np.full(len(b),.5j)
        x = rng.random((len(b),len(z)))
        p = f.posterior(x,b,v,geometry)[1]
        half = f.posterior(x[:25],b[:25],v[:25],geometry)[1]
        np.testing.assert_array_equal(p[:25],half)
        rb = np.c_[-b[:,1],b[:,0],b[:,2]]
        rg = f.space(1j*z,np.arange(16)%2)
        rot = f.posterior(x,rb,v*1j,rg)[1]
        np.testing.assert_allclose(p,rot)
        for steady in (True,False):
            path = f.screen(b,f.goals(b,p,x,geometry,True),steady)
            before = f.screen(b[:25],f.goals(b[:25],half,x[:25],geometry,True),steady)
            np.testing.assert_allclose(path[:25],before,equal_nan=True)
            good = np.flatnonzero(np.isfinite(path).all(1))
            self.assertTrue((np.linalg.norm(np.diff(path[good,:2],axis=0),axis=1)<=1.50001*np.diff(good)).all())
        self.assertFalse(f.posterior(x*0.,b,v,geometry)[1].any())
        with self.assertRaises(ValueError):
            f.posterior(x*np.nan,b,v,geometry)
        with self.assertRaises(ValueError):
            f.scores({'mark':None},b,None)

    def test_correction_limiter(self):
        b = np.zeros((4,3))
        move = np.array([0.,3.,-3.,0.])+0j
        a = f.screen(b,(move,b[:,2]))
        s = f.screen(b,(move,b[:,2]),True)
        self.assertLess(a[2,0],a[1,0])
        self.assertEqual(s[1,0],.25)
        self.assertEqual(s[2,0],s[1,0])

    def test_paired_scores(self):
        x = np.array([[1.,1.,1.],[4.,0.,0.],[4.,1.,1.],[np.inf,0.,0.]])
        y = np.array([[1.,0.,1.],[2.,1.,0.],[7.,1.,1.],[np.inf,0.,0.]])
        p = study.summarize(x,y)
        self.assertEqual([p[k] for k in ('gain3','loss3','gain5','loss5','gainfloor','lossfloor')],
                         [1,1,1,2,1,1])
        y[3,0] = 0.
        with self.assertRaises(ValueError):
            study.pair(x,y)

    def test_perturbed_late_sensor(self):
        t = np.arange(1,61)*.5
        w = dict(t=t,v=np.full(60,.5j),mag=np.c_[40.+t,10.+t,15.-t],
                 valid=np.ones(60,bool),time=t[::2],source=np.arange(30)%2,
                 db=np.full(30,-44.),age=np.zeros(30),kind=np.zeros(30,int))
        x = np.zeros((60,3))
        keys = [np.arange(2),np.array([],int)]
        data = model.features(w,x[:,2],keys,np.arange(24))
        z = np.arange(24)%4+0j
        net = model.ridge(data,z)
        probe = dict(keys=keys,data=data,alpha=net['weights']['fused'],
                     geometry=f.space(net['z'],np.zeros(len(net['z']))))
        old,hidden = f.infer(w,x,probe)
        w['db'][15:] = -80.
        w['mag'][30:] = 0.
        w['v'][30:] *= -1
        new,changed = f.infer(w,x,probe)
        self.assertFalse(np.array_equal(hidden[0],changed[0]))
        for a,b in zip(hidden,changed,strict=True):
            np.testing.assert_array_equal(a[:30],b[:30])
        for arm in f.ARMS:
            np.testing.assert_array_equal(old[arm][:30],new[arm][:30])

    def test_frozen(self):
        doc = json.loads(replay.FREEZE.read_text('utf8'))
        replay.verify(doc)
        doc['source']['filter.py'] = ''
        with self.assertRaises(ValueError):
            replay.verify(doc)
        outputs = json.loads(study.OUTPUT.read_text('utf8'))
        study.verify(outputs)
        outputs['routes'][0]['joint']['loss3'] += 1
        with self.assertRaises(ValueError):
            study.verify(outputs)

    def test_selective_long_range(self):
        b = np.zeros((50,3))
        geo = f.space(np.array([0j,20.+0j]),np.array([0.,0.]))
        raw = np.tile([0.,1.],(len(b),1))
        for strict in (True,False):
            seq = recovery.extended(b,geo,raw,raw,strict)
            self.assertGreater(seq[-1,0],15.)
            self.assertLessEqual(abs(np.diff(seq[:,0])).max(),1.5)
            np.testing.assert_array_equal(seq[:21],recovery.extended(b[:21],geo,raw[:21],raw[:21],strict))
        raw[::3] = 0.
        seq = recovery.extended(b,geo,raw,raw,True)
        self.assertLessEqual(abs(seq[:,0]).max(),7.)

    def test_recovery_frozen(self):
        doc = json.loads(recovery.OUTPUT.read_text('utf8'))
        recovery.verify(doc)
        doc['groups']['all']['persistent']['floor_count'] += 1
        with self.assertRaises(ValueError):
            recovery.verify(doc)

    def test_tradeoff(self):
        doc = json.loads(recovery.OUTPUT.read_text('utf8'))
        main = json.loads(replay.FREEZE.read_text('utf8'))
        all_rows = doc['groups']['all']
        for method,expected in [('protected',(477,583,79)),('joint',(482,585,692)),
                                ('blend',(492,585,659)),('brake',(492,585,202))]:
            b = all_rows[method]
            activity = (main['activity']|doc['activity'])[method]
            self.assertEqual((b['pass5'],b['floor_count'],activity['direct']),expected)
        route = doc['routes']
        self.assertEqual([r['brake']['pass5']-r['protected']['pass5'] for r in route],[8,-1,-1,0,9])
        self.assertEqual([doc['groups']['beyond10'][m]['pass5'] for m in ('joint','wide','persistent')],
                         [0,1,1])
