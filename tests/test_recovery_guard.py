"""Offline tests use anonymous reports and generated signals only."""
from copy import deepcopy
import json
import unittest
import numpy as np

from recovery_guard import model, run


def track():
    n = 120
    t = np.arange(1,n+1)*.5
    radio = t[::4]
    rows = dict(t=t,v=np.full(n,.4+.04j),mag=np.c_[50.+np.sin(t),.05*t,10.+t*.1],valid=t>0.,
                source=np.arange(len(radio))%4,time=radio,kind=np.zeros(len(radio),int),
                age=radio*0.,db=-51.+np.cos(radio))
    b = np.c_[.8*t,.08*t,np.zeros(n)]
    return rows,b


def survey():
    w,b = track()
    w.update(z=np.arange(5)*(12.+1.2j),mark=np.c_[np.arange(0,61,15),np.zeros((5,3))],
             f=np.zeros(len(b)))
    return w


class TestRecoveryGuard(unittest.TestCase):
    def test_disconnected_and_different_level(self):
        z = np.array([0j,1.,2.,2.+1j,3.+1j,5.,6.,0.,1.])
        f = np.array([0.,0.,np.nan,0.,0.,0.,0.,1.,1.])
        floors,points,ids,i,j,d = model.support(z,f)
        np.testing.assert_array_equal(floors[i],floors[j])
        self.assertEqual(ids[2],-1)
        self.assertTrue((d<=3.25).all())
        self.assertNotIn((ids[1],ids[3]),set(zip(i,j)))
        self.assertNotIn((ids[4],ids[5]),set(zip(i,j)))
        self.assertEqual(np.count_nonzero(i==j),len(points))

    def test_support_unknown(self):
        with self.assertRaises(ValueError):
            model.support(np.array([0j]),np.array([np.nan]))

    def test_soft_transition(self):
        layer = model.train_map([survey()])[1][0.]
        zero = np.zeros(len(layer.z))
        prev = zero.copy()
        i = int(abs(layer.z-12.-1j).argmin())
        prev[i] = 1.
        h = layer.z[i]
        pos,neg = [model.advance(layer,prev,zero,h,d) for d in (1.,-1.)]
        for p in (pos,neg):
            self.assertAlmostEqual(p.sum(),1.)
            self.assertTrue((p>=0).all())
        self.assertGreater(pos@layer.z.real,neg@layer.z.real)

    def test_no_self_training(self):
        one = survey()
        two = deepcopy(one)
        two['z'] += 500.
        self.assertEqual(list(model.training_samples([one,two])),[])
        two['z'] -= 500.
        for x,y,w in model.training_samples([one,two]):
            self.assertEqual(x.shape,(len(y),13))
            self.assertAlmostEqual(y@w,.5)
            self.assertAlmostEqual(w.sum(),1.)
        fit = model.learn({'survey':[one,two]})
        self.assertEqual(len(fit['weights']),14)
        self.assertEqual(fit['landmarks'],8)

    def test_missing_and_future_inputs(self):
        book = model.train_map([survey(),survey()])
        w,b = track()
        b[22] = np.nan
        b[40:50,2] = 2.
        params = np.zeros((16,2))
        params[0,0] = 1.
        args = (book,np.zeros(14),params)
        full,u = model.predict(b,w,*args)
        n = 63
        early,e = model.predict(b[:n],model.local.inputs(w,n),*args)
        w['db'][w['time']>w['t'][n-1]] = -100.
        w['v'][n:] *= -1.
        w['mag'][n:] += 100.
        altered,v = model.predict(b,w,*args)
        np.testing.assert_allclose(u[:n],e)
        np.testing.assert_allclose(u[:n],v[:n])
        for k,q in full.items():
            np.testing.assert_allclose(q[:n],early[k],equal_nan=True)
            np.testing.assert_allclose(q[:n],altered[k][:n],equal_nan=True)
            run.prev.old.validate_display(b,q)
        with self.assertRaises(ValueError):
            model.predict(b,survey(),*args)

    def test_trajectories_read_only(self):
        p = np.zeros((4,3))
        t = np.arange(4.)
        a = np.zeros(4,complex)
        r = (None,None,dict(t=t,origin=t),{k:p for k in model.ARMS},a,a,None)
        with self.assertRaises(ValueError):
            run.signature([r])
        for x in (p,t,a):
            x.setflags(write=False)
        self.assertEqual(len(run.signature([r])),64)

    def test_full_aggregate(self):
        doc = json.loads(run.RESULT.read_text('utf8'))
        run.verify(doc)
        doc['groups']['all']['adaptive']['over10'] += 1
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_control_drift(self):
        doc = json.loads(run.RESULT.read_text('utf8'))
        doc['diagnosis']['prior_far'] += 1
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_velocity_transfer_basis(self):
        from recovery_guard import carry
        w,_ = track()
        w['v'] *= np.linspace(.1,1.8,len(w['v']))
        weights = np.asarray(json.loads(run.response.WEIGHTS.read_text('utf8'))['coefficients']['response'])
        x = run.response.features(w)[:,:9] @ (weights[:,0]+1j*weights[:,1])
        np.testing.assert_allclose(carry.transfer(w['v'],weights),x/np.maximum(1.,abs(x)/1.5))
        with self.assertRaises(ValueError):
            carry.transfer(w['v'],weights[:8])

    def test_transfer_coverage(self):
        from recovery_guard import carry
        doc = json.loads(carry.OUT.read_text('utf8'))
        carry.verify(doc)
        doc['metrics']['straight5']['hand_walk']['points'] -= 1
        with self.assertRaises(ValueError):
            carry.verify(doc)

    def test_attribution(self):
        from recovery_guard import attribution
        doc = json.loads(attribution.OUT.read_text('utf8'))
        attribution.verify(doc)
        doc['groups']['far']['points'] -= 1
        with self.assertRaises(ValueError):
            attribution.verify(doc)

    def test_exact_posterior_replay(self):
        from recovery_guard import attribution
        w,b = track()
        atlas = model.train_map([survey(),survey()])
        b[70] = np.nan
        b[20:39,2] = 3.
        fit = np.asarray(json.loads(run.SEALED.read_text('utf8'))['fit']['weights'])
        coeff = run.from_existing()
        out,q = attribution.snapshots(w,b,atlas,fit,coeff)
        full,_ = model.predict(b,w,atlas,fit,coeff)
        np.testing.assert_allclose(q,full['adaptive'],rtol=0.,atol=1.e-8,equal_nan=True)
        self.assertIsNone(out[70])
        for a in out:
            if a is not None:
                self.assertAlmostEqual(a[1].sum(),1.)

    def test_reentry_paired_counts(self):
        from recovery_guard import reentry
        doc = json.loads(reentry.OUT.read_text('utf8'))
        reentry.verify(doc)
        doc['strata']['mid']['emission5'] -= 1
        with self.assertRaises(ValueError):
            reentry.verify(doc)

    def test_reentry_independent(self):
        from recovery_guard import reentry
        w,b = track()
        atlas = model.train_map([survey(),survey()])
        b[20] = np.nan
        b[30:40,2] = 3.
        fit = np.asarray(json.loads(run.SEALED.read_text('utf8'))['fit']['weights'])
        coeff = run.from_existing()
        out,q = reentry.predict(w,b,atlas,fit,coeff)
        run.prev.old.validate_display(b,q)
        changed = b.copy()
        changed[:,:2] += np.array([6.,7.])*np.sin(np.arange(len(b))[:,None])
        changed[:,:2] *= -1.
        alt,_ = reentry.predict(w,changed,atlas,fit,coeff)
        reentry.assert_same(out,alt)
        self.assertIsNone(out[20])
        self.assertIsNone(out[32])
        with self.assertRaises(ValueError):
            reentry.independent(w,b,atlas,fit,coeff)

    def test_reentry_prior(self):
        from recovery_guard import reentry
        layer = model.train_map([survey()])[1][0.]
        uniform = reentry.advance(layer,None,np.zeros(len(layer.z)),None)
        np.testing.assert_allclose(uniform,1./len(layer.z))
        p = reentry.advance(layer,uniform,np.ones(len(layer.z)),.6+.1j)
        self.assertAlmostEqual(p.sum(),1.)
        self.assertTrue((p>=.03/len(layer.z)-1.e-12).all())
