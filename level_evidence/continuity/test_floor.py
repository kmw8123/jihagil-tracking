"""Development locks and synthetic CPU-only regression checks."""
import json
import unittest
import numpy as np
from .evidence import local_support,similarity
from .policy import FIELDS,POLICIES,predict,Live,Latch
from .diagnose import HERE,lock as diagnostic_lock
from .validate import lock,one


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def samples(n=75):
    i=np.arange(n)
    level=np.where(i<38,0.,1.)
    m=np.tile([.05,.93,.02],(n,1))
    return dict(level=level,valid=np.ones(n,bool),count=i+1,early=np.where(i<15,0.,1.),
                motion=m[:,[0,2,1]].copy(),pending=(i<38).astype(int),local=m.copy(),mass=m.copy(),
                wifi=m.copy(),mag=m.copy())


class Continuity(unittest.TestCase):
    def test_spatial_support(self):
        xy=np.array([[0.,0.,0.],[35.,0.,0.]])
        pts=np.array([[35.,0.,0.],[0.,0.,1.],[70.,0.,2.]])
        p=np.tile([.55,.40,.05],(2,1))
        z=local_support(xy,pts,p)
        np.testing.assert_array_equal(z.argmax(1),[1,0])
        np.testing.assert_array_equal(local_support(xy,pts,p*0),0.)

    def test_no_signal_is_neutral(self):
        bank=dict(pts=np.array([[0.,0.,0.],[0.,1.,1.],[0.,2.,2.]]),wifi=np.eye(3),
                  mag=np.eye(3),dev=np.ones((3,3)))
        xy=np.zeros((3,3))
        obs=dict(wifi=np.eye(3),field=np.eye(3),radio=np.zeros(3,bool),mag=np.zeros(3,bool))
        a,b=similarity(xy,bank,obs)
        np.testing.assert_array_equal(a,0.)
        np.testing.assert_array_equal(b,0.)

    def test_prior_commit_and_no_retroactive_change(self):
        r=samples()
        out=predict(r)
        self.assertEqual(np.flatnonzero(out['anchored'])[0],22)
        self.assertTrue((out['anchored'][22:]==1).all())
        for n in (1,12,27,34,46):
            first=predict({k:v[:n] for k,v in r.items()})
            for key in POLICIES:np.testing.assert_array_equal(out[key][:n],first[key])
        r['wifi'][:]=0.
        for z in predict(r).values():np.testing.assert_array_equal(z,r['level'])

    def test_stream_matches_batch_for_all_five(self):
        r=samples()
        out=predict(r)
        for k in POLICIES:
            tracker=Live(k)
            result=[tracker.step(**{f:r[f][i] for f in FIELDS}) for i in range(len(r['level']))]
            self.assertEqual(len(tracker.buf),32)
            np.testing.assert_array_equal(result,out[k])

    def test_latch_does_not_override_invalid_or_transition(self):
        latch=Latch('anchored')
        scores=np.array([.1,.9,0.])
        def push(t,valid=True):
            return latch.step(t,valid,1,scores,True)
        self.assertEqual([push(0.) for _ in range(3)],[0.,0.,1])
        self.assertEqual(push(0.,False),0.)
        self.assertEqual(push(0.),0.)
        self.assertEqual(push(2.),2.)
        self.assertTrue(np.isnan(push(np.nan,False)))

    def test_scopes_and_numeric_guards(self):
        with self.assertRaises(ValueError):one(('2022','test',0))
        r=samples()
        r['wifi'][0,0]=np.inf
        with self.assertRaises(ValueError):predict(r)
        r=samples()
        r['level'][0]=4.
        with self.assertRaises(ValueError):predict(r)

    def test_development_data(self):
        self.assertEqual(read('diagnostic_lock'),diagnostic_lock())
        self.assertEqual(read('validation_lock'),lock())
        d=read('diagnostic')
        self.assertEqual(d['no_pressure']['n']+d['pressure']['n'],15)
        self.assertEqual(d['no_pressure_xy_ok']['n'],6)
        report=read('validation')
        self.assertEqual(report['clock']['records'],63)
        self.assertEqual(report['clock']['active_records'],12)
        base=report['scores']['all']['prior']
        self.assertEqual((base['pass5'],base['floor_count']),(618,676))
        for k,s in report['scores']['all'].items():
            self.assertEqual(s['references'],691)
            self.assertEqual(s['pass5'],618+s['gain']-s['loss'])
            self.assertEqual(s['xy_count'],624)
            self.assertEqual(s['p90_m'],base['p90_m'])
            self.assertEqual(s['jumps_over_3m'],0)
            self.assertEqual(s['changes_joint'],report['by_group']['change'][k]['pass5'])

    def test_guarded_stream(self):
        from .live import GuardedLive
        from .guard import predict as guarded
        r=samples()
        for k,expected in guarded(r).items():
            tracker=GuardedLive(k)
            out=[tracker.step(**{f:r[f][i] for f in FIELDS}) for i in range(len(r['level']))]
            self.assertEqual(len(tracker.history),32)
            np.testing.assert_array_equal(out,expected)

    def test_guard_reset_and_once(self):
        from .guard import Decision
        policy=Decision('direction')
        def run(level):
            return policy.step(level,True,int(level)+1,[0.,.5,1.],True,True,1,24)
        result=np.array([run(0.) for _ in range(80)])
        self.assertFalse(result[:24].any())
        self.assertTrue((result==1.).any())
        self.assertEqual(np.count_nonzero(np.diff(result)),2)
        self.assertEqual(run(1.),1.)
        self.assertFalse(policy.spent)

    def test_guarded_replay(self):
        from .guard_eval import lock,one
        with self.assertRaises(ValueError):one(('2025','test',0))
        self.assertEqual(read('guard_lock'),lock())
        r=read('guard')
        for k,s in r['scores']['all'].items():
            self.assertEqual(s['references'],691)
            self.assertEqual(s['pass5'],618+s['gain']-s['loss'])
            self.assertEqual(s['xy_count'],624)
            self.assertEqual(s['jumps_over_3m'],0)
            self.assertEqual(s['changes_joint'],r['by_group']['change'][k]['pass5'])

    def test_magnetic_consensus(self):
        from .consensus import predict as agree,lock
        r=samples()
        r['mag'][:]=0.
        for v in agree(r).values():np.testing.assert_array_equal(v,r['level'])
        self.assertEqual(read('consensus_lock'),lock())
        report=read('consensus')
        for name,q in report['scores']['all'].items():
            self.assertEqual(q['pass5'],618+q['gain']-q['loss'])
            self.assertEqual(q['xy_count'],624)
