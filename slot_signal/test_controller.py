"""Causal invariants and reproducible results for the location controller, no external data."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from . import extract,features,train,validate,stress,orbit,orbit_fit,orbit_eval,export,level,realtime
from .live import SurveyTracker
from .extract import HERE,YEARS,checksum


def report(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class CheckController(unittest.TestCase):
    def test_locks(self):
        for name,fn in (('prepare',extract.signature),('training',train.lock),
                ('validation',validate.lock),('stress',stress.lock),('orbit_train',orbit_fit.lock),
                ('orbit',orbit_eval.lock),('level',level.lock),('live',realtime.lock)):
            self.assertEqual(report(name+'_lock'),fn(),name)

    def test_release(self):
        for yr in YEARS:
            for name in ('full','orbit'):
                w=export.verify_asset(yr,name)
                self.assertEqual(set(w),set(export.KEYS))
                self.assertEqual(len(w['start']),64)
                self.assertEqual(w['shape'][1],report('training')[yr]['classes'])
                self.assertEqual(checksum(export.path(yr,name)),report('release')[yr][name]['sha256'])
        with self.assertRaises(ValueError):export.path('2017','full')

    def test_no_supported_survey(self):
        sample=(np.ones((2,13)),np.empty((2,0)),np.ones(2),np.array([1,0]),np.zeros(2,bool))
        with patch.object(train,'prepare',return_value=sample),patch.object(orbit_fit,'prepare',return_value=sample):
            self.assertEqual(train.fit('2018')['models'],{})
            self.assertEqual(orbit_fit.fit('2018')['supported'],0)

    def test_dropout(self):
        m=orbit.missing([False]*9+[True]+[False]*8)
        np.testing.assert_array_equal(np.flatnonzero(m),[7,8,17])

    def test_local_rotation(self):
        n=65
        z=1j*np.arange(n)*.6
        v=np.full(n,.6+0j)
        flags=np.ones(n,bool)
        reset=np.zeros(n,int)
        shift=orbit.turn(v,z,flags,reset)
        np.testing.assert_allclose(shift[15:],.6j)
        # Rotating all inertial bearings does not change the resulting vectors.
        for phi in (.31,1.3,2.6,3.14):
            np.testing.assert_allclose(shift,orbit.turn(v*np.exp(1j*phi),z,flags,reset),atol=1.e-10)
        reset[30:]=30
        np.testing.assert_allclose(orbit.turn(v,z,flags,reset)[30:42],0.)

    def test_prefixes_and_floor_reset(self):
        rng=np.random.default_rng(872)
        n=146
        pts=np.c_[rng.random((12,2))*18,np.arange(12)%2]
        v=rng.normal(size=n)+1j*rng.normal(size=n)
        p=rng.random((n,12))
        p/=p.sum(1,keepdims=True)
        path=np.c_[rng.normal(size=(n,2)),np.arange(n)//79]
        base=orbit.alternatives(path,v,pts,p)
        for j in (2,30,61,78,81,97,141):
            sl=slice(max(0,j-61),j)
            cut=orbit.alternatives(path[sl],v[sl],pts,p[sl])
            for k in base:
                for a,b in zip(base[k],cut[k]):
                    np.testing.assert_allclose(a[j-1],b[-1],atol=1.e-8)
        shifted=pts.copy()
        shifted[pts[:,2]==0,0]+=400.
        other=orbit.alternatives(path,v,shifted,p)
        for k in base:np.testing.assert_allclose(base[k][0][79:],other[k][0][79:])

    def test_no_early_floor_without_support(self):
        pts=np.array([[1.,1.,0.],[1.,1.,1.]])
        cur=np.zeros(19)
        guess=np.r_[np.zeros(1),np.ones(10),np.zeros(8)]
        prob=np.tile([.9,.1],(len(cur),1))
        for a in level.confirm(cur,guess,pts,prob):np.testing.assert_array_equal(a,cur)
        prob[1:10]=[.1,.9]
        direct,hold=level.confirm(cur,guess,pts,prob)
        np.testing.assert_array_equal(np.flatnonzero(direct),np.arange(4,11))
        np.testing.assert_array_equal(np.flatnonzero(hold),np.arange(4,13))
        for n in range(1,len(cur)):
            a,b=level.confirm(cur[:n],guess[:n],pts,prob[:n])
            np.testing.assert_array_equal(direct[:n],a)
            np.testing.assert_array_equal(hold[:n],b)

    def test_no_dictionary_is_original_tracker(self):
        from route_vote.stream import Tracker
        from survey_align.export import release
        m=release('2018')
        n=int(m['shape'][1])
        model=m,np.c_[np.arange(n),np.zeros((n,2))]
        a=SurveyTracker(t0=0.,ref=0j,pressure=np.nan,base=model)
        b=Tracker(t0=0.,ref=0j,pressure=np.nan,model=model)
        x=np.zeros(len(m['keep'])-12)
        for h in range(1,27):
            args=(.5*h,[.3*h,0.,0.],.3+0j,x,False,np.zeros(88),0.,False,np.nan)
            np.testing.assert_allclose(a.step(*args,False,[]),b.step(*args))
        with self.assertRaises(ValueError):a.step(*args,False,[])
        with self.assertRaises(ValueError):a.step(13.5,*args[1:],False,[1])

    def test_stress(self):
        d=report('stress')
        self.assertEqual(set(d['counts']),set(stress.CASES))
        for key in ('gps','off'):
            for k in ('unknown','none'):
                self.assertEqual(d['counts'][k][2],0)
                for s in d['scores'][key][k].values():
                    self.assertEqual(s['prior'],s['half_full'])
        self.assertLess(d['counts']['sparse'][2],d['counts']['full'][2])

    def test_joint_summary(self):
        d=report('realtime')
        a=report('orbit')
        self.assertEqual(d['clock']['ticks'],56533)
        self.assertEqual(d['clock']['records'],63)
        self.assertLessEqual(d['clock']['max_error'],1.e-5)
        for yr,v in d['scores'].items():
            s=v['live']
            for k in ('pass3','pass5','floor_count','changes_joint','p90_m'):
                self.assertEqual(s[k],a['scores'][yr]['turn'][k])
            self.assertEqual(s['pass5']+s['wrong_xy_only']+s['wrong_both']+s['wrong_floor_only']+s['missing'],s['references'])
            self.assertEqual(s['pass5']-s['gain']+s['loss'],v['prior']['pass5'])
            self.assertEqual(s['jumps_over_3m'],0)
            self.assertEqual(a['scores'][yr]['turn_always']['pass5'],a['scores'][yr]['rotate_turn_always']['pass5'])

    def test_diagnostics(self):
        from .diagnose import lock as diagnostic_lock
        self.assertEqual(report('diagnostic_lock'),diagnostic_lock())
        r=report('diagnostic')
        totals=r['cohort']['all']
        f=r['failure']
        self.assertEqual(f['n'],f['start']+f['carried'])
        self.assertEqual(f['n'],f['from_5_to_7']+f['from_7_to_15']+f['over_15'])
        self.assertEqual(totals['after']['missed_xy_only'],f['n'])
        for tag in ('before','after'):
            self.assertEqual(totals[tag]['pass5'],sum(r['cohort'][k][tag]['pass5'] for k in ('active','inactive')))
        self.assertEqual(totals['before']['pass5'],report('validation')['scores']['all']['prior']['pass5'])
        self.assertEqual(totals['after']['pass5'],report('orbit')['scores']['all']['turn']['pass5'])
