"""No private map, application key or location is needed for these checks."""
import unittest
import numpy as np
from . import live,realtime,combined,export,diagnose
from .test_bank import read,synthetic
from .predict import fuse,proposal
from .model import run
from .prepare import HERE,load
from slot_signal.export import verify_asset
from survey_align.export import release


def model(cls=live.CorridorTracker):
    yr='2022'
    base=release(yr)
    pts=np.zeros((base['shape'][1],3))
    pts[:,0]=np.arange(len(pts))
    return cls(t0=0.,ref=0j,pressure=1000.,base=(base,pts),
        radio=(export.released(yr,'keep_summary'),pts),backup=(verify_asset(yr,'orbit'),pts),
        index=None,net=load(HERE/'model.npz'))


class TestJoint(unittest.TestCase):
    def test_release(self):
        self.assertEqual(export.manifest(),read('release'))
        net=load(HERE/'model.npz')
        self.assertEqual(set(net),{'mean','std','kernel','bias','weight'})
        self.assertTrue(all(np.isfinite(a).all() for a in net.values()))
        with self.assertRaises(ValueError):export.released('2022','keys')
        with self.assertRaises(ValueError):export.released('2017','orbit')

    def test_live_inputs(self):
        m=model()
        self.assertEqual(m.history.maxlen,61)
        x=np.zeros(m.base.width-12)
        for time,ev,backup in [(.51,m.n,m.rescue.size),(.5,m.n+1,m.rescue.size),(.5,m.n,m.rescue.size+1)]:
            with self.assertRaises(ValueError):
                m.step(time,[0,0,0],1j,x,True,[],0.,True,1000.,True,np.zeros(ev),np.zeros(backup))
            self.assertEqual(m.t,0.)
            self.assertFalse(m.events)

    def test_broken_horizontal_fix(self):
        m=model()
        obs=np.zeros(m.base.width-12)
        fallback=np.zeros(m.rescue.size)
        a=np.zeros(m.n)
        lost=m.step(.5,[np.nan,0.,2.],0.j,obs,False,np.zeros(88),0.,False,1000.,False,a,fallback)
        self.assertTrue(np.isnan(lost).all())
        self.assertTrue(np.isnan(m.rescue.tracker.rows[-1][0]))
        self.assertEqual(len(m.bank.loc),0)
        from heading_rescue.stream import GapHistory
        pts=np.c_[np.arange(6),np.zeros((6,2))]
        q=GapHistory(pts)
        take=[]
        for i in range(12):
            p=np.zeros(6)
            if i<8:p[0]=1.-.01*i
            take.append(q.push(np.nan if i==8 else 0.,0.,0.,p,False)[1])
        self.assertTrue(take[7])
        self.assertFalse(any(take[8:]))

    def test_short_history(self):
        from causal_audit.isolated import isolated
        d=synthetic()
        d['take'][45:49]=True
        d['z']=isolated(d,d['pts'],d['p'])
        tracker=model()
        tracker.base.pts=d['pts']
        tracker.bank=live.Bank(d['pts'],None)
        z=run(d,None)[0]
        pred=fuse(d['z'],z,*proposal(d,tracker.net))['supported']
        for j,p in enumerate(d['p']):
            aux=(d['z'][j],bool(d['take'][j]),d['v'][j])
            y,v=tracker.target(d['prior'][j],d['delta'][j],p,aux)
            np.testing.assert_allclose(y,pred[j],atol=1.e-5,rtol=0.)
            self.assertEqual(v,d['delta'][j])
            self.assertLessEqual(len(tracker.history),61)

    def test_fusion(self):
        base=np.array([0j]*6)
        other=np.array([1.,8.,8.,8.,9.,15.])
        learned=np.array([2.,9.,9.,5.,16.,12.])
        conf=np.array([1.,.45,.8,.9,.99,.56])
        res=fuse(base,other,learned,learned,conf)
        np.testing.assert_allclose(res['supported'],[.5,0.,9.,0.,0.,12.])
        np.testing.assert_allclose(res['mapped'],[.5,0.,0.,0.,0.,0.])

    def test_diagnostics(self):
        self.assertEqual(read('diagnose_lock'),diagnose.lock())
        d=read('diagnostic')
        old=read('combined')['scores']
        for yr,g in d.items():
            s=g['all']
            self.assertEqual(s['combined']+s['xy_only']+s['floor_only']+s['both'],s['n'])
            self.assertEqual(s['combined'],old[yr]['combined']['pass5'])
            self.assertEqual(s['combined']+s['loss']-s['gain'],s['prior'])
            self.assertEqual(s['xy_only'],sum(g['remaining'][k] for k in ('near','medium','far')))
        self.assertEqual(d['all']['unregistered']['n'],6)
        self.assertEqual(d['all']['unseen_pair']['n'],419)

    def test_joint(self):
        self.assertEqual(combined.lock(),read('combined_lock'))
        r=read('combined')
        combined.check(r)
        for v in r['scores']['all'].values():
            self.assertEqual(v['gain']-v['loss'],v['pass5']-595)
            self.assertEqual(v['references'],691)
            self.assertEqual(v['jumps_over_3m'],0)
        self.assertLessEqual(r['motion']['combined']['ratio'],1.25)
        self.assertLessEqual(r['motion']['combined']['reverse_pct'],2.)

    def test_tick_parity(self):
        self.assertEqual(read('live_lock'),realtime.lock())
        r=read('realtime')
        self.assertEqual(r['clock']['records'],63)
        self.assertEqual(r['clock']['ticks'],56533)
        self.assertLessEqual(r['clock']['max_error'],1.e-5)
        for y,k in read('combined')['scores'].items():
            self.assertEqual(k['combined'],r['scores'][y]['live'])

    def test_score_stages(self):
        from . import selection,outage
        self.assertEqual(selection.lock(),read('selection_lock'))
        self.assertEqual(outage.lock(),read('outage_lock'))
        sc=read('selection')
        d=read('diagnostic')['all']
        self.assertEqual(sc['all']['n'],d['all']['floor'])
        self.assertEqual(sc['all']['screen_close'],d['all']['combined'])
        self.assertEqual(sc['failed']['n'],d['all']['xy_only'])
        self.assertEqual(sc['failed']['screen_close'],0)
        self.assertEqual(sc['failed']['target_close']+sc['failed']['none_close'],sc['failed']['n'])
        for group,v in read('outage')['scores'].items():
            self.assertEqual(v['combined'],read('combined')['scores'][group]['combined'])
            self.assertEqual(v['combined']['floor_count'],v['off']['floor_count'])
            self.assertEqual(v['off']['references'],v['combined']['references'])

    def test_controller_limits(self):
        from .controller import Controller
        items=[]
        for policy in ('normal','adaptive','fast','direct'):
            m=Controller(0.,0j,policy)
            path=[]
            for j in range(22):
                path.append(m.step(.5*(j+1),0j,1.,2.5*(j+1)))
            self.assertLessEqual(abs(np.diff(np.asarray(path)[:,0])).max(),1.500001)
            items.append(np.array(path))
            with self.assertRaises(ValueError):m.step(11.,0j,1.,3.)
            m.step(11.5,0j,np.nan,0j)
            self.assertFalse(m.errors)
            m.step(12.,0j,2.,0j)
            self.assertEqual(len(m.errors),1)
            m.step(12.5,0j,3.,0j)
            self.assertEqual(len(m.errors),1)
        np.testing.assert_allclose(items[0][:2],items[1][:2])
        with self.assertRaises(ValueError):Controller(0.,0j,'illegal')

    def test_policy_control(self):
        from . import controller
        self.assertEqual(controller.lock(),read('controller_lock'))
        ref=read('combined')['scores']
        for g,s in read('controller')['scores'].items():
            self.assertEqual(s['combined'],ref[g]['combined'])
            for k,r in s.items():
                self.assertEqual(r['floor_count'],s['combined']['floor_count'])
                self.assertEqual(r['references'],s['combined']['references'])

    def test_optional_display(self):
        from .adapter import AdaptiveTracker
        from .controller import steer
        from walking_signal.screen import smooth
        m=model(AdaptiveTracker)
        baseline=model()
        out=[]
        targets=[]
        steps=[]
        path=[]
        for i in range(20):
            tick=.5*(i+1)
            state=np.array([float(i%5)*2,0.,0. if i<14 else 1.])
            if i==10:state[0]=np.nan
            params=(tick,state,.25j,np.zeros(m.base.width-12),False,np.zeros(88),
                    0.,False,1000.,True,np.zeros(m.n),np.zeros(m.rescue.size))
            out.append(m.step(*params))
            np.testing.assert_allclose(m.original,baseline.step(*params))
            path.append(state)
            targets.append(complex(*state[:2]))
            steps.append(m.history[-1][1])
        q=dict(t=np.arange(1,21)/2.,prior=np.stack(path),start=[0.],ref=np.asarray(0j),v=np.array(steps))
        expected=smooth(q,steer(q,np.array(targets),'adaptive'))
        np.testing.assert_allclose(out,expected,rtol=0.,atol=1.e-6)
