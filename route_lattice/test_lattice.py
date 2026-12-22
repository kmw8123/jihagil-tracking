"""Pure synthetic invariants and frozen-report checks for a clean repository."""
import json
import unittest
import numpy as np
from .path import context,extract,MAXLEN,BEAMS
from .live import Live
from .bank import Tracker,proposals
from .train import HERE,load,checksum,Atlas
from .predict import propose
from .supplement import interior
from gap_control.adaptive import replay
from . import train,predict,supplement,validate,compare,stream,diagnose


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def sample(n=88):
    r=np.random.default_rng(1024)
    pts=np.c_[r.uniform(-12.,12.,(32,2)),np.arange(32)%2]
    wifi=r.uniform(0,1,(32,20)).astype('f4')
    wifi/=np.linalg.norm(wifi,axis=1,keepdims=True)
    atlas=Atlas(dict(pts=pts,keys=np.arange(20),wifi=wifi,nm=np.ones(32)*7.,nr=np.ones(32)*6.,
                mag=r.normal(35.,5.,(32,3)),dev=np.ones((32,3))*4.))
    active=r.normal(size=n)*.25+1j*r.normal(size=n)*.24
    pos=np.cumsum(active)
    level=np.r_[np.zeros(n-15),np.ones(15)]
    p=r.exponential(.04,(n,len(pts)))
    p/=p.sum(1,keepdims=True)
    d=dict(pts=pts,active=active,prior=np.c_[pos.real,pos.imag,level],p=p,
        z=pos+1.+1j*1.4,take=np.zeros(n,bool),t=np.arange(1,n+1)*.5,ref=np.array(0j),
        start=np.array([0.]),pressure=np.array(False),radio=(np.arange(n)%24)<5)
    o=dict(packet=r.uniform(0.,36.,(n,20)).astype('f4'),field=r.normal(30.,5.,(n,3)).astype('f4'),
           mag=np.ones(n,bool))
    d['take'][17:24]=True
    d['view']=d['prior'].copy()
    return d,o,atlas


def context_for(d,o,a):
    from signal_path.survey import encode
    wifi,radio=encode(o['packet'])
    return context(d['prior'],d['active'],d['pts'],d['p'],dict(o,wifi=wifi,radio=radio),a)


class TestLattice(unittest.TestCase):
    def test_candidate_reset_ignores_displacement_from_old_floor(self):
        d,o,a=sample()
        i=np.array([74,77,85])
        ref=extract(context_for(d,o,a),a,i)
        d['p'][:73]=.0
        d['prior'][:73,:2]=99999.
        d['active'][:73]=55.-12j
        other=extract(context_for(d,o,a),a,i)
        for b,c in zip(ref,other):np.testing.assert_allclose(b,c,atol=.0001,rtol=0.)

    def test_future(self):
        d,o,a=sample()
        i=np.array([0,8,19,32,45])
        ref=extract(context_for(d,o,a),a,i)
        d['active'][46:]=200j
        d['prior'][46:]=np.nan
        d['p'][46:]=0.
        o['packet'][46:]=0.
        o['field'][46:]=400.
        other=extract(context_for(d,o,a),a,i)
        for b,c in zip(ref,other):np.testing.assert_array_equal(b,c)

    def test_missing_signals(self):
        d,o,a=sample()
        d['p'][:]=0.
        o['packet'][:]=0.
        o['mag'][:]=False
        q=propose(d,o,a,load(HERE/'model.npz'))
        self.assertTrue(np.isfinite(q['z']).all())
        self.assertFalse(q['ready'].any())
        np.testing.assert_array_equal(q['w'].sum(1),~d['take'])

    def test_expire(self):
        m=Tracker()
        a=np.array([1.,2.],complex)
        w=np.array([.2,.8])
        for i in range(5):m.step(0,0j,1j,a,w)
        self.assertEqual(m.streak,5)
        m.step(1,0j,1j,a,w)
        self.assertEqual(m.streak,1)
        m.step(1,0j,1j,a,w*0.)
        self.assertEqual(m.streak,0)
        with self.assertRaises(ValueError):m.step(0,0j,1j,a,np.array([2.,2.]))

    def test_real_time_on_synthetic(self):
        d,o,a=sample()
        net=load(HERE/'model.npz')
        q=propose(d,o,a,net)
        p=proposals(d,q)
        expected=replay(dict(d,z=p['blended']),'selective')[0]
        tracker=Live(0.,0j,False,d['pts'],a,net,'blended')
        def args(i):return [d['t'][i],d['prior'][i],d['active'][i],d['z'][i],d['p'][i],
              d['take'][i],d['radio'][i],o['packet'][i],o['field'][i],o['mag'][i]]
        with self.assertRaises(ValueError):tracker.step(*args(1))
        self.assertEqual(len(tracker.rows),0)
        out=np.stack([tracker.step(*args(i)) for i in range(len(d['t']))])
        np.testing.assert_allclose(expected,out,rtol=0.,atol=.001)
        self.assertEqual(len(tracker.rows),MAXLEN)
        self.assertEqual(len(tracker.packets),4)
        self.assertEqual(len(tracker.weight),BEAMS)

    def test_no_interpolation_across_levels(self):
        t=np.arange(1,101)*.5
        v=np.ones(100,complex)*.5
        prior=np.c_[t,0.*t,0.*t]
        args=t,v,prior,np.array([0.,50.]),np.array([0j,50.+0j])
        idx,weak,n=interior(*args,np.zeros(2))
        self.assertEqual(n,1)
        self.assertTrue(((t[idx]>10.)&(t[idx]<40.)).all())
        np.testing.assert_allclose(weak,t[idx])
        self.assertEqual(interior(*args,np.arange(2))[2],0)
        prior[40,2]=1.
        self.assertEqual(interior(*args,np.zeros(2))[2],0)

    def test_public_weights(self):
        self.assertEqual(read('training')['marks'],3958)
        self.assertEqual(read('supplement')['additional'],2561)
        for name,f in [('training','model'),('supplement','supplement')]:
            self.assertEqual(read(name)['hash'],checksum(HERE/(f+'.npz')))
            model=load(HERE/(f+'.npz'))
            self.assertEqual(set(model),{'mean','std','kernel','bias','weight'})
            self.assertEqual(model['kernel'].shape,(78,24))

    def test_locks(self):
        for name,module in [('train',train),('predict',predict),('supplement',supplement),
                            ('validation',validate),('compare',compare),('stream',stream),
                            ('diagnosis',diagnose)]:
            self.assertEqual(module.lock(),read(name+'_lock'))

    def test_all_trajectories(self):
        for mode,correct in [('full',618),('sparse',558),('none',535)]:
            for tag in ('validation','compare'):
                r=read(tag)[mode]
                row=r['scores']['all']
                self.assertEqual(row['prior']['pass5'],correct)
                for k,v in row.items():
                    self.assertEqual(v['references'],691)
                    self.assertEqual(v['floor_count'],row['prior']['floor_count'])
                    self.assertEqual(v['jumps_over_3m'],0)
                    self.assertEqual(correct+v['gain']-v['loss'],v['pass5'])
                    if tag=='validation':
                        self.assertEqual(read('diagnosis')[mode]['all'][k+'_screen'],v['pass5'])
            self.assertEqual(read('prediction')[mode]['ticks'],56533)
            self.assertLessEqual(read('stream')[mode]['max_m'],.001)
        self.assertEqual(read('prediction')['none']['with_fingerprint'],0)

    def test_joint_stage_order(self):
        from .joint import LocalMix
        m=LocalMix()
        self.assertEqual(m.step(0.,0j,4j,False)[0],0j)
        for _ in range(18):a=m.step(0.,0j,4j,False)
        self.assertAlmostEqual(a[0],1.6j)
        self.assertEqual(m.step(0.,0j,10j,False)[0],0j)
        self.assertEqual(m.step(0.,0j,3j,True)[0],0j)
        self.assertEqual(m.step(1.,0j,3j,False)[0],0j)

    def test_floor_needs_route_and_direction(self):
        from .level import DisplayFloor
        from landing_context.model import make_bank
        bank=make_bank([(0,1,0j,4+0j,40,20,3.5)])
        def replay(bank,sign):
            m=DisplayFloor(bank)
            result=[]
            for j in range(270):
                b=np.array([0.,.75,.01])
                result.append(m.step(np.array([j*.1,0.,0.]),.5,True,sign,
                  np.array([0.,0.,.9]),b,b,b,b))
            self.assertEqual(len(m.walk),193)
            self.assertEqual(len(m.recent),32)
            return np.array(result)
        self.assertFalse(replay(make_bank([]),1).any())
        self.assertFalse(replay(bank,-1).any())
        y=replay(bank,1)
        self.assertTrue(y.any())
        self.assertLessEqual(int(y.sum()),60)
        self.assertFalse(y[:24].any())

    def test_playback_and_joint_results(self):
        from . import joint,check_level,playback,audit
        for tag,module in [('joint',joint),('level',check_level),('playback',playback),('audit',audit)]:
            self.assertEqual(module.lock(),read(tag+'_lock'))
        reports=read('joint')
        view=read('playback')
        self.assertEqual(view['full']['enabled'],12)
        self.assertEqual(view['full']['changed'],read('level')['edits']['ramp'])
        self.assertEqual(read('level')['ticks'],15101)
        for mode,m in reports.items():
            k='ramp_floor' if mode=='full' else 'ramp'
            v=m['scores']['all'][k]
            actual=read('audit')[mode]
            self.assertEqual(v['pass5'],actual['all']['pass5'])
            self.assertEqual(v['pass3'],actual['all']['pass3'])
            self.assertEqual(v['changes_joint'],actual['change']['pass5'])
            self.assertEqual(v['wrong_xy_only'],actual['wrong_xy']['count'])
            self.assertEqual(v['gain'],actual['recovered']['count'])
            self.assertEqual(v['loss'],actual['new_error']['count'])
            self.assertEqual(v['pass5'],{'full':625,'sparse':560,'none':536}[mode])
            self.assertEqual(v['jumps_over_3m'],0)
            self.assertLessEqual(m['motion'][k]['ratio'],1.25)
            self.assertLessEqual(m['motion'][k]['reverse_pct'],2.)
            self.assertLessEqual(view[mode]['max_m'],.001)
            if mode!='full':self.assertEqual(view[mode]['enabled'],0)
