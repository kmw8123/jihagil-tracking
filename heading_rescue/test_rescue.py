"""Synthetic and aggregate tests, no recordings required."""
import json
import unittest
import numpy as np
from .model import register,relative
from .validate import HERE,one,lock,held


def load(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class Registration(unittest.TestCase):
    def motion(self):
        step=np.full(110,.58+0j)
        step[48:]=.58j
        true=np.cumsum(step)+10.+9j
        return (step*np.exp(2.2j),true,np.ones(len(step),bool),np.zeros(len(step),int))

    def test_turn_and_unknown_initial_heading(self):
        v,true,ok,start=self.motion()
        z,usable,d=register(v,true,ok,start)
        np.testing.assert_allclose(z[24:],true[24:],rtol=0.,atol=1.e-8)
        self.assertTrue(usable.all())
        np.testing.assert_allclose(d[24:],v[24:]*np.exp(-2.2j),rtol=0.,atol=1.e-8)
        z2,ok2,d2=register(v*1j,true,ok,start)
        np.testing.assert_allclose(z2,z,rtol=0.,atol=1.e-8)
        np.testing.assert_allclose(d2,d,rtol=0.,atol=1.e-8)
        np.testing.assert_array_equal(usable,ok2)

    def test_bridge_short_gap_reject_long_gap_and_bad_anchor(self):
        v,true,ok,start=self.motion()
        observed=true.copy()
        observed[61]+=120j
        ok[64:86]=False
        observed[~ok]=np.nan
        z,usable,d=register(v,observed,ok,start)
        self.assertLess(abs(z[61]-true[61]),1.)
        self.assertTrue(usable[72])
        self.assertLess(abs(z[72]-true[72]),1.)
        self.assertFalse(usable[82])
        self.assertEqual(d[82],0j)

    def test_prefix_and_floor_reset(self):
        v,true,ok,start=self.motion()
        start[70:]=70
        ok[70:74]=False
        a=register(v,true,ok,start)
        for n in (1,18,45,66,75,99):
            for q,target in zip(register(v[:n],true[:n],ok[:n],start[:n]),a,strict=True):
                np.testing.assert_allclose(q,target[:n],rtol=0.,atol=1.e-8)
        true[:70]+=200.
        v[:70]*=-1j
        b=register(v,true,ok,start)
        self.assertFalse(b[1][70:74].any())
        for left,right in zip(a,b,strict=True):
            np.testing.assert_allclose(left[70:],right[70:],rtol=0.,atol=1.e-8)

    def test_missing_everywhere_is_stationary_and_finite(self):
        v,true,ok,start=self.motion()
        reg=register(v,true,~ok,start)
        self.assertFalse(reg[1].any())
        ref=3.+4j
        q=dict(t=.5*np.arange(1,len(v)+1),ref=np.array(ref),start=[0.],
               prior=np.zeros((len(v),3)),v=v)
        a=held(q,reg)
        np.testing.assert_array_equal(a,np.tile([3.,4.,0.],(len(v),1)))

    def test_motion_and_rejections(self):
        np.testing.assert_allclose(relative([0.,np.pi/2,0.],[1.,2.,0.]),[1.,2j,0.],atol=1.e-8)
        for args in (([1.],[1.,1.]),([np.inf],[1.]),([0.],[-1.])):
            with self.assertRaises(ValueError):relative(*args)
        v,z,ok,start=self.motion()
        with self.assertRaises(ValueError):register(v,z[:-1],ok,start)
        with self.assertRaises(ValueError):register(v,z,ok,start+1)
        with self.assertRaises(ValueError):one(('2022','test',0))

    def test_development_summary(self):
        self.assertEqual(load('lock'),lock())
        r=load('validation')
        self.assertEqual(r['normal']['scores']['all']['prior']['pass5'],595)
        self.assertEqual(r['normal']['without_field']['scores']['prior']['pass5'],2)
        for section in ('normal','heading_removed'):
            s=r[section]
            self.assertEqual(s['with_field']['traces'],62)
            self.assertEqual(s['without_field']['traces'],1)
            for k,q in s['scores']['all'].items():
                self.assertEqual(q['references'],691)
                self.assertEqual(q['floor_count'],675)
                self.assertEqual(q['jumps_over_3m'],0)
                self.assertEqual(q['pass5'],s['scores']['all']['prior']['pass5']+q['gain']-q['loss'])
                self.assertEqual(q['pass5'],sum(s[a]['scores'][k]['pass5'] for a in ('with_field','without_field')))

    def test_bounded_history_loses_no_information(self):
        from .stream import History
        rng=np.random.default_rng(929)
        ticks=147
        turns=rng.uniform(-.3,.3,ticks)
        lengths=rng.uniform(0.,.95,ticks)
        v=relative(turns,lengths)
        z=v.cumsum()+rng.normal(size=ticks)+1j*rng.normal(size=ticks)
        ok=rng.random(ticks)>.25
        level=np.arange(ticks)>=77
        full=register(v,z,ok,np.where(level,77,0))
        stream=History()
        seq=[stream.push(*r) for r in zip(level,turns,lengths,z,ok,strict=True)]
        self.assertEqual(len(stream.rows),49)
        for x,y in zip(full,zip(*seq),strict=True):
            np.testing.assert_allclose(x,y,rtol=0.,atol=1.e-7)
        self.assertEqual(stream.push(np.nan,.1,.5,0j,True),(0j,False,0j))
        self.assertFalse(stream.rows)

    def test_gap_hold_coast_and_floor_boundaries(self):
        from .gap import bridge
        t=np.arange(36)
        pos=(t*.5+5j)
        found=(t==0)|(t==20)
        gyro=np.full(len(t),.5j)
        delta=np.where(found,.5+0j,0j)
        start=np.where(t>=27,27,0)
        hold=bridge(pos,found,delta,gyro,start)
        coast=bridge(pos,found,delta,gyro,start,coast=True)
        np.testing.assert_array_equal(hold[1],(t<=16)|((20<=t)&(t<27)))
        np.testing.assert_array_equal(coast[1],hold[1])
        np.testing.assert_allclose(hold[0][:17],pos[0])
        np.testing.assert_allclose(coast[0][:7],pos[:7])
        np.testing.assert_allclose(coast[0][7:17],pos[6])
        np.testing.assert_array_equal(coast[2][27:],0.)
        for n in (1,6,18,22,30):
            early=bridge(pos[:n],found[:n],delta[:n],gyro[:n],start[:n],coast=True)
            for out,expected in zip(early,coast,strict=True):
                np.testing.assert_allclose(out,expected[:n],atol=1.e-10)

    def test_gap_model_not_affected_by_rotated_fallback(self):
        from .gap import versions
        from .gap_eval import rotate
        v,z,ok,start=self.motion()
        points=np.c_[np.arange(10.),np.ones(10),np.zeros(10)]
        p=np.eye(10)[np.arange(len(v))%10]
        path=np.c_[z.real,z.imag,np.zeros(len(v))]
        other=rotate(dict(prior=path))
        fake=np.c_[other.real,other.imag,path[:,2]]
        a=versions(path,v,points,p)
        b=versions(fake,v*1j,points,p)
        for key in a:
            for left,right in zip(a[key],b[key],strict=True):
                np.testing.assert_allclose(left,right,atol=1.e-7,rtol=0.)

    def test_gap_comparison(self):
        from .gap_eval import lock as gap_lock
        self.assertEqual(load('gap_lock'),gap_lock())
        r=load('gap')
        self.assertEqual(r['normal']['scores']['all']['prior']['pass5'],595)
        for section in ('normal','perturbed_prior'):
            s=r[section]
            self.assertEqual(s['with_field']['traces'],62)
            for key,q in s['scores']['all'].items():
                self.assertEqual(q['floor_count'],675)
                self.assertEqual(q['jumps_over_3m'],0)
                self.assertEqual(q['pass5'],s['scores']['all']['prior']['pass5']+q['gain']-q['loss'])
                self.assertEqual(q['pass5'],sum(s[a]['scores'][key]['pass5'] for a in ('with_field','without_field')))

    def test_live_gap_hold_and_recovery(self):
        from .stream import GapHistory
        from .gap import versions
        from slot_signal.orbit import missing
        n=106
        t=np.arange(n)
        points=np.c_[np.arange(14.)*2.,np.zeros(14),np.repeat([0.,1.],7)]
        rng=np.random.default_rng(211)
        p=rng.uniform(size=(n,len(points)))
        p/=p.sum(axis=1,keepdims=True)
        p[64:76]=0.
        level=(t>=82).astype(float)
        path=np.column_stack([np.zeros((n,2)),level])
        turns=rng.uniform(-.1,.1,n)
        lengths=rng.uniform(.35,.75,n)
        mag=(t==4)|(t==99)
        expected=versions(path,relative(turns,lengths),points,p)['hold']
        take=missing(mag)&expected[1]
        tracker=GapHistory(points)
        vals=[tracker.push(*row) for row in zip(level,turns,lengths,p,mag,strict=True)]
        z,ok,v=map(np.asarray,zip(*vals))
        np.testing.assert_array_equal(take,ok)
        np.testing.assert_allclose(z[take],expected[0][take],atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(v[take],expected[2][take],atol=1.e-7,rtol=0.)
        self.assertEqual(len(tracker.rows),61)

    def test_online_missing_and_invalid_radio(self):
        from .live import RescueRadio
        # Single synthetic tree with a constant six-cell categorical distribution.
        toy={'feature':np.array([-1]),'shape':np.array([1,6]),'keep':np.ones(12,bool),
             'start':np.zeros(1,int),'rowptr':np.array([0,6]),'cls':np.arange(6),
             'votes':np.array([.2,.2,.2,.2,.1,.1])}
        pts=np.c_[np.arange(6.),np.zeros((6,2))]
        radio=RescueRadio((toy,pts),0.)
        e=np.full(3,30.)
        with self.assertRaises(ValueError):radio.step(1.,0.,0.,.5,.5,e,False)
        with self.assertRaises(ValueError):radio.step(.5,0.,0.,.5,.5,e[:2],False)
        self.assertEqual(len(radio.motion),0)
        seen=[]
        for i in range(40):
            _,active,_=radio.step((i+1)*.5,0.,0.,.5,.5,e,i==36)
            seen.append(active)
        self.assertFalse(any(seen[:7]))
        self.assertTrue(all(seen[7:36]))
        self.assertFalse(any(seen[36:]))
        self.assertEqual((len(radio.events),len(radio.motion)),(21,20))

    def test_online_lock(self):
        from .online import lock as online_lock
        self.assertEqual(load('online_lock'),online_lock())
        r=load('online')
        s=load('gap')['normal']['without_field']['scores']['hold']
        self.assertEqual(r['markers'],s['references'])
        self.assertEqual(r['pass5'],s['pass5'])
        self.assertLessEqual(r['max_screen_error'],1.e-5)

    def test_replay_from_observations(self):
        from .replay import lock as replay_lock,replay
        self.assertEqual(load('replay_lock'),replay_lock())
        report=load('replay')
        frozen=load('gap')['normal']
        self.assertEqual(report['records'],63)
        self.assertEqual(report['ticks'],56533)
        self.assertEqual(report['active'],load('online')['active'])
        for name in ('prior','hold'):
            self.assertEqual(report['scores'][name],frozen['scores']['all'][name])
            self.assertEqual(report['routes'][name],frozen['routes'][name])
            self.assertEqual(report['motion'][name],frozen['motion'][name])
        with self.assertRaises(ValueError):replay(('2022','test',0))
