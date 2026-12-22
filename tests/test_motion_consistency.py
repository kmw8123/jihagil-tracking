"""Synthetic regression suite for heading retrieval, transport and bounded displays."""
import unittest
import json
from pathlib import Path
import numpy as np
from stride_field.signature import profile
from stride_field.merge import align
from motion_consistency.shape import local,rotation,match
from motion_consistency.align import combine,corrected,course
from motion_consistency.control import path,pos
from motion_consistency.live import Matcher
from motion_consistency import difference
from motion_consistency.diagnose import split
from motion_consistency.filter import apply
from motion_consistency.bounded import project,Bounded,apply as smooth,POLICIES
from motion_consistency.conflict import METHODS,Guard,guarded


def readings(n=94):
    rng=np.random.default_rng(18)
    v=.6*np.exp(1j*np.cumsum(.16*rng.normal(size=n)))
    mag=rng.normal(size=(n,3))*3.+[46.,8.,33.]
    return v,np.ones(n),mag,np.ones(n,bool)


def display(n=180):
    rng=np.random.default_rng(38)
    v,f,_,_=readings(n)
    f[n//2:]=2
    z=np.cumsum(v+.24*(rng.normal(size=n)+1j*rng.normal(size=n)))
    return dict(screen=np.c_[z.real,z.imag,f],level=f,active=v,take=np.zeros(n,bool))


class Score:
    def predict(self,x):
        return np.exp(-x[:,29])


class Shapes(unittest.TestCase):
    def test_rotation_does_not_remove_the_same_candidate(self):
        v,f,m,ok=readings()
        b=local(profile(v,f,m,ok))
        a=local(profile(1j*v,f,m,ok))
        np.testing.assert_allclose(a['emb'],b['emb'],atol=1.e-6,rtol=0.)
        _,rot=rotation(a,b,np.arange(len(v))[:,None])
        np.testing.assert_allclose(rot[a['ready']],-1j,atol=1.e-5)

    def test_fixed_length_retains_the_first_nine_field_terms(self):
        q=profile(*readings())
        np.testing.assert_array_equal(local(q)['emb'][:,:135],q['emb'][:,:135])
        self.assertTrue(np.isfinite(local(q)['emb']).all())

    def test_rotating_motion_returns_signed_reference_angle(self):
        x=np.zeros(3,complex)
        q=dict(z=np.zeros((3,1),complex),route=np.ones((3,1)),
               turn=np.array([[np.exp(.4j)],[np.exp(-.4j)],[-1.]]))
        np.testing.assert_allclose(course(q,x),np.exp(1j*np.array([.32,-.32,0.])),atol=1.e-6)

    def test_unknown_floor_or_invalid_magnet_cannot_vote(self):
        data=readings()
        bank=local(profile(*data))
        bank.update(z=np.arange(len(data[0]))+0j,mirror=np.zeros(len(data[0])),weight=np.ones(len(data[0])))
        v,f,m,ok=readings()
        f[:29]=np.nan
        ok[29:]=False
        b=match(local(profile(v,f,m,ok)),bank,Score())
        self.assertFalse(b['route'].any())

    def test_limited_memory_retrieval_no_lookahead(self):
        v,f,m,ok=readings()
        bank=local(profile(v,f,m,ok))
        bank.update(z=np.cumsum(v),mirror=np.zeros_like(f),weight=np.ones_like(f))
        rows=match(local(profile(v,f,m,ok)),bank,Score())
        live=Matcher(bank,Score())
        for i,t in enumerate(zip(v,f,m,ok)):
            row=live.step(*t)
            for k in ('route','turn','z'):
                np.testing.assert_allclose(rows[k][i],row[k],atol=1.e-5)
        self.assertEqual(len(live.buffer),64)

    def test_no_angle_equals_the_standard_time_alignment(self):
        v,f,m,ok=readings()
        f[37:]=2
        z=np.cumsum(v)[:,None]
        q=dict(v=v,level=f,z=z,route=np.ones(z.shape),turn=np.ones_like(z))
        a=align(q,'route')
        b=corrected(q)
        for k in a:
            np.testing.assert_allclose(a[k],b[k],atol=1.e-5)
        self.assertFalse(b['ok'][37])
        self.assertTrue(b['ok'][-1])

    def test_combined_confidence_is_not_multiplied(self):
        a=dict(position=np.array([1j,1j]),confidence=np.array([.85,.8]),ok=np.ones(2,bool),level=np.zeros(2))
        b=dict(a,position=np.array([1j,30j]),confidence=np.array([.85,.85]))
        c=combine(a,b)
        np.testing.assert_allclose(c['position'],1j)
        np.testing.assert_allclose(c['confidence'],a['confidence'])
        with self.assertRaises(ValueError):
            combine(a,dict(b,level=np.ones(2)))

    def test_development_only(self):
        with self.assertRaises(ValueError):
            path(('2022','test',0),'fast')

    def test_error_decomposition(self):
        v=np.array([8j,15.,8.,1j+7.])
        z=np.full(4,8.+0j)
        start=np.array([0j,0j,7j,0j])
        a,b,c,angular,radial=split(start,v,z)
        np.testing.assert_allclose(angular**2+radial**2,abs(v-z)**2,atol=1.e-6)
        self.assertTrue(a[0] and not b[0] and b[1] and not a[1] and c[2])


class Motion(unittest.TestCase):
    def test_projection_matches_both_constraints(self):
        rng=np.random.default_rng(14)
        for radius in (.6,1.):
            for _ in range(250):
                v=complex(rng.normal(),rng.normal())*4.
                x=rng.uniform(0,1.5+radius)*np.exp(1j*rng.uniform(-4.,4.))
                r=project(v,0j,x,radius)
                self.assertLessEqual(abs(r),1.500001)
                self.assertLessEqual(abs(r-x),radius+.000001)
                # Compare with feasible points on a sampled circumference.
                phase=np.exp(1j*np.linspace(0,np.pi*2,600))
                for q in (phase*1.5,x+radius*phase):
                    feasible=q[(abs(q)<=1.500001)&(abs(q-x)<=radius+.000001)]
                    if len(feasible):
                        self.assertLessEqual(abs(r-v),min(abs(feasible-v))+.000001)
        self.assertAlmostEqual(project(50j,0j,2.5,1.),1.5)

    def test_projection_invalid_input(self):
        for invalid in (np.nan,5.):
            with self.assertRaises(ValueError):
                project(0.,0.,invalid,1.)

    def test_all_displays_are_causal_and_do_not_change_floor(self):
        w=display()
        for f,keys in [(apply,('trend','mean','brake')),(smooth,POLICIES),(lambda d,k:guarded(d,k)[0],METHODS)]:
            for key in keys:
                v=f(w,w['screen'],key) if f==apply else f(w,key)
                cut={k:q[:123] for k,q in w.items()}
                a=f(cut,cut['screen'],key) if f==apply else f(cut,key)
                np.testing.assert_array_equal(v[:123],a)
                np.testing.assert_array_equal(v[:,2],w['level'])
                self.assertLessEqual(np.max(abs(np.diff(pos(v)))),1.500001)
                if f!=apply:
                    self.assertLessEqual(np.max(abs(pos(v)-pos(w['screen']))),1.000001)

    def test_known_u_turn_and_straight_motion(self):
        for key in METHODS:
            state=Guard(key)
            for x,v in [(0.,0.),(.7,.7),(1.4,.7),(.7,-.7),(0.,-.7)]:
                self.assertAlmostEqual(state.step((x,0.,1.),v,False)[0],x)
            self.assertEqual(state.events,0)

    def test_unsupported_jump_and_persistent_confirmation(self):
        state=Guard('both')
        state.step((0.,0.,1.),0.,False)
        state.step((.8,0.,1.),.8,False)
        self.assertGreater(state.step((0.,0.,1.),.8,False)[0],0.)
        self.assertEqual(state.events,1)
        state.step((-.5,0.,1.),.8,False)
        self.assertEqual(state.events,1)

    def test_missing_display_and_teleport_reset(self):
        for ctrl in (Guard().step,Bounded().update):
            ctrl((1.,0.,1.),0.,False)
            self.assertTrue(np.isnan(ctrl((np.nan,0.,1.),0.,False)[0]))
            self.assertEqual(ctrl((50.,0.,2.),0.,False)[0],50.)
            with self.assertRaises(ValueError):
                ctrl((50.,0.,2.),np.nan,False)

    def test_identical_stream_passes_without_a_change(self):
        w=display()
        for policy in difference.POLICIES:
            out=difference.apply(w,w['screen'],policy)
            np.testing.assert_allclose(out,w['screen'],atol=1.e-8)

    def test_disagreement_cleared_on_next_floor_and_signal_loss(self):
        for policy in difference.POLICIES:
            c=difference.Difference(policy)
            for i in range(5):
                c.step((1.,0.,1.),(1.6,0.,1.),False)
            self.assertEqual(c.step((1.,0.,2.),(1.,0.,2.),False),(1.,0.,2.))
            self.assertEqual(c.step((1.,0.,2.),(1.,0.,2.),False),(1.,0.,2.))
            c.step((1.,0.,2.),(1.6,0.,2.),True)
            self.assertEqual(c.step((1.,0.,2.),(1.,0.,2.),False),(1.,0.,2.))

    def test_disagreement_without_future_or_coordinates(self):
        w=display()
        base=w['screen'].copy()
        base[:,1]+=np.sin(np.arange(len(base))*.21)*3.
        offset=np.array([170.,-60.,0.])
        for policy in difference.POLICIES:
            normal=difference.apply(w,base,policy)
            other=difference.apply(dict(w,screen=w['screen']+offset),base+offset,policy)
            np.testing.assert_allclose(other,normal+offset,atol=1.e-7,rtol=0.)
            z=difference.apply({k:v[:105] for k,v in w.items()},base[:105],policy)
            np.testing.assert_array_equal(z,normal[:105])
            self.assertLessEqual(np.max(abs(np.diff(pos(normal)))),1.500001)


class PublishedEvidence(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).resolve().parents[1]/'motion_consistency'/'metrics.json'
        self.r=json.loads(path.read_text('utf8'))

    def test_mode_oracle_is_not_a_measured_accuracy(self):
        c=self.r['overlap']['total']
        self.assertEqual(c['n'],691)
        self.assertEqual(c['fast']+c['recover_all']+c['floor_can_change'],c['any_mode'])
        self.assertGreaterEqual(c['any_xy'],c['any_mode'])
        for key in c:
            self.assertEqual(c[key],sum(s[key] for s in self.r['overlap']['sites'].values()))
        cases=self.r['sources']['counts']
        self.assertEqual(c['missed_on_all'],cases['n'])
        self.assertLessEqual(cases['evidence_at_least_two'],cases['evidence_early'])
        self.assertLessEqual(cases['evidence_early'],cases['evidence_last_12s'])

    def test_paired_baselines_and_direction_partition(self):
        for arm,b in self.r['evaluation']['diagnosis']['modes'].items():
            c=b['failures']
            self.assertEqual(c['xy_only']+c['floor']+b['score']['pass5'],691)
            self.assertEqual(c['long_same'],sum(c['display_'+k] for k in
                ('direction_only','length_only','both_work','neither')))
            for name in ('paired','evaluation','guard','followup'):
                entry=self.r[name]['modes'][arm]
                self.assertEqual(entry['scores']['baseline'],b['score'])
                for key,r in entry['scores'].items():
                    self.assertEqual(r['floor_count'],b['score']['floor_count'])
                    self.assertEqual(entry['motion'][key]['ticks'],56533)
                    for m in ('3','5'):
                        v=r['vs_baseline'][m+'m']
                        self.assertEqual(b['score']['pass'+m]+v['gain']-v['loss'],r['pass'+m])

    def test_online_corresponds_to_the_assessed_method(self):
        stream=self.r['stream']
        self.assertEqual(stream['scores'],self.r['paired']['modes']['full']['scores']['linear'])
        self.assertEqual(stream['motion'],self.r['paired']['modes']['full']['motion']['linear'])
        self.assertLess(stream['worst'],1.e-5)
        self.assertGreater(stream['changed'],0)
        self.assertEqual(self.r['verified']['score_mismatches'],0)
        self.assertEqual(self.r['evaluation']['training']['model'],self.r['verified']['model'])


if __name__=='__main__':
    unittest.main()
