"""Offline checks with artificial coordinates and aggregate results."""
from pathlib import Path
import json
import unittest
import numpy as np
from .screen import Follow,confidence,display,replay,MAX_STEP,POLICIES


HERE=Path(__file__).resolve().parent


def read(path):return json.loads(path.read_text('utf8'))


def sample(n=128):
    v=np.ones(n,complex)*.65
    v[30:58]*=1j
    v[58:85]*=-1.
    v[85:]=0j
    z=np.cumsum(v)
    z[18]+=19j
    z[86:93]-=18j
    z[-2:]+=2.
    floor=np.zeros(len(z))
    floor[60:]=1.
    d=dict(start=np.array([0.]),t=(np.arange(n)+1)*.5,active=v,ref=np.array(0j),
           pressure=np.array(True),prior=np.c_[z.real,z.imag,floor],
           take=np.zeros(n,bool),radio=np.arange(n)<35)
    q=dict(z=np.column_stack((z,z+7.)),w=np.tile([.8,.2],(n,1)))
    return d,q,z


class TestMotion(unittest.TestCase):
    def test_no_effect_without_disagreement(self):
        d,q,z=sample()
        z=np.cumsum(d['active'])
        for p in replay(d,q,z).values():
            np.testing.assert_allclose(p[:,0]+1j*p[:,1],z,atol=1.e-9)

    def test_high_support_vs_ambiguous(self):
        high=Follow(0.,0j,'release')
        low=Follow(0.,0j,'release')
        a=high.step(.5,1.,0j,4j,0j,False,.9,.1)
        b=low.step(.5,1.,0j,4j,0j,False,.12,.1)
        self.assertEqual(abs(a),MAX_STEP)
        self.assertEqual(abs(b),0.)
        blocked=Follow(0.,0j,'release')
        self.assertEqual(blocked.step(.5,1.,0j,4j,0j,True,.9,.1),0j)

    def test_reversal_braking(self):
        def two(policy):
            f=Follow(0.,0j,policy)
            first=f.step(.5,1.,.2,1.,1.,False,0.,0.)
            second=f.step(1.,1.,.2,0.,0.,False,0.,0.)
            return abs(second-first)
        self.assertLess(two('momentum'),two('release'))

    def test_causal(self):
        d,q,z=sample()
        paths=replay(d,q,z)
        z[51:]=1000.
        d['active'][51:]+=10j
        q['w'][51:]=0.
        d['prior'][51:,2]=17.
        for k,v in replay(d,q,z).items():np.testing.assert_array_equal(paths[k][:51],v[:51])

    def test_clock_floor_reset(self):
        f=Follow(0.,0j,'adaptive')
        self.assertTrue(np.isfinite(f.step(.5,1.,1.,1.,1.,False,.9,.7)))
        with self.assertRaises(ValueError):f.step(1.5,1.,1.,1.,1.,False,.9,.7)
        self.assertFalse(np.isfinite(f.step(1.,np.nan,1.,np.nan,np.nan,True,0.,0.)))
        self.assertEqual(f.trust,0.)
        self.assertIsNone(f.target)
        self.assertEqual(f.step(1.5,2.,0.,1.,1.,False,0.,0.),1.)

    def test_safety_and_shape(self):
        d,q,z=sample()
        paths=replay(d,q,z)
        for k in POLICIES:
            v=display(d,q,z,k)
            self.assertEqual(v.shape,(len(z),3))
            np.testing.assert_array_equal(v,paths[k])
            np.testing.assert_array_equal(v[:,2],paths['prior'][:,2])
            self.assertLessEqual(abs(np.diff(v[:,0]+1j*v[:,1])).max(),MAX_STEP+1.e-8)
        with self.assertRaises(ValueError):display(d,q,z,'unknown')
        with self.assertRaises(ValueError):display(d,q,z[:-1])

    def test_bad_probabilities(self):
        p=np.array([2j,1.])
        for w in (np.array([.3,2.]),np.array([-.1,1.1]),np.array([1.,np.nan]),np.ones(3)):
            with self.assertRaises(ValueError):confidence(1j,3j,p,w)
        self.assertEqual(confidence(1j,3j,p,np.zeros(2)),(0.,0.))

    def test_equivariance(self):
        d,q,z=sample()
        base=display(d,q,z)
        rotation=np.exp(1.7j)
        offset=8.-6.j
        d['ref']=np.array(offset)
        d['active']*=rotation
        q['z']=q['z']*rotation+offset
        other=display(d,q,z*rotation+offset)
        np.testing.assert_allclose((base[:,0]+1j*base[:,1])*rotation+offset,
                                   other[:,0]+1j*other[:,1],atol=1.e-8)


class TestTotals(unittest.TestCase):
    def test_match_reference(self):
        summary=read(HERE/'validation.json')
        reference=read(HERE.parent/'route_lattice'/'joint.json')
        for mode in ('full','sparse','none'):
            k='ramp_floor' if mode=='full' else 'ramp'
            for group,s in summary[mode]['scores'].items():
                for key in ('pass5','pass3','changes_joint','floor_count','p90_m'):
                    self.assertEqual(s['prior'][key],reference[mode]['scores'][group][k][key])
            for key,s in summary[mode]['scores']['all'].items():
                self.assertEqual(s['references'],691)
                self.assertEqual(s['jumps_over_3m'],0)
                self.assertEqual(summary[mode]['lag'][key]['over_cap'],0)
                self.assertEqual(summary[mode]['route_costs'][key]['routes'],25)
                self.assertEqual(s['pass5'],summary[mode]['scores']['all']['prior']['pass5']+s['gain']-s['loss'])

    def test_replay(self):
        sample=read(HERE/'sample.json')
        for k in ('full','sparse','none'):
            self.assertGreaterEqual(sample[k]['ticks'],1200)
            self.assertLessEqual(sample[k]['max_m'],.001)
        self.assertEqual(sample['full']['floor_enabled'],1)
        self.assertEqual(sample['none']['floor_enabled']+sample['sparse']['floor_enabled'],0)


class TestBounded(unittest.TestCase):
    def test_offset_limit(self):
        from .gentle import Gentle
        g=Gentle(0.,0j)
        for i in range(16):
            previous=g.offset
            g.step((i+1)*.5,1.,.6,30j*(-1 if i>8 else 1),1.,False,.9,.05)
            self.assertLessEqual(abs(g.offset-previous),.25+1.e-9)
            self.assertLessEqual(abs(g.offset),1.+1.e-9)

    def test_along_ignores_lateral_signal(self):
        from .gentle import Gentle
        g=Gentle(0.,0j,'along')
        g.step(.5,1.,1.,1.+5j,1.,False,.9,.05)
        self.assertEqual(g.offset,0j)

    def test_reach_totals(self):
        a=read(HERE/'reach.json')
        report=read(HERE/'second.json')
        for k in ('full','sparse','none'):
            self.assertEqual(a[k]['late'],report[k]['lag']['prior']['late'])
            self.assertEqual(a[k]['bad_target'],report[k]['lag']['prior']['old_target_fail'])
            for key in report[k]['scores']['all']:
                self.assertEqual(report[k]['scores']['all'][key]['jumps_over_3m'],0)
                self.assertEqual(report[k]['lag'][key]['over_cap'],0)

    def test_joint_candidate(self):
        from .gentle import display
        results=read(HERE/'second.json')
        for mode,n,m,won,lost in [('full',626,549,1,0),('sparse',562,500,2,0),('none',536,488,1,1)]:
            table=results[mode]['scores']['all']['along']
            self.assertEqual((table['pass5'],table['pass3'],table['gain'],table['loss']),(n,m,won,lost))
            self.assertEqual(results[mode]['lag']['along']['fixed_late'],1)
            self.assertLess(results[mode]['motion']['along']['reverse_pct'],
                            results[mode]['motion']['prior']['reverse_pct'])
        d,q,z=sample()
        ref=display(d,q,z,'along')
        z[55:]+=100.
        np.testing.assert_allclose(display(d,q,z,'along')[:55],ref[:55])

    def test_momentum_frozen(self):
        d=read(HERE/'validation.json')
        for k,n,late in [('full',625,15),('sparse',560,42),('none',536,49)]:
            self.assertEqual(d[k]['scores']['all']['momentum']['pass5'],n)
            self.assertEqual(d[k]['lag']['momentum']['late'],late)
            self.assertEqual(d[k]['routes']['momentum']['unchanged'],25)
            self.assertLess(d[k]['motion']['momentum']['reverse_pct'],d[k]['motion']['prior']['reverse_pct'])


if __name__=='__main__':unittest.main()
