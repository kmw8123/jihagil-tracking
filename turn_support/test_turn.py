"""Synthetic replay and fixed aggregate checks; no private data required."""
from pathlib import Path
import json
import hashlib
import unittest
import numpy as np
from .turn import heading
from .live import Assist
from .coast import Coast,advance,correction as coast
from .lag import apply,fields
from .damped import Rate,correction as damp
from .pace import correction as pace


def sample():
    v=np.r_[np.ones(12)*.7,np.ones(14)*.6j,np.zeros(6),np.ones(12)*-.6j]
    pos=np.cumsum(v)
    z=pos.copy()
    z[7:25]+=.7
    z[20]+=35.
    z[28:]+=.9j
    view=np.c_[pos.real,pos.imag,np.arange(len(v))>=23]
    return view,v,z


class TestTurn(unittest.TestCase):
    def test_straight_stop_and_return(self):
        self.assertFalse((heading(np.ones(20))[0]<=20).any())
        self.assertFalse((heading(np.zeros(20))[0]<=20).any())
        # A 90 degree turn is detectable after sufficient new displacement.
        age,_=heading(np.r_[np.ones(10),1j*np.ones(26)])
        self.assertFalse((age[:10]==0).any())
        self.assertEqual(age[12],0)
        self.assertEqual(age[-1],22)
        # Random changes below the walking threshold do not become turns.
        self.assertFalse((heading(np.r_[np.ones(8),1j*np.full(5,.1)])[0]==0).any())

    def test_invalid(self):
        for a in ([],[1.,np.inf],np.zeros((4,2))):
            with self.assertRaises(ValueError):heading(a)
        s,v,z=sample()
        with self.assertRaises(ValueError):fields(s,v,z[:-1])
        z[10]=np.nan
        with self.assertRaises(ValueError):fields(s,v,z)
        with self.assertRaises(ValueError):Rate(np.inf)

    def test_isolated_jump_and_level_reset(self):
        s,v,z=sample()
        raw=fields(s,v,z)
        for a in raw.values():
            self.assertEqual(a[20],0j)
            self.assertFalse(a[23:25].any())
        self.assertTrue((abs(raw['stable'][9:12])>.1).all())

    def test_causal_rate_limit(self):
        s,v,z=sample()
        for method in (apply,damp,pace,coast):
            trial=method(s,v,z,0j)
            first=method(s[:21],v[:21],z[:21],0j)
            for k,p in trial.items():
                np.testing.assert_allclose(p[:21],first[k],rtol=0.,atol=1.e-9)
                np.testing.assert_array_equal(p[:,2],s[:,2])
                self.assertLessEqual(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).max(),1.500001)

    def test_no_lag_on_perfect_imu(self):
        s,v,z=sample()
        for method in (apply,damp,pace):
            for p in method(s,v,np.cumsum(v),0j).values():
                np.testing.assert_allclose(p,s,atol=1.e-9)

    def test_stream_agrees(self):
        rng=np.random.default_rng(573)
        v=rng.normal(size=(200,2))@np.array([.7,.7j])
        p=np.cumsum(.8*v)
        s=np.c_[p.real,p.imag,np.arange(len(v))//35]
        z=p+np.sin(np.arange(len(v))/5.)*2.5+.4j
        a=Assist(0j)
        actual=np.array([a.step(*row) for row in zip(s,v,z,strict=True)])
        np.testing.assert_allclose(actual,damp(s,v,z,0j)['ahead'],rtol=0.,atol=1.e-9)
        with self.assertRaises(ValueError):a.step(s[0],1.,np.nan)

    def test_streaming_and_invalid(self):
        s,v,z=sample()
        for policy in ('half','assisted','course'):
            c=Coast(0j,policy)
            q=np.array([c.step(a,b,t) for a,b,t in zip(s,v,z,strict=True)])
            np.testing.assert_allclose(advance(s,v,z,0j,policy),q)
            with self.assertRaises(ValueError):c.step(s[0],np.nan,0j)
        with self.assertRaises(ValueError):Coast(0j,'unknown')
        with self.assertRaises(ValueError):advance(s,v[:-1],z,0j)


class TestAggregate(unittest.TestCase):
    root=Path(__file__).parent

    def read(self,path):return json.loads((self.root/path).read_text('utf8'))

    def test_frozen(self):
        baseline=self.read('../route_lattice/joint.json')
        expected=self.read('audit.json')
        for name in ('validation','damped','pace','coast'):
            for mode,row in self.read(name+'.json').items():
                ref='ramp_floor' if mode=='full' else 'ramp'
                self.assertEqual(row['motion']['prior'],baseline[mode]['motion'][ref])
                for k,v in row['scores']['all'].items():
                    self.assertEqual(v['references'],691)
                    self.assertEqual(v['pass5']-expected[mode]['all']['pass5'],v['gain']-v['loss'])
                    self.assertEqual(v['floor_count'],expected[mode]['all']['floor'])
                    self.assertEqual(v['jumps_over_3m'],0)
                    self.assertEqual(row['costs'][k]['ticks'],56533)
                    parts=('turn','after','rest')
                    self.assertEqual(sum(row['by_group'][a][k]['pass5'] for a in parts),v['pass5'])
                    for a in parts:
                        self.assertEqual(row['by_group'][a][k]['references'],expected[mode][a]['n'])

    def test_turns(self):
        data=self.read('audit.json')
        for key,n,hit,late in [('full',118,105,3),('sparse',120,93,7),('none',120,86,11)]:
            r=data[key]['turn']
            self.assertEqual((r['n'],r['pass5'],r['late']),(n,hit,late))
            for row in data[key].values():
                self.assertEqual(row['n'],row['pass5']+row['xy_only']+row['floor_only']+row['both'])
                self.assertEqual(row['xy_only'],row['late']+row['miss'])
                self.assertEqual(row['target']-row['pass5'],row['late']-row['early'])

    def test_reachability(self):
        data=self.read('audit.json')
        for mode,r in self.read('bound.json').items():
            for a in r.values():
                self.assertLessEqual(a['count'],data[mode]['all']['late'])
                self.assertLessEqual(a['reachable_and_target'],a['reachable'])
                self.assertLessEqual(a['reachable_and_target'],a['prior_target'])
                self.assertLessEqual(a['turn_reachable'],a['turn'])

    def test_hashes(self):
        for name,digest in self.read('lock.json').items():
            raw=(self.root.parent/name).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(raw).hexdigest(),digest,name)


if __name__=='__main__':unittest.main()
