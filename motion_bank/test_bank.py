"""Portable checks for the stateful and batch hypotheses."""
import json
import unittest
import numpy as np
from .prepare import HERE,cache,load,checksum,lock
from .train import signature as fit_lock
from .model import candidates,NAMES,choose,map_gap,learn_scores
from .validate import signature as val_lock,replay
from .live import Live,BUFFER


def fixture():
    r = np.random.default_rng(392)
    t = .5*np.arange(1,126)
    path = np.c_[t+.2*np.sin(t),np.sin(.1*t),np.zeros_like(t)]
    path[53:57] = np.nan
    path[91:,2] = 1.
    d = dict(start=np.zeros(4),ref=np.array(0j),t=t,prior=path,v=.5*np.exp(.15j*np.cos(t)))
    pts = np.c_[r.uniform(0,70,18),r.uniform(-8,8,18),np.arange(18)%2]
    p = r.uniform(size=(len(t),len(pts)))**4
    p /= p.sum(1,keepdims=True)
    grid = (np.ones((2,100,32)),complex(-15,-15),np.arange(2.))
    return d,pts,p,grid


class MotionBank(unittest.TestCase):
    def test_no_evaluation_access(self):
        with self.assertRaises(ValueError):cache('2018','test',0)
        with self.assertRaises(ValueError):cache('2017','train',0)
        with self.assertRaises(ValueError):cache('2019','validation',50)

    def test_trajectory_prefix(self):
        d,z,p,g = fixture()
        full = candidates(d,z,p,g)
        for n in (6,57,74,110):
            earlier = {k:d[k][:n] for k in ('prior','v')}
            short = candidates(earlier,z,p[:n],g)
            for a,b in zip(full,short):np.testing.assert_allclose(a[:n],b)
        ids = np.array([5,22,44,83])
        subset = candidates(d,z,p,g,ids)
        for a,b in zip(full,subset):np.testing.assert_array_equal(a[ids],b)

    def test_no_false_consensus(self):
        d,z,p,g = fixture()
        for q in (np.zeros_like(p),np.tile(p[0],(len(p),1))):
            a,_ = candidates(d,z,q,g)
            np.testing.assert_array_equal(a,np.repeat(a[:,0:1],len(NAMES),axis=1))

    def test_floor_and_gap_reset(self):
        d,z,p,g = fixture()
        a,_ = candidates(d,z,p,g)
        for i in (57,58,59,60,91,92,93,94):
            np.testing.assert_array_equal(a[i],np.full(len(NAMES),a[i,0]))

    def test_no_average_between_distant_paths(self):
        z = np.array([[0j,20.+1j,21.+1j,1j]])
        s = np.array([[1.,1.2,1.1,1.]])
        result = choose(z,s)
        self.assertGreaterEqual(result['cluster'][0].real,19.999)
        self.assertLessEqual(result['cluster'][0].real,21.)

    def test_map_extent(self):
        d,z,p,g = fixture()
        a = map_gap(g,np.array([0.,1.,3.]),np.array([0j,200.+0j,10j]))
        self.assertEqual(a.tolist(),[1.,40.,40.])

    def test_runtime(self):
        d,z,p,g = fixture()
        w = load(HERE/'rank.npz')
        expected,_,_ = replay(d,z,p,g,w)
        state = Live(g,z,w,0.,0j)
        for i,t in enumerate(d['t']):
            r = state.step(t,d['prior'][i],d['v'][i],p[i])
            for k,v in r.items():np.testing.assert_allclose(v,expected[k][i],atol=.001,equal_nan=True)
        self.assertEqual(len(state.items),BUFFER)
        with self.assertRaises(ValueError):state.step(400.,d['prior'][0],0j,p[0])

    def test_archive(self):
        def read(n):return json.loads((HERE/f'{n}.json').read_text('utf8'))
        self.assertEqual(lock(),read('prepare_lock'))
        self.assertEqual(fit_lock(),read('fit_lock'))
        self.assertEqual(val_lock(),read('validation_lock'))
        self.assertEqual(read('fit')['weights'],checksum(HERE/'rank.npz'))
        for mode in ('field','combined'):
            data = read(mode)['all']['all']
            for m in data.values():
                self.assertEqual(m['references'],691)
                self.assertEqual(m['floor_count'],data['prior']['floor_count'])
                self.assertEqual(m['pass5'],data['prior']['pass5']+m['gain']-m['loss'])
                self.assertEqual(m['jumps_over_3m'],0)
