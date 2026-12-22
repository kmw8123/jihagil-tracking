"""Offline causal and aggregate checks; no sensor archive needed."""
import json
import unittest
import numpy as np
from .policy import POLICIES,advance,debounce,latch
from .audit import HERE,lock as audit_lock,predict
from .validate import one,lock as validation_lock


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def movement(n=40):
    i=np.arange(n)
    level=np.zeros(n)
    temporal=np.tile([0.,.2,.8],(n,1))
    return dict(level=level,valid=np.ones(n,bool),mass=np.tile([.35,.55,.10],(n,1)),
                count=i+1,early=(i>=15).astype(float),pending=np.ones(n,int),
                motion=temporal,prob=temporal)


class Stability(unittest.TestCase):
    def test_single_tick_does_not_move_floor(self):
        signal=np.array([0.,0.,1.,0.,0.,1.,1.,1.,2.,1.,1.])
        np.testing.assert_array_equal(debounce(signal),[0,0,0,0,0,0,1,1,1,1,1])
        for n in range(1,len(signal)):
            np.testing.assert_array_equal(debounce(signal[:n]),debounce(signal)[:n])
        np.testing.assert_array_equal(debounce(np.array([1.,2.,np.nan,2.,2.])),[1.,1.,np.nan,2.,2.])

    def test_projection_and_prefix(self):
        a=movement()
        q=advance(a,'project')
        self.assertEqual(np.flatnonzero(q)[0],21)
        self.assertEqual(int(q.sum()),16)
        for name in POLICIES:
            full=advance(a,name)
            for n in (2,8,19,22,32):
                short={k:v[:n] for k,v in a.items()}
                np.testing.assert_array_equal(advance(short,name),full[:n])

    def test_strong_old_signal_blocks_early(self):
        a=movement()
        a['mass'][:]=[.93,.05,.02]
        for name in POLICIES:self.assertFalse(advance(a,name).any())
        a['mass'][:]=np.nan
        with self.assertRaises(ValueError):advance(a,'project')

    def test_agreement_conflict_and_reset(self):
        n=22
        base=np.zeros(n)
        valid=np.ones(n,bool)
        early=np.ones(n)
        vote=np.arange(n)==4
        mass=np.tile([.25,.6,.15],(n,1))
        mass[7:]=[.9,.05,.05]
        x=latch(base,valid,early,vote,mass)
        np.testing.assert_array_equal(np.flatnonzero(x),np.arange(4,10))
        base[7:]=1.
        y=latch(base,valid,early,vote,mass)
        np.testing.assert_array_equal(np.flatnonzero(y),np.arange(4,n))

    def test_development_only(self):
        with self.assertRaises(ValueError):one(('2022','test',0))
        with self.assertRaises(ValueError):one(('2018','train',1))

    def test_offline_results(self):
        self.assertEqual(read('audit_lock'),audit_lock())
        self.assertEqual(read('validation_lock'),validation_lock())
        diag=read('audit')
        full=read('validation')
        scores=full['scores']['all']
        self.assertEqual(scores['prior']['pass5'],614)
        for k,q in scores.items():
            self.assertEqual(q['references'],691)
            self.assertEqual(q['floor_count'],diag[k]['all']['floor_count'])
            self.assertEqual(full['cost'][k],diag[k]['cost'])
            self.assertEqual(q['pass5'],614+q['gain']-q['loss'])
            self.assertEqual(q['jumps_over_3m'],0)
            self.assertEqual(q['changes_joint'],full['by_group']['change'][k]['pass5'])
        self.assertEqual(diag['pressure']['cost']['switches'],142)
        self.assertEqual(diag['pressure']['cost']['returns_10s'],3)

    def test_streaming_state(self):
        from .display import FloorDisplay
        levels=np.array([0.,1.,0.,1.,1.,0.,0.,np.nan,2.,1.,1.])
        inputs=np.c_[np.arange(len(levels)),np.zeros(len(levels)),levels]
        for pressure in (True,False):
            screen=FloorDisplay(pressure)
            view=np.stack([screen.screen(x) for x in inputs])
            np.testing.assert_array_equal(view[:,:2],inputs[:,:2])
            np.testing.assert_array_equal(inputs[:,2],levels)
            np.testing.assert_array_equal(view[:,2],debounce(levels) if pressure else levels)
        with self.assertRaises(ValueError):screen.screen([0.,1.])

    def test_step_replay(self):
        from .live import lock
        self.assertEqual(read('live_lock'),lock())
        q=read('live')
        self.assertEqual(q['records'],63)
        self.assertEqual(q['ticks'],56533)
        self.assertEqual(q['switches'],142)
        self.assertEqual(q['returns_10s'],3)
        self.assertEqual(q['scores']['all']['delayed']['pass5'],615)
        self.assertEqual(q['scores']['all']['delayed']['xy_count'],q['scores']['all']['prior']['xy_count'])
