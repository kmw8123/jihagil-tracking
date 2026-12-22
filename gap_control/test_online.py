"""Guard the paired signal replay, event boundary and floor return checks."""
import unittest
import numpy as np
from . import sample,online,joint,landing,ledger
from .test_control import read
from .adaptive import Navigator
from .landing import Local
from .connector import Connector,levels
from level_evidence.continuity.test_floor import samples
from level_evidence.continuity.policy import FIELDS


class Online(unittest.TestCase):
    def test_fresh(self):
        q=Navigator(0.,0j,True,'selective')
        with self.assertRaises(ValueError):q.step(1.,0.,0j,4j,False)
        with self.assertRaises(ValueError):q.step(.5,0.,0j,np.nan,False)
        with self.assertRaises(ValueError):q.step(.5,0.,0j,4j,1.)
        self.assertEqual(len(q.recent),0)
        for i in range(40):q.step(.5*(i+1),0.,0j,0j,True)
        self.assertEqual(len(q.radio),24)
        q.step(20.5,0.,0j,100j,True)
        self.assertFalse(q.rejected)
        self.assertEqual(len(q.recent),40)
        self.assertTrue(np.isnan(q.step(21.,np.nan,0j,np.nan,False)).all())
        self.assertFalse(q.recent)

    def test_jump_then_recovery(self):
        q=Navigator(0.,0j,False,'selective')
        m=Local(0.,0j,False,'selective')
        path=[]
        for i in range(96):
            args=(.5*(i+1),0.,.3j,.3j*(i+1)+(0. if i<24 else 25.),False)
            a=q.step(*args)
            np.testing.assert_allclose(a,m.step(*args,0.))
            if i==24:self.assertTrue(q.rejected)
            path.append(a[:2])
        self.assertGreater(path[-1][0],24.)
        self.assertLessEqual(np.linalg.norm(np.diff(path,axis=0),axis=1).max(),1.500001)

    def test_release(self):
        for policy in ('selective','new_floor','local','together'):
            q=Local(0.,0j,False,policy)
            with self.assertRaises(ValueError):q.step(.5,0.,0j,0j,False,1.5)
            q.step(.5,0.,0j,0j,False,0.)
            q.step(1.,1.,0j,20j,False,.2)
            self.assertEqual(q.skip,policy!='new_floor')
            q.step(1.5,1.,0j,20j,False,.2)
            self.assertEqual(q.skip,policy=='selective')

    def test_floor_clocks(self):
        row=samples(86)
        for key in joint.KEYS:
            with self.subTest(key=key):
                m=Connector(key)
                expected=levels(row,key)
                data=np.array([m.step({k:row[k][i] for k in FIELDS}) for i in range(len(expected))])
                np.testing.assert_array_equal(expected,data)
                self.assertLessEqual(len(m.history),32)
                self.assertTrue((data[:24]==0.).all())
        self.assertEqual(ledger.returns(np.r_[0.,np.ones(24),0.])['10s'],0)
        self.assertEqual(ledger.returns(np.r_[0.,np.ones(24),0.])['15s'],1)

    def test_replay(self):
        for mode,r in read('sample').items():
            self.assertEqual(r['ticks'],2663)
            self.assertLessEqual(r['error_m'],.001)
            if mode=='none':self.assertEqual(r['with_wifi'],0)
        self.assertEqual(read('joint')['live_ticks'],15101)

    def test_freeze(self):
        for key,m in [('online',online),('sample',sample),('joint',joint),('landing',landing),
                       ('ledger',ledger)]:
            self.assertEqual(read(key+'_lock'),m.lock())

    def test_metrics(self):
        online_report=read('online')
        table=read('landing')
        audit=read('ledger')
        for mode,r in table.items():
            before=online_report[mode]
            self.assertEqual(before['scores']['all']['selective'],r['scores']['all']['selective'])
            for key,v in r['scores']['all'].items():
                totals=audit['profiles'][mode][key]
                self.assertEqual(totals['ticks'],56533)
                self.assertEqual(totals['correct'],v['pass5'])
                self.assertEqual(totals['correct'],totals['goal']+totals['screen_gain']-totals['goal_lost'])
                self.assertEqual(v['jumps_over_3m'],0)
                self.assertEqual(v['floor_count'],r['scores']['all']['prior']['floor_count'])
        q=read('joint')
        for k,v in audit['bounce'].items():
            self.assertEqual(v['changes'],q['floor_cost'][k]['switches'])
            self.assertEqual(v['10s'],q['floor_cost'][k]['returns'])
