"""Independent checks of display behaviour and the paired aggregate report."""
from pathlib import Path
import json
import unittest
import numpy as np
from track_pool.confirm import Confirm,confirm


class Movement(unittest.TestCase):
    def start(self):
        c=Confirm()
        c.step((0.,0.,1.),0.,False)
        c.step((1.,0.,1.),1.,False)
        return c

    def test_sideways_component_is_preserved(self):
        c=self.start()
        v,held=c.step((0.,.5,1.),.5,False)
        self.assertTrue(held)
        self.assertEqual(v,(1.,.5,1.))
        self.assertEqual(c.step((0.,.5,1.),.5,False),((0.,.5,1.),False))

    def test_forward_backward_step_immediate(self):
        c=self.start()
        self.assertEqual(c.step((0.,0.,1.),-1.,False),((0.,0.,1.),False))

    def test_discontinuity(self):
        c=self.start()
        self.assertFalse(c.step((0.,0.,2.),1.,False)[1])
        self.assertFalse(c.step((np.nan,0.,2.),0.,False)[1])
        self.assertEqual(c.step((12.,4.,1.),0.,False),((12.,4.,1.),False))
        self.assertFalse(self.start().step((0.,0.,1.),1.,True)[1])

    def test_causal_and_speed_bounded(self):
        rng=np.random.default_rng(23)
        x=rng.normal(size=(80,2)).cumsum(0)
        s=np.c_[x,np.repeat([1.,2.],40)]
        w=dict(active=rng.normal(size=80),level=s[:,2],take=np.zeros(80,bool))
        v,n=confirm(w,s)
        self.assertGreater(n,0)
        self.assertLessEqual(np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1).max(),1.500001)
        for i in (1,2,30,41,50):
            p,_=confirm({k:z[:i] for k,z in w.items()},s[:i])
            np.testing.assert_array_equal(v[:i],p)


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log=json.loads((Path(__file__).resolve().parents[1]/'track_pool'/'metrics.json').read_text('utf8'))

    def test_paired_error_partition(self):
        for group in ('primary','passages','release','adaptive','confirmation'):
            for mode,m in self.log[group]['modes'].items():
                for kind,n in (('scores',691),('hands',260)):
                    ref=m[kind]['baseline']
                    for k,r in m[kind].items():
                        with self.subTest(group=group,mode=mode,kind=kind,policy=k):
                            self.assertEqual(r['references'],n)
                            self.assertEqual(r['missing'],0)
                            self.assertEqual(r['floor_count'],ref['floor_count'])
                            self.assertEqual(r['pass5']+r['wrong_xy_only'],r['floor_count'])
                            self.assertEqual(r['pass5']+r['wrong_floor_only'],r['horizontal5'])
                            self.assertEqual(r['floor_count']+r['wrong_floor_only']+r['wrong_both'],n)
                            for d in ('3','5'):
                                delta=r['vs_baseline'][d+'m']
                                self.assertEqual(r['pass'+d]-ref['pass'+d],delta['gain']-delta['loss'])
                            self.assertLessEqual(r['pass3'],r['pass5'])

    def test_station_and_route_accounting(self):
        for mode,m in self.log['strata']['modes'].items():
            sub=m['subsets']
            self.assertEqual(len(m['sites']),5)
            for k in ('n','pool','single','baseline','single_expire','pool_expire'):
                n=sub['all'][k]
                self.assertEqual(sum(x[k] for x in m['sites'].values()),n)
                for building,s in m['sites'].items():
                    self.assertEqual(s[k]+m['remove_one_building'][building][k],n)
                self.assertEqual(sub['unseen_pair'][k]+sub['seen_pair'][k],n)
            self.assertEqual(sub['all']['n'],691)
            self.assertEqual(sub['unseen_location']['n'],6)
            self.assertEqual(sub['shared_failures']['n'],32)

    def test_training_and_replay_sizes(self):
        t=self.log['primary']['training']
        self.assertEqual((t['walks'],t['markers'],t['same_floor']),(311,4032,3958))
        self.assertEqual(self.log['live']['model'],t['weights'])
        self.assertEqual(self.log['live']['ticks'],63*80)
        self.assertLessEqual(self.log['live']['maximum_difference_m'],1.e-5)
        for m in self.log['adaptive']['modes'].values():
            event=m['events']
            self.assertLessEqual(event['gain_in_gap']+event['loss_in_gap'],event['markers_in_gap'])
            self.assertLessEqual(event['active_gap'],event['gap'])
