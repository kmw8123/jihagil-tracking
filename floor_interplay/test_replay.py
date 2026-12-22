"""Offline checks for the timing comparison, without development measurements."""
import json
import unittest
import numpy as np
from .validate import HERE,ROOT,one,switches,lock,POLICIES
from level_evidence.timing import delayed
from slot_signal.level import confirm


def read(path):
    return json.loads(path.read_text('utf8'))


class Replay(unittest.TestCase):
    def test_validation_only(self):
        for job in (('2022','test',0),('2022','train',2),('2022','validation',24)):
            with self.assertRaises(ValueError):one(job,{})

    def test_switch_and_return_cost(self):
        self.assertEqual(switches(np.r_[0,np.ones(20),0]),(2,1))
        self.assertEqual(switches(np.r_[0,np.ones(21),0]),(2,0))
        self.assertEqual(switches([1,2,3,2,1]),(4,1))
        self.assertEqual(switches([1,2,np.nan,2,1]),(2,0))
        self.assertEqual(switches([1,1,1]),(0,0))

    def test_delay_and_evidence_prefix(self):
        minimum=read(ROOT/'level_evidence/timing.json')['selected']['minimum']
        t=np.arange(1,minimum+22)
        level=np.zeros(len(t))
        earlier=np.ones(len(t))
        trial=delayed(level,earlier,t,minimum)
        self.assertFalse(trial[t<minimum].any())
        self.assertTrue(trial[t>=minimum].all())
        pts=np.array([[0.,0.,0.],[0.,0.,1.]])
        prob=np.tile([.2,.8],(len(t),1))
        a,b=confirm(level,trial,pts,prob)
        self.assertFalse(a[t<minimum+3].any())
        self.assertEqual(a[minimum+2],1.)
        for n in (3,minimum,minimum+3,minimum+10):
            x,y=confirm(level[:n],trial[:n],pts,prob[:n])
            np.testing.assert_array_equal(x,a[:n])
            np.testing.assert_array_equal(y,b[:n])

    def test_aggregate(self):
        self.assertEqual(lock(),read(HERE/'lock.json'))
        r=read(HERE/'validation.json')
        q=r['scores']['all']
        self.assertEqual(q['prior']['pass5'],613)
        self.assertEqual(q['prior']['changes_joint'],83)
        self.assertEqual(q['floor_only']['xy_count'],q['prior']['xy_count'])
        self.assertEqual(q['floor_only']['floor_count'],q['motion']['floor_count'])
        self.assertEqual(r['cost']['motion'],r['cost']['floor_only'])
        for k in POLICIES:
            s=q[k]
            self.assertEqual(s['references'],691)
            self.assertEqual(s['pass5'],613+s['gain']-s['loss'])
            self.assertEqual(s['jumps_over_3m'],0)
            a=r['groups']['changed'][k]
            b=r['groups']['same'][k]
            self.assertEqual((a['references'],b['references']),(98,593))
            self.assertEqual(a['pass5'],s['changes_joint'])
            for name in ('pass5','pass3','floor_count','gain','loss'):
                self.assertEqual(a[name]+b[name],s[name])
            for site in ('2018','2019','2020','2025'):
                v=r['scores'][site]
                self.assertEqual(v[k]['pass5'],v['prior']['pass5'])
