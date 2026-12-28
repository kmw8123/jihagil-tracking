import unittest
from types import SimpleNamespace
import numpy as np
from graph_walker import beam,display
from corridor_consensus.rank import Option
from horizon_policy import policy
from map_filter.evaluate import read,stamp
from repeat_guard import live,trial,diagnose


class Decisions(unittest.TestCase):
    def test_missing_is_not_low_risk(self):
        q=live.Quiet()
        q.start()
        for p in (0.,0.,0.,-1.,0.,0.,0.,.5,0.,0.,0.):
            self.assertFalse(q.observe(p>=0,p))
        self.assertTrue(q.observe(True,.01))
        q.start()
        self.assertFalse(q.observe(True,.5))

    def test_cut_requires_consecutive_valid_samples(self):
        risk=[.6,.4,.4,.5,.2,.3,-1.,.1,.1,.1,.1,.7]
        frames=[SimpleNamespace(valid=p>=0.) for p in risk]
        self.assertEqual(diagnose.clear_index(frames,risk,0),10)
        self.assertEqual(diagnose.clear_index(frames,risk,11),12)

    def test_rearm_is_causal_and_separate_from_past_selection(self):
        net=beam.Network(dict(nodes=[dict(id=0,position=[0,0]),dict(id=1,position=[12,0])],
                         edges=[dict(source=0,target=1)]),1.)
        paths=display.Paths(net)
        n=18
        frames=[Option(True,True,(0,0.),[(0,6.)],np.zeros((1,28))) for _ in range(n)]
        shadow,_=policy.shadow(paths,np.zeros(2),frames)
        yaw=np.zeros(n)
        speed=np.ones(n)
        score=[((0,6.),1.) if i in (0,8,16) else (None,0.) for i in range(n)]
        risk=np.array([.9]*9+[0.]*7+[.6,.7])
        results={}
        for k in live.MODES:
            def infer(m):
                return live.replay(paths,frames[:m],shadow[:m+1],score[:m],yaw[:m],
                                   speed[:m],risk[:m],k)
            (pos,flags,stats),diag=infer(n)
            results[k]=stats['starts']
            self.assertEqual(diag['blockedEither'],int(k in ('quiet','both')))
            for i in (4,8,9,14,15):
                early,_=infer(i)
                np.testing.assert_array_equal(early[0],pos[:i])
                np.testing.assert_array_equal(early[1],flags[:i])
        self.assertEqual(results,dict(original=3,joined=3,quiet=2,both=2))


class Recorded(unittest.TestCase):
    def test_frozen(self):
        here=trial.HERE
        q=read(here/'lock.json')
        self.assertEqual(q['inputs'],trial.inputs())
        self.assertEqual(q['weights'],read(here/'../corridor_alarm/lock.json')['weights'])
        r=read(here/'report.json')
        self.assertEqual(r['lock'],stamp(here/'lock.json'))
        self.assertFalse(r['fieldVerified'] or r['testOpened'] or r['adopted'])
        old=read(trial.OLD)
        for k in ('base','gated','direct'):
            self.assertEqual(r['arms'][k],old['arms'][k])
        for k,x in r['arms'].items():
            d=x['display']
            self.assertEqual((d['trips'],d['marks'],d['frames']),(64,1034,11932))
            if k.endswith(('quiet','both')):
                self.assertEqual(r['proposals'][k]['repeated'],0)
            if k.endswith(('joined','both')):
                self.assertEqual(r['proposals'][k]['notJoined'],0)
        for k,a in r['removed'].items():
            self.assertEqual(a['starts'],r['arms'][k]['display']['starts'])
            self.assertEqual(a['singleRestored'],old['suppressed'][k]['restored'])
            self.assertLessEqual(a['nextTick'],a['withinFour'])
            self.assertLessEqual(a['withinFour'],a['beforeClear'])
            for cut in diagnose.CUTS:
                self.assertLessEqual(a[cut+'Restored'],a['loss'])
                self.assertLessEqual(a[cut+'Erased'],a['gain'])
        self.assertFalse(r['passed'])

    def test_seoul(self):
        q=read(trial.HERE/'sweep.json')
        self.assertFalse(q['deployed'] or q['fieldVerified'] or q['adopted'])
        self.assertEqual(q['static']['open']+q['static']['blocked'],11)
        self.assertEqual(q['oracle']['failed'],0)
        self.assertEqual(q['oracle']['distinctSegments'],13433)
        self.assertEqual(q['worse']['groups'],3)
        self.assertEqual(q['registered']['moving'],404)
        self.assertEqual(q['rejoined'],1471)
