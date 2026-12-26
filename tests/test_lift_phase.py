"""Run without raw phone logs. Assertions cover prefixes, causal timing, held results and frozen outputs."""
import unittest
from pathlib import Path
import numpy as np
from lift_phase.samples import milestones,pressure_height
from lift_phase.learner import features,phases,decide,blend,CHOICES
from lift_phase.study import evaluate,outcome,version
from lift_inertial import review

HERE=Path(__file__).resolve().parents[1]/'lift_phase'
def observations():
    times=np.arange(.5,9.,.5)
    height=np.clip(times-1.,0,4.)
    return times,height

class CheckPhases(unittest.TestCase):
    def test_timed_proxy_and_interruption(self):
        t,h=observations()
        self.assertEqual(milestones(t,h,4.),(2.,4.5))
        self.assertEqual(milestones(t,-h,-4.),(2.,4.5))
        self.assertEqual(set(phases(t,h,4.,1)),{-1,0,1,3})
        self.assertEqual(set(phases(t,-h,-4.,-1)),{-1,0,2,4})
        h[9:]=np.nan
        self.assertFalse(np.isfinite(milestones(t,h,4.)[1]))
        self.assertEqual(set(phases(t,h,4.,1)),{-1})
        self.assertEqual(set(phases(t,h,4.,0)),{0})

    def test_pressure_freshness(self):
        t=np.arange(0,4.01,.1)
        p=np.c_[t,np.ones(len(t))*1000]
        values=pressure_height(p,np.array([0.,1.,4.,4.8]))
        self.assertTrue(np.isnan(values[0]) and np.isnan(values[-1]))
        np.testing.assert_array_equal(values[1:3],0.)

    def test_features_ignore_future_and_incomplete_windows(self):
        x=np.random.default_rng(23).normal(size=(227,4))
        x[140]=np.nan
        for scale in (4,12):
            full=features(x,scale)
            self.assertTrue(np.isnan(full[:scale*2-1]).all())
            for n in (0,1,2,13,40,77,141,171,226):
                np.testing.assert_array_equal(features(x[:n],scale),full[:n//2])
            self.assertTrue(np.isnan(full[70]).all())
            self.assertTrue(np.isfinite(full[-1]).all())

    def test_direction_order_and_streak(self):
        q=np.zeros((12,5))
        t=np.arange(12)*.5
        choice=(.5,.5,2)
        q[:4,3]=1
        q[4,1]=1
        q[6:8,4]=1
        self.assertIsNone(decide(t,q,choice))
        q[8:10,3]=1
        self.assertEqual(decide(t,q,choice),(9,1))
        self.assertIsNone(decide(t[:9],q[:9],choice))
        self.assertIsNone(decide(t[:0],q[:0],choice))
        np.testing.assert_array_equal(blend(q,np.zeros_like(q)),q)
        np.testing.assert_array_equal(blend(q,q),q)

    def test_unknown_and_wrong_directions_are_not_success(self):
        self.assertEqual(outcome(4.,5.,4.,-1,4.5),'opposite')
        self.assertEqual(outcome(4.,4.,3.9,1,4.5),'early')
        self.assertEqual(outcome(4.,5.,4.,1,np.inf),'unverifiable')
        self.assertEqual(outcome(4.,5.,4.,1,4.5),'hit')
        self.assertEqual(outcome(4.,5.,4.,0,4.5),'held')
        t,h=observations()
        q=np.zeros((len(t),5))
        q[3,1]=1
        q[-1,3]=1
        s=evaluate([np.c_[t,h]],np.array([4.]),np.array([1]),np.array(['x']),[q],(.5,.5,1),delay=2.)
        self.assertEqual(s['totals']['held'],1)
        self.assertEqual(s['totals']['hit'],0)

    def test_arrival_online(self):
        from lift_phase.stream import PhaseGate
        move=[0.,0.,1.,0.,0.]
        stop=[0.,0.,0.,0.,1.]
        for warm,expected in ((0.,0),(4.,-1)):
            gate=PhaseGate((.35,.65,2))
            self.assertEqual(gate.step(warm,move),0)
            self.assertEqual(gate.step(20.,stop),0)
            self.assertEqual(gate.step(21.,stop),0)
            self.assertEqual(gate.step(21.5,stop),expected)
            self.assertEqual(gate.step(22.,stop),0)
            with self.assertRaises(ValueError):
                gate.step(21.5,stop)
            with self.assertRaises(ValueError):
                gate.step(23.,[np.nan]*5)

    def test_observation_horizon(self):
        from lift_phase.horizon import availability
        t,h=observations()
        self.assertEqual(availability(np.c_[t,h],4.),('observed',4.))
        self.assertEqual(availability(np.c_[t,h][:9],4.),('shortTail',None))
        self.assertEqual(availability(np.c_[t,h][:8],4.),('neverClose',None))
        self.assertEqual(availability(np.c_[t,h][:2],4.),('noOnset',None))
        data=review.read(HERE/'horizon.json')
        self.assertEqual(data['script'],review.stamp(HERE/'horizon.py'))
        self.assertEqual(data['frozenDevelopment'],review.stamp(HERE/'development.json'))
        for name,count,missing in [('train',157,47),('validation',52,13)]:
            d=data[name]
            self.assertEqual(sum(d['observations'].values()),count)
            counts=[r['records'] for r in d['observableAtOrAfter']]
            self.assertEqual(counts[0],count-missing)
            self.assertEqual(sorted(counts,reverse=True),counts)

    def test_replayed_pairs(self):
        doc=review.read(HERE/'development.json')
        replay=review.read(HERE/'replay.json')
        for name in ('development.json','stream.py','replay.py'):
            key={'replay.py':'script','stream.py':'stream','development.json':'development'}[name]
            self.assertEqual(replay[key],review.stamp(HERE/name))
        self.assertTrue(replay['reusedDevelopment'])
        self.assertFalse(replay['fieldVerified'])
        self.assertEqual(replay['mismatches'],0)
        self.assertEqual(replay['records'],943)
        self.assertGreater(replay['finiteChecks'],943)
        d=replay['comparison']
        p=d['paired']
        self.assertEqual(sum(p.values()),52)
        self.assertEqual(p['both']+p['previousOnly'],doc['old']['totals']['hit'])
        self.assertEqual(p['both']+p['currentOnly'],doc['current']['totals']['hit'])
        self.assertEqual(d['improved']+d['unchanged']+d['regressed'],3)
        s=doc['current']
        self.assertEqual(replay['alerts'],52-s['totals']['held']+73-s['withoutReference']['held']+s['otherAlarms'])

    def test_selection_and_fingerprints(self):
        train=review.read(HERE/'train.json')
        self.assertEqual(train['version'],version())
        self.assertTrue(train['trainingOnly'])
        self.assertEqual(len(train['candidates']),len(CHOICES))
        self.assertEqual(sum(f['records'] for f in train['folds']),1489)
        self.assertEqual(sum(f['participants'] for f in train['folds']),63)
        best=max(train['candidates'],key=lambda c:(c['results']['objective'],
                  -c['results']['otherAlarms'],c['choice']))
        self.assertEqual(best['choice'],train['choice'])
        for c in train['candidates']:
            r=c['results']
            self.assertEqual(r['reference'],157)
            self.assertEqual(r['nonLifts'],1250)
            self.assertEqual(r['objective'],r['totals']['hit']-2*(r['wrongArrival']+r['otherAlarms']))
        doc=review.read(HERE/'development.json')
        self.assertEqual(doc['train'],review.stamp(HERE/'train.json'))
        self.assertEqual(doc['checks'],3*943)
        self.assertTrue(doc['reusedDevelopment'])
        self.assertFalse(doc['fieldVerified'] or doc['stationTracks'])
        for kind in ('old','current','simulatedTwoSecondDelay'):
            q=doc[kind]
            self.assertEqual(q['reference'],52)
            self.assertEqual(sum(q['totals'].values()),52)
            if kind!='old':
                self.assertEqual(sum(q['withoutReference'].values()),73)
                self.assertEqual(q['nonLifts'],818)
        self.assertEqual(doc['old']['belowHalf'],33)
        self.assertEqual(doc['old']['measured'],37)
        old,new=doc['old'],doc['current']
        self.assertEqual(doc['advance'],new['totals']['hit']>old['totals']['hit'] and
            new['wrongArrival']<=old['wrongArrival'] and new['otherAlarms']<=doc['oldNonLiftLimit'])

if __name__=='__main__':
    unittest.main()
