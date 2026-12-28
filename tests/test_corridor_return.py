import unittest
from collections import Counter
import numpy as np
from graph_walker import beam,display,data
from corridor_consensus.rank import Option
from horizon_policy import policy
from horizon_policy.trial import eligible
from map_filter.evaluate import stamp,read
from corridor_return import learn,outcomes,ablate,pressure


class Exposure(unittest.TestCase):
    def setUp(self):
        net=beam.Network(dict(nodes=[dict(id=0,position=[0,0]),dict(id=1,position=[12,0])],
                edges=[dict(source=0,target=1)]),1.)
        self.paths=display.Paths(net)
        n=12
        self.v=np.ones(n)
        self.t=.25*np.arange(1,n+1)
        self.yaw=np.zeros(n)
        self.valid=np.ones(n,dtype=bool)
        self.origin=np.zeros(2)
        self.values=self.t,None,self.yaw,self.valid,self.origin
        self.frames=[Option(True,True,(0,0.),[(0,6.)],np.zeros((1,28))) for _ in range(n)]
        self.base,_=policy.shadow(self.paths,self.origin,self.frames)
        self.features=[np.zeros((1,38)) for _ in range(n)]
        self.record=self.frames,self.base,self.features

    def marks(self,t=(1.,1.5,2.)):
        return data.Label(np.array(t),np.array([[6.,0.],[-4.,0.],[0.,0.]]),np.ones(3,bool))

    def test_lag_survives_the_last_command(self):
        states,joined=outcomes.one(self.paths,self.record,self.yaw,self.v,3,9,(0,6.))
        self.assertEqual(joined,4)
        self.assertEqual([states[k][1] for k in range(3,8)],[3.,2.25,1.5,.75,0.])
        self.assertFalse(outcomes.same((0,0.),(1,12.)))
        _,joined=outcomes.one(self.paths,self.record,self.yaw,self.v,3,6,(0,6.))
        self.assertIsNone(joined)

    def test_recovery_does_not_restart_after_cancel(self):
        self.frames[1].moving=False
        states,joined=outcomes.one(self.paths,self.record,self.yaw,self.v,3,9,(0,6.))
        self.assertEqual((joined,states[3]),(0,(0,0.)))

    def test_loss_after_initial_gain(self):
        counts=Counter()
        rows=outcomes.delayed(self.paths,self.record,self.values,self.v,self.marks(),counts)
        self.assertEqual((len(rows),counts['tailMarks'],counts['tailOptions']),(1,2,2))
        adv=rows[0][1][0]
        self.assertGreater(adv[0],0.)
        self.assertLess(adv[1],0.)
        self.assertEqual(adv[2],0.)
        self.assertEqual(counts['earlyBetterLateLoss'],1)
        self.assertEqual(counts['lossOnlyLater'],1)

    def test_do_not_learn_from_shared_or_missing_clocks(self):
        for same in [True,False]:
            c=Counter()
            self.valid[4]=same
            y=self.marks((1.,1.15,2.)) if same else self.marks()
            self.assertFalse(outcomes.delayed(self.paths,self.record,self.values,self.v,y,c))
            self.assertEqual(c['incompleteMarks'],1)
            self.assertEqual(c['sharedClockMarks'],int(same))

    def test_known_bend(self):
        np.testing.assert_array_equal(outcomes.bends(np.array([[0,0],[1,0],[1,1],[1,1],[2,1]])),
                                      [False,False,True,False,False])

    def test_joined_plans_and_cancel(self):
        self.assertEqual(ablate.launches([True]*8+[False,True,False,True]),[0,4,9,11])

    def test_remove_only_launch(self):
        plan=[((0,6.),.4)]+[(None,0.)]*11
        def run(mode):
            return policy.replay(self.paths,self.frames,self.base,plan,self.yaw,self.v,mode)
        changed=ablate.compare(self.paths,self.record,self.values,self.v,plan,run('base'),run('positive'),self.marks())
        self.assertEqual((changed['removed'],changed['lostGain'],changed['restored'],changed['lateRestored']),
                         (1,1,1,1))
        self.assertEqual(changed['unresolved'],0)


class Measurements(unittest.TestCase):
    def test_clocks_need_new_pressure(self):
        double,new=pressure.confirmations(np.array([1,1,1,0,-1,-1]),np.array([1.,1.,2.,3.,4.,5.]))
        np.testing.assert_array_equal(double,[0,1,1,0,0,-1])
        np.testing.assert_array_equal(new,[0,0,1,0,0,-1])

    def test_no_invented_status(self):
        self.assertEqual(list(pressure.segments([None,'a','a',None,'b','c','c'])),[(1,3),(4,5),(5,7)])
        p=np.column_stack([np.arange(21),np.full(21,1000.)])
        c=pressure.stops(p,['s']*21)
        self.assertEqual((c['stops'],c['withLate'],c['lateUsable'],c['anyEvent']),(1,1,1,0))

    def test_trim_and_pressure(self):
        t=np.arange(90)/4.
        h=np.minimum(t,12.)
        p=np.column_stack([t,1000*np.exp(-h/8434.5)])
        out=pressure.evidence(p,0.,t[-1])
        short=pressure.evidence(p[:49],0.,12.)
        self.assertTrue(out[3].any())
        self.assertFalse((out[3]<0).any())
        for x,y in zip(short,out,strict=True):
            np.testing.assert_array_equal(x,y[:len(x)])
        for x in pressure.evidence(np.empty((0,2)),0.,10.)[1:]:
            self.assertFalse(x.any())


class Results(unittest.TestCase):
    def test_training(self):
        d=read(learn.HERE/'lock.json')
        self.assertEqual(d['version'],learn.inputs())
        prev=read(learn.HERE/'../corridor_alarm/lock.json')
        for k in ['direct','short','old']:
            self.assertEqual(d['trees'][k],prev['weights'][k])
        c=Counter(d['counts'])
        self.assertEqual((c['walks'],c['trainingMarks'],c['existing']),(42,921,919))
        self.assertEqual(c['options']+c['incompleteOptions']+c['tailOptions'],11837)
        self.assertEqual(c['marks']+c['tailMarks']+c['incompleteMarks'],919)
        self.assertEqual(c['atFirst']+c['later']+c['censored'],c['options'])
        self.assertEqual(c['laterLoss'],c['noTurnWithLoss']+c['turnWithLoss'])

    def test_results(self):
        d=read(learn.HERE/'report.json')
        self.assertTrue(d['reusedDevelopment'])
        self.assertFalse(d['fieldVerified'] or d['testOpened'] or d['adopted'])
        self.assertEqual(d['lock'],stamp(learn.HERE/'lock.json'))
        before=read(learn.HERE/'../corridor_alarm/report.json')
        control=d['arms']['gated']['display']
        self.assertEqual(d['passed'],eligible(d['arms']['three']['display'],control))
        for name,row in d['arms'].items():
            q=row['display']
            if name in before['arms']:
                self.assertEqual(q,before['arms'][name]['display'])
            self.assertEqual((q['marks'],q['frames'],q['trips']),(1034,11932,64))
            self.assertEqual(q['missingFrames']+q['missing']+q['fast']+q['disconnected'],0)
            for m in ('3','5'):
                p=row['versusGated'][m]
                self.assertEqual(p['gained']-p['lost'],q['hit'+m]-control['hit'+m])
            if name!='base':
                s=d['suppressed'][name]
                self.assertEqual(s['removed'],q['starts'])
                self.assertEqual(s['restored']+s['unresolved'],row['paired']['5']['lost'])
                self.assertLessEqual(s['lateRestored'],s['restored'])
                self.assertLessEqual(s['lostGain'],row['paired']['5']['gained'])

    def test_no_claims_from_stationary_labels(self):
        r=read(learn.HERE/'pressure.json')
        self.assertFalse(any(r[k] for k in ('fullDetector','newHeldout','fieldVerified','measuresTravel')))
        self.assertEqual(r['lock'],stamp(learn.HERE/'pressure-lock.json'))
        for k,v in read(learn.HERE/'pressure-lock.json').items():
            self.assertEqual(stamp(learn.HERE/k),v)
        j=r['japan']
        total=j['all']
        self.assertEqual((total['files'],total['measurements'],total['stopped']),(30,68272,22638))
        for k,n in total.items():
            self.assertEqual(n,j['marunouchi'][k]+j['chiyoda'][k])
        for c in j.values():
            self.assertLessEqual(c['lateFresh'],c['lateEvents'])
            self.assertLessEqual(c['lateEvents'],c['lateUsable'])
            self.assertLessEqual(c['lateUsable'],c['withLate'])
            self.assertLessEqual(c['anyEvent'],c['stops'])
        self.assertEqual(sum(v['events'] for v in r['aicos'].values()),943)
        for k,d in r['aicos'].items():
            self.assertLessEqual(d['fresh'],d['two'])
            self.assertLessEqual(d['two'],d['usable'])
            if k in ('up','down'):
                for m in ('two','fresh'):
                    self.assertEqual(d[m+'OnlyRight']+d[m+'Wrong'],d[m])

    def test_map_invariants(self):
        q=read(learn.HERE/'pc.json')
        self.assertTrue(q['synthetic'])
        self.assertFalse(q['fieldVerified'] or q['deployed'] or q['entry']['adopted'])
        self.assertEqual(q['entry']['fixed'],dict(started=408,moving=404))
        self.assertEqual(q['entry']['menus']['directDetourRollingPassed'],171)
        self.assertEqual(q['entry']['otherFailures'],4)
        self.assertEqual(q['entry']['reverse'],[0,14,11])
        r=q['renderer']
        self.assertEqual((r['cases'],r['beforeMM'],r['after']['travelMM']),(1,360,0))
        self.assertTrue(r['arrived'])
        self.assertGreater(r['trigger']['peakGridDeltaMM'],r['trigger']['limitMM'])
        self.assertEqual(q['support']['released'],0)
        self.assertEqual([s['width'] for s in q['support']['checks']],[505,520])
        for s in q['support']['checks']:
            self.assertEqual((s['ramp']['direct'],s['strict']['direct']),(4,0))
            h=s['height']
            self.assertEqual((h['renderedAfter']-h['renderedBefore'],h['unconfirmed']),(160,4))
