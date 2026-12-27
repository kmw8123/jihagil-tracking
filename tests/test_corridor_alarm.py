"""Controlled clocks, closed-loop decisions and non-identifying report checks."""
import unittest
import numpy as np
from graph_walker import beam,data,display
from corridor_consensus.rank import Option
from corridor_alarm import features as ft,live,learn,evaluate
from map_filter.evaluate import stamp,read
from horizon_policy.trial import eligible

HERE=learn.HERE


class Clocks(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(1,41)*.25
        self.ok=np.ones(len(self.t),bool)
        self.mark=np.array([.2,1.,1.24,4.,6.9,7.,7.75,10.])
        self.y=data.Label(self.mark,np.zeros((len(self.mark),2)),np.ones(len(self.mark),bool))

    def test_no_early_wrap(self):
        i,j,ok=ft.cases(self.t,self.ok,self.y,4)
        np.testing.assert_array_equal(i[:4],[-4,0,0,12])
        self.assertFalse(ok[0])
        self.assertEqual(sum(ok),7)
        self.assertTrue(np.all(self.mark[ok]-self.t[i[ok]]>=.75))
        self.assertTrue(np.all(self.mark[ok]-self.t[i[ok]]<1.))
        self.assertEqual(sum(ft.cases(self.t,self.ok,self.y,16)[2]),5)
        self.ok[0]=False
        self.assertEqual(sum(ft.cases(self.t,self.ok,self.y,4)[2]),5)

    def test_onset_and_missing(self):
        p=np.zeros(len(self.t))
        p[[0,12,36]]=[.5,1.,-1.]
        d=np.array([8.,6.,5.,9.,7.,10.,.5,np.nan])
        c,b,r=evaluate.sampled(self.t,self.y,d,p,4)
        self.assertEqual((c['failures'],c['unavailable'],c['firstFailures']),(6,2,3))
        self.assertEqual((c['trueAlerts'],c['falseAlerts'],c['firstAlerts'],c['continuingAlerts']),(2,1,1,1))
        self.assertEqual(c['misses'],4)
        self.assertEqual(c['alertRuns'],2)
        np.testing.assert_array_equal(r[[0,-1]],[-1.,-1.])

    def test_risk_uses_baseline_only(self):
        m=beam.Network(dict(nodes=[dict(id=0,position=[0.,0.]),dict(id=1,position=[20.,0.])],
                     edges=[dict(source=0,target=1)]),1.)
        paths=display.Paths(m)
        n=len(self.t)
        base=[(0,float(k)*.25) for k in range(n+1)]
        frames=[Option(True,True,loc,[],np.empty((0,28))) for loc in base[1:]]
        x=np.zeros((n,24))
        yaw=np.zeros(n)
        speed=np.ones(n)
        def collect():
            return ft.describe(paths,(frames,base,None),(self.t,x,yaw,self.ok,0),speed)
        z=collect()
        self.assertEqual(z.shape,(40,ft.WIDTH))
        np.testing.assert_array_equal(z[:,ft.LOCAL:ft.LOCAL+6],0.)
        yaw[20:]=np.pi
        speed[25:]=0.
        a=collect()
        np.testing.assert_array_equal(a[:20],z[:20])
        self.assertGreater(a[22,ft.LOCAL+1],1.)
        self.assertGreater(a[-1,ft.LOCAL],0.)

    def test_rolling_window(self):
        a=np.array([-2.,4.,1.,2.])
        np.testing.assert_array_equal(ft.sums(a,2),[-2.,2.,5.,3.])
        np.testing.assert_allclose(ft.means(a,9),[-2.,1.,1.,1.25])
        u=np.zeros((0,38))
        self.assertEqual(ft.expanded(u,np.ones(ft.WIDTH)).shape,(0,38+ft.WIDTH))


class Learning(unittest.TestCase):
    def test_balance(self):
        b=np.array([0,0,0,1,0,1])
        w=learn.weights(b,np.array([.25,.25,.25,.25,.5,.5]))
        np.testing.assert_allclose([w[b==k].sum() for k in (0,1)],[1.,1.])
        with self.assertRaises(ValueError):
            learn.weights(b*0,w)

    def test_counterfactual_threshold(self):
        a=np.array([0.,5.,5.01,20.])
        np.testing.assert_array_equal(learn.effect(5.,a),[0,0,-1,-1])
        np.testing.assert_array_equal(learn.effect(5.01,a),[1,1,0,0])
        with self.assertRaises(ValueError):
            learn.effect(np.nan,a)

    def test_gate_has_no_forced_choice(self):
        p=(0,.1)
        ranked=[(p,1.),(p,.0),(None,1.),(p,.05),(p,.049)]
        mask=[False,True,True,True,True]
        self.assertEqual([k for k,v in live.gate(mask,ranked)],[None,None,None,p,p])
        self.assertEqual([k for k,v in live.gate(mask,ranked,.05)],[None,None,None,p,None])
        with self.assertRaises(ValueError):
            live.gate(mask[:-1],ranked)


class Report(unittest.TestCase):
    def test_frozen(self):
        d=read(HERE/'lock.json')
        self.assertEqual(d['source'],learn.inputs())
        self.assertEqual(d['coverage'],dict(walks=42,marks=921))
        self.assertEqual(d['weights']['old'],read(HERE/'../horizon_policy/lock.json')['trees'])
        a=d['alternatives']
        self.assertEqual(a['pairs'],a['improve']+a['harm']+a['unchanged'])
        self.assertEqual(a['pairs'],11837)
        self.assertEqual(d['training']['short']['usable'],d['training']['local']['usable'])
        self.assertLessEqual(d['training']['long']['usable'],d['training']['short']['usable'])

    def test_alarm_not_position(self):
        d=read(HERE/'report.json')
        self.assertTrue(d['reusedDevelopment'])
        self.assertFalse(d['fieldVerified'] or d['testOpened'] or d['adopted'])
        self.assertEqual(d['lock'],stamp(HERE/'lock.json'))
        for row in d['alarms'].values():
            c=row['counts']
            self.assertEqual(c['marks'],1034)
            self.assertEqual(c['trueAlerts']+c['misses'],30)
            self.assertEqual(c['firstFailures'],12)
            self.assertEqual(c['firstAlerts']+c['continuingAlerts'],c['trueAlerts'])
            self.assertEqual(c['correctSilence']+c['falseAlerts'],1004)
            self.assertLessEqual(c['alertRuns'],c['alertTicks'])

    def test_closed_loop(self):
        d=read(HERE/'report.json')
        old=read(HERE/'../horizon_policy/report.json')
        for name in ('positive','base'):
            self.assertEqual(d['arms'][name],old['arms'][name])
        b=d['arms']['base']['display']
        self.assertEqual(d['passed'],eligible(d['arms']['gated']['display'],b))
        for name,a in d['arms'].items():
            s=a['display']
            self.assertEqual((s['frames'],s['marks'],s['trips']),(11932,1034,64))
            self.assertEqual(s['starts'],s['aborted']+s['truncated']+s['completed'])
            self.assertEqual(s['fast']+s['disconnected']+s['missingFrames']+s['missing'],0)
            self.assertLessEqual(s['affected'],4*s['starts'])
            self.assertEqual(s['episodes']-s['recovered'],64-s['ends'])
            if name in ('direct','gated'):
                self.assertLessEqual(s['starts'],d['alarms']['short']['counts']['alertTicks'])
            for k in ('3','5'):
                v=a['paired'][k]
                self.assertEqual(s['hit'+k]-b['hit'+k],v['gained']-v['lost'])
