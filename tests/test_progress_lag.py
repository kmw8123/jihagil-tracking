import unittest
import json
from types import SimpleNamespace
import numpy as np
from progress_lag import model, replay, evaluate
from graph_walker import follow, beam, display

def read(name):
    return json.loads((model.HERE/name).read_text('utf8'))

class Fake:
    def predict(self,x):
        return .8+.25*x[:,0]

class Progress(unittest.TestCase):
    def test_only_past_and_no_history_beyond_gap(self):
        ok=np.ones(48,dtype=bool)
        ok[19]=False
        x=np.repeat(np.arange(1,49)[:,None],24,axis=1).astype(float)/16.
        base,raw,z,active=model.signals(Fake(),x,ok)
        self.assertTrue(np.all(base[~active]==0.))
        self.assertTrue(np.all(raw[~active]==0.))
        self.assertFalse(active[19])
        y=x.copy()
        y[22:]+=8
        pr=model.signals(Fake(),y,ok)
        for a,b in zip((base,raw,z,active),pr):
            np.testing.assert_allclose(a[:22],b[:22])
        past=model.moving_moments(x,ok,16)
        np.testing.assert_allclose(past[19],0)
        np.testing.assert_allclose(past[20],x[20])
        np.testing.assert_allclose(past[45],x[30:46].mean(0))

    def test_stops_reset_output_and_limits(self):
        x=np.full((36,24),.9)
        x[0,0]=.139
        ok=np.ones(36,bool)
        ok[12]=False
        base,_,z,moving=model.signals(Fake(),x,ok)
        for v in (100,-100):
            w=np.zeros(z.shape[1]+1)
            w[0]=v
            c=model.Calibration((z.mean(0),np.ones(z.shape[1])),w)
            got=c.apply(Fake(),x,ok)
            self.assertEqual(got[0],0)
            self.assertEqual(got[12],0)
            np.testing.assert_allclose(abs(got-base)[moving],.25)
            self.assertTrue(np.all(got<=1.85))

    def test_fractional_interval_and_invalid_tick(self):
        t=np.arange(1,5)*.25
        edges=np.array([[.125,.5],[.5,1.],[0.,1.1]])
        ok=np.array([True,True,False,True])
        weight,y=model.intervals(t,*edges.T,np.array([1.,2.,2.5]),ok)
        np.testing.assert_allclose(weight,[[1/3,2/3,0,0]])
        np.testing.assert_allclose(y,[1.])
        # A reversal has positive travelled distance but zero net displacement.
        ref=SimpleNamespace(time=np.array([0.,.5,1.]),points=np.array([[0,0],[1,0],[0,0]]))
        _,v,_=model.reference(t,ref,np.ones(4,bool),'graph')
        np.testing.assert_allclose(v,[2.,2.,2.])

    def test_measurement_is_not_future_or_zero_filled(self):
        t=np.array([.25,.5,.75])
        p=np.array([[0.,0.],[0.,0.],[np.nan,np.nan]])
        gt=SimpleNamespace(time=np.array([.1,.25,.49,.51,.75,1.2]),
            points=np.array([[0,0],[5.1,0],[5.1,0],[6.,0],[0,0],[0,0]]),use=np.ones(6,bool))
        stages={'prior':p,'proposal':p,'display':p}
        error,h,c=replay.details(t,stages,gt)
        self.assertEqual(h['missing'],3)
        self.assertEqual(h['earlyFailure'],2)
        self.assertEqual(h['lateFailure'],1)
        self.assertEqual(h['beyondTickReach'],2)
        self.assertEqual(c[5]['000'],6)
        self.assertTrue(np.isnan(error[[0,4,5]]).all())

    def test_baseline_on_toy_network(self):
        net=beam.Network(dict(nodes=[dict(id=i,position=[i*3.,0.]) for i in range(7)],
            edges=[dict(source=i,target=i+1) for i in range(6)]),1.)
        paths=display.Paths(net)
        t=np.arange(1,31)*.25
        x=np.full((len(t),24),1.2)
        x[12:15]=0.
        ok=np.ones(len(t),bool)
        ok[6]=False
        values=(t,x,np.zeros(len(t)),ok,np.array([.1,0.]))
        sp=model.signals(Fake(),x,ok)[0]
        actual,flags=replay.connected(paths,values,sp)
        _,(_,truth),target=next(k for k in follow.variants(paths,values,Fake()) if k[0]=='agree')
        np.testing.assert_allclose(actual['display'],truth,equal_nan=True)
        self.assertEqual(flags,target)
        self.assertEqual(flags['fast']+flags['unlinked'],0)

    def test_frozen_fit(self):
        f=read('freeze.json')
        self.assertEqual(f['inputs'],model.lock())
        fit=f['train']
        self.assertEqual(fit['training'],dict(graph=42,optical=73,opticalPersons=8))
        self.assertEqual(len(set(fit['folds'])),4)
        for k,h in fit['prior'].items():
            self.assertEqual(h,read('../pace_transfer/distance.json')['weights'][k])

    def test_same_split_and_controllers(self):
        d=read('metrics.json')
        self.assertTrue(d['reusedDevelopment'])
        self.assertFalse(d['fieldVerified'] or d['testOpened'] or d['stationTracks'])
        self.assertEqual(d['frozen'],model.stamp(model.HERE/'freeze.json'))
        for name in ('original','joint'):
            self.assertEqual(d['graph'][name]['display'],read('../pace_transfer/zone.json')['scores'][name])
            self.assertEqual(d['distance'][name],read('../pace_transfer/distance.json')['scores'][name])
        self.assertEqual(d['checks'],evaluate.criteria(d['distance'],d['graph']))
        self.assertEqual(d['accept'],all(d['checks'].values()))

    def test_branch_vote_is_limited_to_reachable_edges(self):
        from progress_lag import vote
        net=beam.Network(dict(nodes=[dict(id=i,position=xy) for i,xy in enumerate(
            [[0.,0.],[4.,0.],[0.,5.],[4.,5.]])],edges=[dict(source=0,target=1),dict(source=2,target=3)]),1.)
        paths=display.Paths(net)
        start=paths.nearest(np.array([0.,0.]))
        e=np.array([paths.nearest(np.array([0.,5.]))[0],start[0]])
        hyp=(e,np.ones(2),np.ones(2),np.zeros(2),np.array([0.,.01]))
        self.assertEqual(vote.choose(paths,start,0,0.,hyp),1)

    def test_vote_cannot_change_frozen_prior(self):
        from progress_lag import vote
        lock=read('vote-lock.json')
        for name,digest in lock['inputs'].items():
            self.assertEqual(model.stamp(model.HERE/name),digest)
        self.assertEqual(lock['model'],read('freeze.json')['train']['prior']['joint'])
        v=read('vote.json')
        self.assertEqual(v['frozen'],model.stamp(model.HERE/'vote-lock.json'))
        self.assertTrue(v['reusedDevelopment'])
        self.assertFalse(v['testOpened'] or v['fieldVerified'] or v['stationTracks'])
        d=v['comparison']
        self.assertEqual(d['agree'],read('metrics.json')['graph']['joint'])
        for k in ('3','5'):
            self.assertEqual(d['vote']['stages'][k]['prior'],d['agree']['stages'][k]['prior'])
        self.assertEqual(v['accept'],vote.acceptable(d))
        for k in ('fast','unlinked','missing'):
            self.assertEqual(d['vote']['display'][k],0)

    def test_errors_and_recovery_denominators(self):
        d=read('metrics.json')
        for k,group in d['graph'].items():
            t=group['display']
            self.assertEqual((t['marks'],t['trips']),(1034,64))
            self.assertEqual(t['episodes']-t['recovered'],t['lostAtEnd'])
            self.assertEqual(t['marks']-t['hit5'],t['missing']+sum(group['errors'].values()))
            for distance,counts in group['stages'].items():
                self.assertEqual(sum(counts['cells'].values()),t['marks'])
                self.assertEqual(counts['display'],t['hit'+distance])
                self.assertEqual(counts['proposal']-counts['proposalLost']+counts['displaySaved'],counts['display'])
            self.assertEqual(d['distance'][k]['all']['10']['walks'],26)
            self.assertEqual(d['distance'][k]['all']['10']['n'],196)
            self.assertEqual(d['distance'][k]['all']['10']['unlabelled'],1)
