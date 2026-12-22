"""Signal map, screen, independent split and trajectory invariants for a clean clone."""
import json
import unittest
import numpy as np
from . import join,live,independence,replay,recover_eval,distant
from .test_passage import fixture
from . import selection,online,verify_live
from .train import HERE,load
from .predict import rank
from .fingerprint import series,HISTORY,LAGS
from .recovery import CatchUp
from .control import goal


def read(k):
    return json.loads((HERE/(k+'.json')).read_text('utf8'))


class TestStream(unittest.TestCase):
    def test_provenance(self):
        for name,module in [('join',join),('recovery',recover_eval),('replay',replay),
                            ('independence',independence),('distant',distant)]:
            self.assertEqual(module.lock(),read(name+'_lock'))

    def test_search_while_walking(self):
        d,inputs,atlas=fixture()
        x,m,packet=inputs
        atlas['keys']=np.arange(packet.shape[1])
        model=load(HERE/'dense.npz')
        s=live.Search(atlas,model)
        d['take'][31:41]=True
        d['radio']=np.arange(len(x))%32>12
        packet[~d['radio']]=0.
        m[35:63]=False
        d['prior'][48]=np.nan
        z=atlas['z']+.45+.3j
        b=rank(atlas,model,series(d['v'],*inputs),d['prior'],d['v'],d['take'])
        out=join.target(d,z,b)
        result=[]
        for j,v in enumerate(d['v']):
            s.observe(v,d['prior'][j],x[j],m[j],packet[j],d['take'][j])
            result.append(s.fix(d['prior'][j,2],v,z[j],d['radio'][j]))
        np.testing.assert_allclose(out,np.array(result),rtol=0.,atol=1.e-4)
        self.assertEqual(len(s.samples),HISTORY)
        self.assertEqual(len(s.hits),LAGS[-1]+1)
        self.assertEqual(len(s.history),24)

    def test_radius_only_from_recent_signals(self):
        d,_,atlas=fixture()
        z=atlas['z']
        q=dict(z=z[:,None]+9.,w=np.ones((len(z),1)))
        d['radio']=np.ones(len(z),bool)
        np.testing.assert_allclose(join.target(d,z,q),z)
        d['radio'][60:]=False
        p=join.target(d,z,q)
        np.testing.assert_allclose(p[:72],z[:72])
        np.testing.assert_allclose(p[72:],goal(d,z,q,12.)[72:])
        self.assertGreater(abs(p[72]-z[72]),1.)

    def test_recovery(self):
        e=CatchUp(0j,'recover')
        self.assertEqual(e.step(0,0j,12j,0j,.9,.2,False),0j)
        self.assertEqual(e.step(0,0j,0j,0j,.9,.2,False),0j)
        self.assertFalse(e.live)
        e.step(0,0j,11j,0j,.9,.2,False)
        self.assertEqual(abs(e.step(0,0j,11j,0j,.9,.2,False)),2.25)
        self.assertTrue(e.live)
        e.step(1,0j,11j,0j,.9,.2,False)
        self.assertFalse(e.live)

    def test_independence(self):
        rng=np.random.default_rng(712)
        a=rng.normal(size=(122,4))
        b=rng.normal(size=(120,4))
        bank={}
        independence.training(bank,a)
        self.assertEqual(independence.overlap(b,bank),0)
        b[7:39,1:]=a[32:64,1:]
        self.assertEqual(independence.overlap(b,bank),1)
        data=read('independence')
        for y in data:
            if y!='all':
                self.assertEqual(data[y]['sensor']['same_windows'],0)
                self.assertEqual(data[y]['development']['seen_route'],0)
        self.assertEqual(data['all']['development']['seen'],685)

    def test_replay(self):
        for s in read('replay_steady').values():
            self.assertGreater(s['ticks'],1000)
            self.assertLess(s['max_m'],.001)
            self.assertLess(s['max_goal_m'],.001)

    def test_control_costs(self):
        stats=read('joint')
        for mode,count in zip(('full','sparse','none'),(627,565,544)):
            r=stats[mode]
            s=r['scores']['all']['steady']
            self.assertEqual(s['pass5'],count)
            self.assertEqual(s['pass5']+s['wrong_floor_only']+s['wrong_xy_only']+
                             s['wrong_both']+s['missing'],691)
            self.assertLess(r['motion']['steady']['reverse_pct'],r['motion']['prior']['reverse_pct'])
            self.assertEqual(r['diagnosis'].get('steady_large',0),0)
            self.assertGreater(r['diagnosis']['both_large'],0)
            self.assertEqual(s['floor_count'],r['scores']['all']['prior']['floor_count'])
            self.assertEqual(s['pass5']-r['scores']['all']['prior']['pass5'],s['gain']-s['loss'])
            self.assertEqual(read('distant')[mode]['scores']['all']['steady']['pass5'],count)

    def test_agreement_current_only(self):
        n=85
        v=np.full(n,.4+0j)
        t=np.arange(n)
        p=v.cumsum()
        prior=np.c_[p.real,p.imag,t>=50]
        take=np.zeros(n,bool)
        take[42:46]=True
        radio=(t%40<20)
        d=dict(active=v,prior=prior,take=take)
        qs=np.ones((n,2))*.5
        z=np.stack([p,p+.2j],axis=1)
        q=dict(z=z,w=qs)
        lookup=dict(z=z.copy(),w=qs.copy())
        rough=p+14.
        choices=distant.investigate(d,rough,q,lookup)[0]
        expected=selection.choose(radio,choices)
        cursor=online.Reselect()
        a=[cursor.step(prior[j,2],v[j],rough[j],radio[j],take[j],z[j],qs[j],z[j],qs[j])
           for j in t]
        np.testing.assert_allclose(a,expected,rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(expected[42:46],rough[42:46])
        self.assertTrue((abs(expected-rough)>0.).any())
        self.assertLessEqual(abs(expected-rough).max(),8.+1.e-12)
        self.assertEqual(len(cursor.rows),24)

    def test_final(self):
        self.assertEqual(selection.lock(),read('selection_lock'))
        self.assertEqual(verify_live.lock(),read('online_lock'))
        for m,n in zip(('full','sparse','none'),(628,574,556)):
            r=read('selection')[m]
            s=r['scores']['all']['selected']
            a=r['diagnosis']
            self.assertEqual(s['pass5'],n)
            self.assertEqual(a['target']-a['late']+a['screen_fix'],n)
            self.assertEqual(a['same_missed']+a['late'],s['wrong_xy_only'])
            self.assertEqual(a.get('cap',0),0)
            self.assertEqual(s['references'],691)
            self.assertEqual(s['jumps_over_3m'],0)
            self.assertEqual(s['pass5']-r['scores']['all']['prior']['pass5'],s['gain']-s['loss'])
            self.assertLess(r['motion']['selected']['reverse_pct'],r['motion']['prior']['reverse_pct'])
            t=read('online')[m]
            self.assertGreater(t['ticks'],1000)
            self.assertLess(t['max_m'],.001)
            self.assertLess(t['max_goal_m'],.001)
