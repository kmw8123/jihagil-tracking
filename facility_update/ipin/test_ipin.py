"""Only simulated signals and prior aggregate locks. No ground-truth walks."""
import unittest
import numpy as np

from .update import locate,targets,constrain
from .predict import HERE,read,registered
from .score import allocations
from unseen_site.static_map import locate as unchanged


def scene(baro=True,change=True):
    n=20
    w=dict(start=np.zeros(4),phase=np.ones(n,dtype=complex),
           phi=np.zeros(n),turn=np.zeros(n),hasgyro=True,
           p=np.full(n+1,1000. if baro else np.nan))
    raw=np.zeros((n,3),dtype=float)
    if change:
        raw[5:,2]=1
        if baro:
            w['p'][6:]-=.45
    layers={k:np.ones((300,300)) for k in (0,1)}
    d=layers,{k:(0j,1+0j,300,300) for k in layers},{}
    links={k:{'stairs':6+0j} for k in layers}
    return w,raw,d,[None]*n,links


class Check(unittest.TestCase):
    def test_intersection(self):
        links={0:{'a':2j,'b':1j},1:{'b':4j,'c':2j},2:{'b':1j}}
        p=[1000.,999.9]
        self.assertEqual(targets(links,0,1,p),[4j])
        self.assertEqual(targets(links,1,0,p),[1j])
        for a,b,q in ((0,2,p),(0,0,p),(0,-1,p),(0,1,[]),(0,1,[np.nan,1000]),(0,1,[1,0])):
            self.assertEqual(targets(links,a,b,q),[])

    def test_preserved_without_supported_change(self):
        for baro,change in ((False,True),(True,False),(False,False)):
            w,raw,d,obs,links=scene(baro,change)
            a=unchanged(w,raw,d,obs)
            b,event=locate(w,raw,d,obs,links)
            np.testing.assert_array_equal(a,b)
            self.assertFalse(event.any())

    def test_single_event_and_future_mask(self):
        w,raw,d,obs,links=scene()
        p,hit=locate(w,raw,d,obs,links)
        q=unchanged(w,raw,d,obs)
        np.testing.assert_array_equal(hit,np.arange(len(p))==5)
        np.testing.assert_array_equal(p[:5],q[:5])
        np.testing.assert_array_equal(p[:,2],q[:,2])
        self.assertGreater(p[5,0],q[5,0])
        self.assertLessEqual(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1).max(),1.500001)
        raw[11:,2]=0
        raw[11:,0]=4
        w['p'][12:]=np.nan
        w['turn'][11:]=1.25
        obs[11:]=[(1.+4j,0,3.)]*(len(p)-11)
        other,flags=locate(w,raw,d,obs,links)
        np.testing.assert_array_equal(other[:11],p[:11])
        np.testing.assert_array_equal(flags[:11],hit[:11])

    def test_no_force_and_support(self):
        w=np.repeat(.01,100)
        z=np.zeros(100,dtype=complex)
        constrain(w,z,[1000+2j,-1000+9j],np.random.default_rng(12))
        self.assertEqual(int(sum(z!=0)),5)
        self.assertTrue(np.isfinite(w).all() and (w>0).all())

    def test_dimensions_and_rotation(self):
        a={1:{'west':1j,'shaft_w':1+0j}}
        r={1:(1+2j,1j,10,10)}
        self.assertEqual(registered(a,r,False),{1:{'west':2+2j}})
        self.assertEqual(registered(a,r,True)[1]['shaft_w'],1+1j)
        maps=read(HERE/'pixels.json')
        self.assertEqual([len(maps[k]) for k in ('CAR','UJITI','UJIUB')],[1,3,6])
        ids=[k for site in maps.values() for layer in site.values() for k in layer]
        self.assertEqual(len(ids),54)
        self.assertEqual(sum(k.startswith('shaft_') for k in ids),15)

    def test_no_backdating(self):
        t=np.arange(1,41,dtype=float)
        visits=np.array([[v] for v in (0,1,3.999,4,14,14.001,20,21,40)])
        statuses=allocations(t,np.isin(t,[4,21]),visits)
        np.testing.assert_array_equal(statuses,[0,0,1,1,2,2,1,2])

    def test_aggregate_locks(self):
        if not (HERE/'summary.json').exists():
            self.skipTest('Registered aggregate not yet available')
        from .predict import pins
        locked=read(HERE/'locked.json')
        self.assertEqual(locked['source'],pins())
        scores=read(HERE/'summary.json')['scores']
        base=scores['learned_static']
        self.assertEqual((base['all']['hit5'],base['all']['points']),(123,607))
        for arm in scores.values():
            self.assertEqual(arm['no_baro'],base['no_baro'])
            self.assertEqual(arm['before_or_no_event'],base['before_or_no_event'])
            self.assertEqual(arm['all']['floor'],base['all']['floor'])
            self.assertEqual(arm['all']['gain']-arm['all']['loss'],arm['all']['hit5']-123)


if __name__=='__main__':
    unittest.main()
