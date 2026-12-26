"""Public release not required. Prefix, accounting, assignment and aggregate locks."""
import unittest
import numpy as np
from lift_walk import stairs,elevator,dataset,study
from lift_walk.dataset import HERE,require,review

class WalkStudy(unittest.TestCase):
    def test_assignment(self):
        names=[str(i) for i in range(32)]
        a=dataset.split(names+names)
        self.assertEqual(a,dataset.split(names[::-1]))
        self.assertEqual([list(a.values()).count(k) for k in ('train','validation','sealed')],[20,6,6])
        with self.assertRaises(Exception):
            dataset.load('sealed')
        self.assertEqual(len(dataset.fields()),26)
        self.assertEqual(dataset.UNITS,(5,3,4,6))

    def test_elevator_first_and_late(self):
        y=np.array([1,4,4,0,1,1,5,5,0,1,1,1,4])
        t=np.arange(len(y),dtype=float)
        trips=dataset.events(t,y)
        self.assertEqual(trips,[(1,3,1),(6,8,-1),(12,np.inf,1)])
        cats,lag,extra=elevator.match(trips,[(0,1),(2,1),(3,1),(11,-1)])
        self.assertEqual(cats,['early','hit','truncated'])
        self.assertEqual((lag,extra),([3.],2))
        cats,lag,extra=elevator.match(trips,[(6,1),(11.01,-1)])
        self.assertEqual(cats,['held','opposite','truncated'])
        self.assertEqual(extra,1)

    def test_rearm(self):
        t=np.arange(30)*.5
        p=np.zeros((30,5))
        p[:,0]=1
        for i in (0,5,14):
            p[i]=[0,1,0,0,0]
            p[i+2:i+4]=[0,0,0,1,0]
        self.assertEqual(elevator.fire(t,p,(.35,.65,2)),[(1.5,1),(8.5,1)])

    def test_features_are_causal_and_separable(self):
        r=np.random.default_rng(201)
        x=r.normal(size=(841,2))
        t,v=stairs.features(x)
        self.assertEqual(v.shape,(18,82))
        self.assertEqual((t[0],t[-1]),(159,839))
        for n in (0,1,159,160,199,401,722,840):
            q,m=stairs.features(x[:n])
            np.testing.assert_array_equal(q,t[t<n])
            np.testing.assert_allclose(m,v[t<n],atol=1e-6)
        x[:,1]=0
        z=stairs.features(x)[1]
        np.testing.assert_array_equal(z[:,:38],v[:,:38])
        self.assertTrue(np.isfinite(z).all())
        self.assertTrue(np.any(z[:,38:]!=v[:,38:]))

    def test_stair_order(self):
        t=np.arange(159,479,40)
        p=np.eye(3)[[1,1,1,2,2,0,2,2]]
        self.assertEqual(stairs.alerts(p,t),[(199,1),(319,-1),(439,-1)])
        self.assertEqual(stairs.alerts(p[:1],t[:1]),[])
        with self.assertRaises(Exception):
            stairs.alerts(p,t[::-1])

    def test_stair_misses_and_duplicates(self):
        y=np.array([0,1,2,2,2,3,1,1,5,4,3])
        fires=[(1,-1),(2,-1),(4,1),(5,-1),(8,1)]
        results,lags,other=stairs.tally(y,fires)
        self.assertEqual(results,[('opposite',1),('hit',-1),('held',-1)])
        self.assertEqual(lags,[0])
        self.assertEqual(other.tolist(),[0,1,0,0,0,1,1])

    def test_overlap_uses_two_trailing_windows(self):
        from lift_walk.delay import reasons
        y=np.ones(900,dtype=int)
        y[1:160]=2
        y[600:621]=3
        r=reasons(y,[(10,1),(100,1),(160,-1),(358,1),(359,1),(400,-1),(600,1)])
        self.assertEqual(dict(r),dict(repeat=1,overlapOpposite=1,overlapSame=1,far=1,farWalk=1,before=1))

    def test_error_analysis_does_not_rescore(self):
        d=review.read(HERE/'delay.json')
        self.assertTrue(d['postHoc'])
        self.assertEqual(d['diagnostic'],review.stamp(HERE/'delay.py'))
        self.assertEqual(d['validation'],review.stamp(HERE/'validation.json'))
        q=review.read(HERE/'validation.json')
        for name,row in d['statistics'].items():
            s=row['combined']
            self.assertEqual(sum(s.values())-s.get('farWalk',0),q['stairs'][name]['unmatched'])
            self.assertLessEqual(s.get('farWalk',0),s.get('far',0))

    def test_frozen_independent_people(self):
        f=review.read(HERE/'freeze.json')
        self.assertEqual(f['version'],study.version())
        self.assertTrue(f['trainOnly'])
        self.assertEqual(f['training']['participants'],20)
        self.assertEqual(f['training']['records'],48)
        self.assertEqual(f['training']['stairSegments'],347)
        self.assertEqual([m['width'] for m in f['models']],[38,82])
        self.assertEqual(f['models'][0]['examples'],f['models'][1]['examples'])
        old=review.read(HERE/'transfer.json')
        self.assertEqual(old['source'],f['data'])
        self.assertEqual(old['code'],f['version']['code']['elevator.py'])
        self.assertEqual(old['result']['rides'],3)
        self.assertTrue(old['onlyTrain'])

    def test_validation_counts(self):
        doc=review.read(HERE/'validation.json')
        self.assertEqual(doc['study'],review.stamp(HERE/'freeze.json'))
        self.assertFalse(doc['sealedUsersRead'] or doc['fieldVerified'] or doc['phoneTested'] or doc['stationTracks'])
        d=doc['validation']
        self.assertEqual(d['participants'],6)
        self.assertEqual(doc['windowChecks'],12*d['records'])
        self.assertEqual(doc['elevator']['rides'],d['liftRides'])
        for row in doc['elevator']['perPosition'].values():
            self.assertEqual(sum(row['counts'].values()),d['liftRides'])
        for kind in doc['stairs'].values():
            r=kind['perPosition']
            self.assertEqual(set(r),set(dataset.POSITIONS))
            self.assertEqual(kind['individual'],sum(a['counts']['hit'] for a in r.values()))
            self.assertEqual(kind['unmatched'],sum(a['unmatched'] for a in r.values()))
            for row in r.values():
                self.assertEqual(sum(row['counts'].values()),d['stairSegments'])
                self.assertEqual(row['correctUp']+row['correctDown'],row['counts']['hit'])
                self.assertEqual(row['unmatched'],sum(row['extras'].values()))
        pair=doc['pairedStairs']
        self.assertEqual(sum(pair.values()),d['stairSegments'])
        old,new=doc['stairs']['acceleration'],doc['stairs']['fused']
        self.assertEqual(old['allFour'],pair['both']+pair['baseOnly'])
        self.assertEqual(new['allFour'],pair['both']+pair['newOnly'])
        self.assertEqual(doc['considerForFollowup'],new['allFour']>old['allFour'] and new['unmatched']<=old['unmatched'])

if __name__=='__main__':
    unittest.main()
