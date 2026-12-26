import unittest
import numpy as np
from stair_evidence.vectors import HERE,review,raw,signals
from stair_evidence.components import project,features
from stair_evidence.learning import separate,folds,train_arrays
from stair_evidence.study import version,compare

class TestEvidence(unittest.TestCase):
    def test_immutable_split(self):
        with self.assertRaises(Exception):
            signals('sealed')
        users=np.repeat(np.arange(20),np.arange(20)+1)
        m=list(folds(users))
        self.assertEqual(len(m),4)
        np.testing.assert_array_equal(np.sum(m,axis=0),np.ones(len(users)))
        for f in m:
            self.assertFalse(set(users[f])&set(users[~f]))
        with self.assertRaises(Exception):list(folds(np.arange(19)))

    def test_requires_clear_walk_neighborhood(self):
        labels=np.ones(1300,dtype=int)
        labels[500]=3
        labels[1000]=4
        t=np.array([0,199,200,299,300,500,700,701,799,800,1000,1201])
        expected=np.array([0,0,1,1,0,0,0,1,1,0,0,0],bool)
        np.testing.assert_array_equal(separate(labels,t),expected)
        self.assertFalse(separate(np.zeros(501),np.arange(501)).any())

    def test_window_causality(self):
        x=np.random.default_rng(132).normal(size=(973,2,3))
        x[:,0,2]+=9.8
        n=np.linalg.norm(x,axis=2)
        times,f=features(n,x)
        self.assertEqual(f.shape,(21,172))
        for cut in [0,1,158,160,199,200,351,420,712,944]:
            t,y=features(n[:cut],x[:cut])
            np.testing.assert_array_equal(times[times<cut],t)
            np.testing.assert_allclose(f[times<cut],y,atol=1e-6)
        # Future samples in another window must not change an older decision.
        x[200:]*=40
        np.testing.assert_allclose(project(x)[:2],f[:2,82:],atol=1e-6)

    def test_rigid_rotation_and_stationary(self):
        r=np.random.default_rng(23)
        q,_=np.linalg.qr(r.normal(size=(3,3)))
        if np.linalg.det(q)<0:q[:,0]*=-1
        x=r.normal(size=(560,2,3))
        x[:,0,0]+=9.7
        np.testing.assert_allclose(project(x),project(x@q),atol=1e-5,rtol=1e-5)
        x[:]=0
        self.assertTrue(np.isfinite(project(x)).all())
        x[:,0,0]=9.8
        self.assertTrue(np.isfinite(project(x)).all())
        x[-1,0,0]=np.nan
        with self.assertRaises(Exception):project(x)

    def test_subject_weight(self):
        users=np.repeat([0,1,2],[3,6,12])
        target=np.arange(len(users))%3
        _,y,w=train_arrays(np.ones((len(users),3)),target,users,np.ones(len(users),bool))
        for k in range(3):
            for tag in range(3):
                self.assertAlmostEqual(w[(users==k)&(y==tag)].sum(),len(users)/9)
        b=np.array([[True,False],[True,False]])
        self.assertEqual(compare(b,b.T),dict(both=1,previousOnly=1,newOnly=1,neither=1))

    def test_frozen_training(self):
        doc=review.read(HERE/'freeze.json')
        self.assertTrue(doc['trainingOnly'])
        self.assertEqual(doc['version'],version())
        self.assertEqual(doc['users'],20)
        self.assertEqual(doc['recordings'],48)
        self.assertEqual(doc['streamChecks'],48*4*3)
        self.assertEqual(sum(r['heldUsers'] for r in doc['folds']),20)
        for key,source in [('quietWalk','eligible'),('additional','additional'),('selected','selected')]:
            self.assertEqual(doc[key],sum(f[source] for f in doc['folds']))
        prior=review.read(raw.HERE/'freeze.json')['models'][1]
        self.assertEqual(doc['models']['original_norm'],prior)
        for key,r in doc['models'].items():
            self.assertEqual(r['width'],82 if 'norm' in key else 172)
            self.assertEqual(r['examples'][1:],prior['examples'][1:])
            self.assertEqual(r['examples'][0]-prior['examples'][0],doc['additional'] if 'expanded' in key else 0)

    def test_control_matches_earlier_metrics(self):
        d=review.read(HERE/'development.json')
        self.assertEqual(d['frozen'],review.stamp(HERE/'freeze.json'))
        self.assertTrue(d['developmentReuse'])
        self.assertFalse(d['sealedUsersRead'] or d['fieldVerified'] or d['stationTracks'])
        self.assertEqual(d['overview']['participants'],6)
        self.assertEqual(d['overview']['stairSegments'],108)
        for row in d['arms'].values():
            self.assertEqual(row['total'],432)
            p=row['perPosition']
            self.assertEqual(sum(s['hit'] for s in p.values()),row['hit'])
            self.assertEqual(sum(s['extra'] for s in p.values()),row['extra'])
            self.assertEqual(sum(s['farWalk'] for s in p.values()),row['farWalk'])
            for s in p.values():
                self.assertEqual(s['hit']+s['opposite']+s['held'],108)
                self.assertEqual(s['up']+s['down'],s['hit'])
        a=d['arms']['original_norm']
        b=d['arms']['expanded_axes']
        self.assertEqual([a[k] for k in ('hit','allFour','extra','farWalk')],[271,37,373,285])
        self.assertEqual(d['meetsDevelopmentRule'],b['hit']>=a['hit'] and b['allFour']>=a['allFour'] and
                         b['extra']<a['extra'] and b['farWalk']<a['farWalk'])
        for key,which in [('pairedAll','allFour'),('paired','hit')]:
            pairs=d[key]
            self.assertEqual(pairs['both']+pairs['previousOnly'],a[which])
            self.assertEqual(pairs['both']+pairs['newOnly'],b[which])
            self.assertEqual(sum(pairs.values()),108 if key=='pairedAll' else 432)

if __name__=='__main__':
    unittest.main()
