from copy import deepcopy
import unittest
import numpy as np
from stair_placement.study import HERE,BEFORE,gate_weights,mixture,accept,review,version

class Fixed:
    def __init__(self,p):
        self.p=np.array(p,float)
    def predict_proba(self,v):
        return np.repeat(self.p[None,:],len(v),axis=0)

class Placement(unittest.TestCase):
    def test_balance(self):
        subjects=np.repeat([0,1,2],[4,6,8])
        target=np.arange(len(subjects))%2
        w=gate_weights(subjects,target)
        for s in range(3):
            for c in range(2):
                self.assertAlmostEqual(sum(w[(subjects==s)&(target==c)]),3)
    def test_soft_decision(self):
        x=np.zeros((5,172))
        h,p=Fixed([0,1,0]),Fixed([0,0,1])
        for amount in (0,.25,1.):
            prob,w=mixture((Fixed([1.-amount,amount]),h,p),x)
            np.testing.assert_array_equal(prob[:,1],np.full(len(x),amount))
            np.testing.assert_array_equal(prob[:,2],1.-w)
            np.testing.assert_array_equal(prob.sum(1),np.ones(len(x)))
        with self.assertRaises(Exception):
            mixture((Fixed([1,0]),h,Fixed([0,.5,0])),x)

    def test_no_subgroup_sacrifice(self):
        a=dict(hit=15,allFour=1,extra=2,perPosition={'hand':dict(hit=3,up=1)})
        b=deepcopy(a)
        self.assertFalse(accept(a,b))
        b['perPosition']['hand']['up']=2
        self.assertTrue(accept(a,b))
        b['perPosition']['hand']['hit']=4
        self.assertFalse(accept(a,b))
        b['hit']=16
        self.assertTrue(accept(a,b))
        b['extra']=3
        self.assertFalse(accept(a,b))
        b['extra']=1
        b['allFour']=0
        self.assertFalse(accept(a,b))

    def test_same_hard_examples(self):
        f=review.read(HERE/'freeze.json')
        base=review.read(BEFORE/'freeze.json')
        self.assertEqual(f['version'],version())
        self.assertTrue(f['trainingOnly'])
        self.assertEqual(f['users'],20)
        self.assertEqual(base['selectionDigest'],f['mining'])
        self.assertEqual(f['assignment']['examples'][0],3*f['assignment']['examples'][1])
        np.testing.assert_array_equal(np.add(f['hand']['examples'],f['pocket']['examples']),
                base['models']['expanded_axes']['examples'])

    def test_report(self):
        d=review.read(HERE/'development.json')
        self.assertEqual(d['training'],review.stamp(HERE/'freeze.json'))
        self.assertEqual(d['checks'],52)
        self.assertFalse(d['stationTracks'] or d['fieldVerified'] or d['sealedUsersRead'])
        self.assertTrue(d['developmentReuse'])
        before=review.read(BEFORE/'development.json')['arms']['expanded_axes']
        n=d['combined']
        self.assertEqual(accept(before,n),d['meetsDevelopmentRule'])
        self.assertEqual(n['total'],432)
        self.assertEqual(len(set(sum(v.values()) for v in d['placement'].values())),1)
        self.assertEqual(n['hit'],sum(q['hit'] for q in n['perPosition'].values()))
        self.assertEqual(n['extra'],sum(q['extra'] for q in n['perPosition'].values()))
        for q in n['perPosition'].values():
            self.assertEqual(q['hit']+q['held']+q['opposite'],108)
            self.assertEqual(q['up']+q['down'],q['hit'])

if __name__=='__main__':
    unittest.main()
