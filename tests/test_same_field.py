"""Regression checks without loading real sensor archives."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from same_field import cache as c


class SameField(TestCase):
    def test_config(self):
        self.assertEqual(c.SETTINGS,dict(n_estimators=64,max_depth=12,min_samples_leaf=4,
                         random_state=17113,n_jobs=1,class_weight='balanced'))

    def test_disjoint_split_and_reverse(self):
        rows=[np.array([[0.,0.,0.,1.],[1.,0.,a,1.]]) for a in range(1,5)]
        seqs=rows+[w[::-1] for w in rows]
        labels=c.folds(seqs).tolist()
        seen=[]
        for train,held in c.session.groups(labels):
            self.assertFalse(set(train)&set(held))
            self.assertEqual(held[0]+4,held[1])
            seen.extend(held)
        self.assertEqual(sorted(seen),list(range(8)))

    def test_raw_features_and_corrected_motion(self):
        n=24
        t=np.arange(1,n+1)*.5
        v=np.full(n,.1+0j)
        active=v*2
        prior=np.c_[np.cumsum(active.real),np.zeros((n,2))]
        d=dict(t=t,start=np.zeros(4),ref=np.array(0j),v=v,active=active,prior=prior)
        x=np.ones((n,3))
        ok=np.zeros(n,bool)
        row=dict(raw=d,field=(x,ok))
        cells=np.array([[10.,4.,0.],[12.,4.,0.],[90.,2.,0.]])
        model=(cells,None,np.ones(15,bool))
        calls=[]
        def mock(tree,inputs):
            calls.append(inputs)
            return np.tile([1.,0.,0.],(len(inputs),1))
        with patch.object(c.fit,'infer',side_effect=mock):
            b=c.query(row,model,n)
            a=c.query(row,model,12)
        np.testing.assert_allclose(calls[0],c.fit.causal(x,v,'field'))
        np.testing.assert_allclose(a,b[:12])
        np.testing.assert_allclose(b,prior,atol=1.e-9)

    def test_score_no_interpolation(self):
        t=np.array([.5,1.,1.5])
        y=np.array([[0.,0.,0.,0.],[.9,0.,0.,0.],[1.1,0.,0.,0.]])
        old=np.array([[5.,0.,0.],[0.,0.,1.],[0.,0.,0.]])
        new=np.array([[np.nan]*3,[3.,0.,0.],[0.,0.,0.]])
        stats=c.score(t,old,new,y,np.zeros(2))
        self.assertEqual([stats[k] for k in ('marks','prior_pass5','base_pass3',
                          'lost','gained','base_missing')],[2,1,1,1,1,1])

    def test_forbidden_splits(self):
        with self.assertRaises(Exception):
            next(c.walks('validation'))
        with self.assertRaises(Exception):
            c.read('2018',-1,None,None,None,None)
