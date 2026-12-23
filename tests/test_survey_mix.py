import unittest
import numpy as np
from survey_mix import portable,verify,read,survey,fit,evaluate


class Portable(unittest.TestCase):
    def test_flat_tree(self):
        doc=dict(format=1,width=64,variant='mixed',bias=-1.,trees=[[[0,.5,1,2],.5,1.]]*140)
        model=portable.Model(doc)
        self.assertEqual(model.predict([[.5]*64,[1]*64]),[69,139])

    def test_broken_inputs(self):
        model=portable.load('route')
        for row in ([1.]*63,[2.]*65,[float('nan')]*64):
            with self.assertRaises(ValueError):
                model.one(row)
        for key in ('','../other','anything'):
            with self.assertRaises(ValueError):
                portable.load(key)

    def test_bad_tree(self):
        doc=read('weights-route')
        for node in ([[13,1,0,1],0.],[[64,1.,1,2],0.,0.],[[2,1.,1,1],0.],
                     [float('inf')],[1.,1.],[[0,0.,1,2],0.]):
            doc['trees'][0]=node
            with self.assertRaises(ValueError):
                portable.Model(doc)

    def test_roundtrip(self):
        rng=np.random.default_rng(62)
        x=rng.normal(0,3,(400,64)).astype('f4')
        m=fit.tr.HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=4,early_stopping=False,
                    random_state=13).fit(x,x[:,5]+x[:,14])
        doc=fit.serialize(m,'mixed')
        np.testing.assert_allclose(portable.Model(doc).predict(x),m.predict(x),atol=1.e-12,rtol=0.)


class Models(unittest.TestCase):
    def test_split(self):
        samples=[np.array([[0.,0.,4.,0.],[1.,1.,4.,0.]]) for _ in range(8)]
        for _,ref,query in survey.folds(samples):
            self.assertFalse(set(ref)&set(query))
            self.assertEqual(len(query),2)
        with self.assertRaises(ValueError):
            list(survey.folds(samples[:2]))
        for i in (-1,22):
            with self.assertRaises(ValueError):
                survey.path('2018',i)

    def test_equal_views(self):
        n=36
        for mode in evaluate.MODES:
            w=dict(t=np.arange(n)/2,v=np.zeros(n,complex),s=np.zeros((n,3)),z=np.zeros((n//2,8),complex),
                   score=np.zeros((n//2,8)))
            models={k:portable.load(k) for k in portable.VARIANTS}
            d,c=evaluate.screens(mode,w,w['s'],models,n)
            for key,a in d.items():
                np.testing.assert_array_equal(w['s'],a)
                self.assertEqual(c[key],0)
            self.assertEqual(len(evaluate.serial(w,w['s'],d)),8*(17*n+24*(n//2)))

    def test_training_totals(self):
        verify.training()

    def test_delayed_screen(self):
        from survey_mix.reach import alternatives,possible
        z=np.array([[2.+0j,5.+0j],[2.1+0j,6.+0j]])
        valid=np.array([[False,True],[False,True]])
        self.assertEqual(alternatives(z,valid,1+0j,0j,0j,0j,7.+0j)['immediate'],0)
        self.assertEqual(alternatives(z,valid,1+0j,0j,0j,0j,5.8+0j)['immediate'],1)
        self.assertEqual(possible(np.zeros(4,complex),2,7.+0j),{'1':0,'2':1})

    def test_late_oracle(self):
        from survey_mix.lead import simulate
        z=np.zeros(12,complex)
        f=np.ones(12,bool)
        starts=np.zeros(12,int)
        points=z+8
        self.assertEqual(simulate(z,z,z,f,starts,points,f,8.,1),(1,0))
        self.assertEqual(simulate(z,z,z,f,starts,points,f,8.,8),(1,1))
        self.assertEqual(simulate(z,z,z,f,starts,points,~f,8.,8),(0,0))

    def test_published(self):
        verify.verify()
