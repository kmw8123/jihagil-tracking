"""Checks with invented two-dimensional geometry and public aggregate counts only."""
import unittest
import numpy as np
from corridor_alarm import reference as r
from map_filter.evaluate import read,stamp


class Reference(unittest.TestCase):
    def test_time_offset(self):
        x=np.array([[2.,1.,4.],[4.,5.,9.]])
        np.testing.assert_allclose(r.differences(x),r.differences(x+136.))
        np.testing.assert_array_equal(r.differences(x)[0],[1.,-2.,-3.])

    def test_solve(self):
        b=np.array([[0.,0.],[10.,0.],[0.,10.],[10.,10.]])
        point=np.array([2.,4.])
        d=r.distance(point,b)
        np.testing.assert_allclose(r.locate(b,d),point,atol=1.e-5)

    def test_train_scaler_and_ties(self):
        a=np.array([[1.,20.],[1.,30.],[1.,10.],[10.,400.]])
        z=r.standard(a,np.arange(4)<3)
        self.assertEqual(z[3,0],0.)
        np.testing.assert_allclose(z[:3].mean(0),0.,atol=1.e-10)
        result=r.neighbour(np.ones((4,2)),a,np.ones((1,2)))
        np.testing.assert_allclose(result[0],a.mean(0))

    def test_spatial_groups(self):
        p=np.array([[i,j] for i in range(7) for j in range(2)])
        self.assertEqual(len(set(r.folds(p,False))),14)
        f=r.folds(p,True)
        self.assertEqual(len(set(f)),3)
        np.testing.assert_array_equal(f[::2],f[1::2])

    def test_no_query_coordinate(self):
        b=np.array([[0.,0.],[10.,0.],[0.,10.],[10.,10.]])
        p=np.array([[1.,2.],[2.,3.],[3.,2.],[6.,7.]])
        delay=r.distance(p,b)
        strength=np.ones((4,4))
        folds=np.arange(4)
        one=r.estimate(p,b,strength,delay,folds)
        p[0]=[90.,90.]
        other=r.estimate(p,b,strength,delay,folds)
        for k in r.METHODS:
            np.testing.assert_array_equal(one[k][0],other[k][0])

    def test_missing(self):
        p=np.zeros((2,2))
        a=r.score(p,{'power':p,'delay':np.array([[np.nan,0.],[3.,4.]])})['delay']
        self.assertEqual([a[k] for k in ('points','hit3','hit5','miss','loss')],[2,0,1,1,1])

    def test_static_panel(self):
        d=read(r.HERE/'radio.json')
        self.assertEqual(stamp(r.HERE/'radio-lock.json'),d['source'])
        for k,v in read(r.HERE/'radio-lock.json').items():
            self.assertEqual(stamp(r.HERE/k),v)
        self.assertTrue(d['static'])
        self.assertFalse(d['vertical'] or d['phone'] or d['continuous'] or d['fieldVerified'])
        for name,row in d['results'].items():
            n,_,files=r.SCENES[name]
            self.assertEqual(row['points'],n)
            self.assertEqual(row['sources'],len(files))
            self.assertEqual(row['records'],10*n*len(files))
            self.assertEqual(row['sharedTimestampPoints'],0)
            for label in ('holdPoint','holdZone'):
                methods=row[label]
                for k in r.METHODS:
                    m=methods[k]
                    self.assertEqual(m['points'],n)
                    self.assertLessEqual(m['hit3'],m['hit5'])
                    self.assertLessEqual(m['hit5']+m['miss'],n)
                    self.assertEqual(m['gain']-m['loss'],m['hit5']-methods['power']['hit5'])
