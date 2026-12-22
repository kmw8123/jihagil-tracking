"""No measurements or numerical model files needed to run these checks."""
import json
import unittest
import numpy as np
from .run import switch,fix_mask,one,lock,HERE,ROOT


def read(path):
    return json.loads(path.read_text('utf8'))


class RecoveryTest(unittest.TestCase):
    def test_stacked_grid(self):
        a = np.array([[1.,2.,0.],[3.,4.,1.]])
        b = np.array([[6.,7.,0.],[9.,0.,1.],[3.,6.,2.]])
        p = np.array([[.1,.9],[.4,.6],[1.,0.]])
        q = np.array([[.4,.5,.1],[.2,.1,.7],[.0,.1,.9]])
        points,mass = switch((a,p),(b,q),np.array([True,False,True]))
        np.testing.assert_array_equal(points,np.vstack([a,b]))
        np.testing.assert_array_equal(mass[1],[0.,0.,.2,.1,.7])
        np.testing.assert_array_equal(mass[0],[.1,.9,0.,0.,0.])
        np.testing.assert_array_equal(mass.sum(1),np.ones(3))
        with self.assertRaises(ValueError):switch((a,p),(b,q),np.ones(3,int))
        with self.assertRaises(ValueError):switch((a,p),(b,q[:1]),np.ones(3,bool))

    def test_no_index_alias_or_future_fix(self):
        a = np.array([[1.,2.,0.],[3.,4.,1.]])
        b = a[::-1]
        p = np.tile([1.,0.],(8,1))
        take = np.array([0,1,1,1,0,0,0,1],bool)
        pts,mass = switch((a,p),(b,p),take)
        np.testing.assert_array_equal(pts[mass.argmax(1)],np.where(take[:,None],a[:1],b[:1]))
        for n in range(1,9):
            short = switch((a,p[:n]),(b,p[:n]),take[:n])[1]
            np.testing.assert_array_equal(short,mass[:n])

    def test_no_field_or_radio_no_vote(self):
        a = np.zeros((2,3))
        p = np.tile([1.,0.],(3,1))
        _,mass = switch((a,p),(a,np.zeros_like(p)),np.zeros(3,bool))
        self.assertFalse(mass.any())

    def test_actual_scan_expiration(self):
        t = np.arange(.5,34.,.5)
        data = dict(WIFI=np.array([[1.,0.,2412.,-70.],[31.,0.,2412.,-70.]]),
                    MAGN=np.zeros((0,5)),BLE4=np.zeros((0,2)))
        valid = fix_mask(t,data)
        np.testing.assert_array_equal(valid,((1.<=t)&(t<=7.))|(t>=31.))
        for n in (1,3,15,48,63):
            np.testing.assert_array_equal(fix_mask(t[:n],data),valid[:n])
        with self.assertRaises(ValueError):fix_mask(t,dict(data,BLE4=np.ones((1,2))))
        with self.assertRaises(ValueError):one(('2025','test',1))

    def test_results(self):
        self.assertEqual(lock(),read(HERE/'validation_lock.json'))
        results = read(HERE/'validation.json')
        old = read(ROOT/'radio_budget/validation.json')
        self.assertEqual(results['scores']['all']['prior']['pass5'],614)
        for group,values in results['scores'].items():
            for mode in ('sparse','none'):
                before = old['scores'][group][mode]
                now = values[mode]
                self.assertEqual(before['floor_count'],now['floor_count'])
                self.assertEqual(now['references'],before['references'])
                self.assertEqual(now['pass5']+now['wrong_xy_only'],now['floor_count'])
                self.assertEqual(now['jumps_over_3m'],0)
                for key,delta in results['changes'][group][mode].items():
                    self.assertEqual(delta,now[key]-before[key])
        for site,v in results['observations'].items():
            self.assertEqual(v['ticks'],v['with_radio']+v['field_only']+v['neither'])
            self.assertEqual(v['gyro'],old['reception'][site]['sparse']['gyro'])
            self.assertEqual(v['with_radio'],old['reception'][site]['sparse']['current_radio'])


if __name__=='__main__':unittest.main()
