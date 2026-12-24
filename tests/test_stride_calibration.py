"""Synthetic data and the checked development summary only."""
import json
import unittest

import numpy as np

from carry_cap.records import Walk
from stride_calibration import experiment as run,fit,metrics as m


def simulated(person=0):
    t = np.arange(1001)/100.
    x = np.c_[t,np.sin(t)*.2,np.cos(t)*.2,np.full(len(t),9.81)]
    y = np.c_[t,np.zeros_like(t),np.zeros_like(t),np.sin(t)]
    return Walk('WU','unknown',person,t,np.c_[t,t],np.ones(len(t),bool),x,y)


class TestStride(unittest.TestCase):
    def test_straight_line_and_turn_cancellation(self):
        d = np.array([[1,1],[1,-1]],complex)
        axis = np.array([[1,-1],[1,1]],complex)
        r = m.diagnostics(d,axis,np.full(d.shape,.5))
        np.testing.assert_allclose(r['length_bias'],[-1,-1])
        np.testing.assert_allclose(r['est_cancel']-r['true_cancel'],[1,-2])
        np.testing.assert_allclose(r['err'],[-2,1])
        np.testing.assert_allclose(r['true_direction_error'],[1,0])
        np.testing.assert_allclose(r['true_distance_error'],[2,2])

    def test_missing_window_and_heading_start(self):
        valid = np.ones(23,bool)
        valid[4] = False
        j,count = m.indices(valid,0,6)
        self.assertEqual(count,3)
        np.testing.assert_array_equal(j.ravel(),np.arange(6,18))
        d = np.ones(len(valid),complex)*1j
        d[:6] *= .1
        a = np.ones_like(d)
        self.assertEqual(m.launch(d,valid,a),(8,1j))
        self.assertEqual(m.launch(.01*d,valid,a),(None,None))

    def test_initial_alignment_does_not_correct_a_late_turn(self):
        t = np.arange(41)
        xy = np.c_[t,np.zeros(41)]
        ok = np.ones(40,bool)
        axis = np.full(40,1j)
        axis[4:] = -1j
        p = {key:np.ones(40) for key in fit.METHODS}
        r = m.summary([m.record(xy,ok,axis,p)])
        a = r['windows']['1']
        self.assertEqual((a['n'],a['vector_n']),(40,36))
        arm = a['models']['joint']
        self.assertEqual((arm['mae_m'],arm['vector_mae_m']),(0.,2.))
        self.assertEqual((arm['vector_size_mse'],arm['vector_angle_mse']),(0.,4.))

    def test_no_direction_during_stationary_walk(self):
        z = np.zeros((31,2))
        p = {key:np.ones(30)*.1 for key in fit.METHODS}
        r = m.summary([m.record(z,np.ones(30,bool),np.ones(30,complex),p)])
        self.assertEqual(r['with_launch'],0)
        arm = r['windows']['2']['models']['joint']
        self.assertEqual(arm['mae_m'],.2)
        self.assertIsNone(arm['vector_mae_m'])

    def test_split_rejects_repeat_participant_or_imu_block(self):
        for repeated_person in (True,False):
            split = fit.Split()
            split.check(simulated(),True)
            other = simulated(0 if repeated_person else 1)
            other.xy[:,0] += 1.
            other.acc[0 if repeated_person else -1,1] += 1.
            with self.assertRaises(ValueError):
                split.check(other,False)

    def test_equal_person_mass(self):
        w = fit.equal_people(['a']*90+['b']*10)
        np.testing.assert_allclose([w[:90].sum(),w[90:].sum()],[.5,.5])

    def test_sensor_prefix_and_model_bounds(self):
        frozen = dict(mean=np.zeros(88),std=np.ones(88),W=np.zeros((88,2)),
                      b=np.zeros(2),v=np.zeros(2),c=0.)
        w = simulated()
        x,angle,ok = fit.features(w.acc,w.gyro,frozen)
        self.assertTrue(ok.all())
        self.assertEqual(x.shape,(20,87))
        net = fit.train_model(x,np.linspace(.25,1.7,len(x)),[('WU',0)]*10+[('Tyrex',0)]*10)
        full,_,_ = fit.forecasts(w.acc,w.gyro,frozen,net)
        w.acc[501:,1] = 5.
        w.gyro[501:,3] = -2.
        after,course,_ = fit.forecasts(w.acc,w.gyro,frozen,net)
        np.testing.assert_allclose(angle[:10],course[:10])
        for key in fit.METHODS:
            np.testing.assert_allclose(full[key][:10],after[key][:10])
            self.assertTrue(((full[key]>=0.) & (full[key]<=1.5)).all())

    def test_regression_and_source(self):
        doc = json.loads(run.OUT.read_text('utf8'))
        run.verify(doc)
        q = doc['groups']['Tyrex']['pocket_running']['windows']['1']
        self.assertEqual((q['n'],q['excluded']),(230,9))
        self.assertEqual(q['models']['ipin']['bias_m'],-.551562)
        q['models']['joint']['cancellation_bias_m'] = -1.
        with self.assertRaises(ValueError):
            run.verify(doc)
        doc = json.loads(run.OUT.read_text('utf8'))
        doc['source']['fit.py'] = ''
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_fixed_length_direction_only(self):
        from stride_calibration import orientation
        y = np.array([1.+0j,1j])
        p = np.array([-1.+0j,-1j])
        r = orientation.compare(y,p,y)
        self.assertEqual(r['size_mae_m'],0.)
        self.assertEqual(r['original']['vector_mae_m'],2.)
        self.assertEqual(r['projected']['vector_mae_m'],0.)
        with self.assertRaises(AssertionError):
            orientation.compare(y,p,2*y)

    def test_direction_control(self):
        from stride_calibration import orientation
        doc = json.loads(orientation.OUTPUT.read_text('utf8'))
        orientation.check(doc)
        doc['groups']['hand_running']['joint']['n'] = 0
        with self.assertRaises(ValueError):
            orientation.check(doc)


if __name__=='__main__':
    unittest.main()
