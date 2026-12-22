"""Independent split, receipt clock, geometry and forecast integrity tests."""
import io
import unittest
from unittest.mock import Mock
import numpy as np
from uah_trial import (survey as sv, tracker, landings, calibration, radio,
                       release, compare, model)


class Trial(unittest.TestCase):
    def test_both_phones_excluded_together(self):
        for route in (1,2,4):
            ref,test = sv.split(route)
            self.assertEqual({r for r,h in test},{route})
            self.assertEqual({h for r,h in test},{3,4})
            self.assertTrue(all(r != route for r,h in ref))
            self.assertEqual(set(ref)|set(test),set(sv.ALL))
        for r in (3,5):
            with self.assertRaises(ValueError):
                sv.member((r,3))
        with self.assertRaises(ValueError):
            release.names(1)

    def test_known_start_limited_reader(self):
        raw = io.BytesIO(b'2.50,40.,-3.,2,20\nnever read this second row\n')
        raw.close = Mock()
        a = Mock()
        a.open.return_value = raw
        start = release.launch(a,3,np.array([40.,-3.]))
        self.assertEqual(raw.readline(),b'never read this second row\n')
        np.testing.assert_equal(start,[2.5,40.,-3.,2])
        a.read.assert_not_called()
        for line in (b'2.,-3.,40.,1,20',b'2.,40.,-3.,0,21',b'2.,40.,-3.,8,20',b'2.,nan,-3.,0,20'):
            with self.assertRaises(ValueError):
                release.parse(line,np.array([40.,-3.]))

    def test_survey_cursor_is_not_a_scoring_mask(self):
        a = b'POSI;1;1;40;-3;0;20\nPOSI;2;2;40;-3;0;20\n'
        b = b'POSI;2.2;3;40;-3;0;20\n'
        origin = np.array([40.,-3.])
        self.assertEqual(len(sv.port.LAUNCH.findall(sv.coalesce(a+b,origin))),2)
        with self.assertRaises(ValueError):
            sv.coalesce(a+b.replace(b'0;20',b'1;20'),origin)
        y = sv.port.release.parse(a+b)['POSI']
        e = compare.evaluate(np.array([1.5,2.]),np.zeros((2,3)),y,origin)
        self.assertEqual(len(e),2)

    def test_no_unseen_slots_or_filler_locations(self):
        record = dict(tick=np.array([1,1,1,1,2]),token=np.array([15,16,17,18,99]),
                      age=np.ones(5),rss=np.full(5,-66.))
        ticks, vec, delay = radio.matrix(record,np.array([16,17,18]))
        np.testing.assert_equal(ticks,[1])
        self.assertEqual(vec.shape,(1,3))
        np.testing.assert_allclose(delay,1.)
        record['token'][:] = 300
        self.assertFalse(len(radio.matrix(record,np.array([16,17,18]))[0]))

    def test_profile_speed_gaps_and_no_labels(self):
        with self.assertRaises(ValueError):
            compare.profile(np.array([[1.,1.,1.],[4.,4.,1.]]))
        with self.assertRaises(ValueError):
            tracker.estimate(dict(t=np.arange(2),reference=[]),None,{}, {})
        cloud = tracker.Cloud(0j,0,None)
        a = cloud.update(.7,0,1,0,[np.nan]*3)
        b = cloud.update(.7,0,1,1,[np.nan]*3,available=False)
        self.assertEqual(a[:2],(0.,0.))
        self.assertTrue(np.isnan(b).all())

    def test_prefix_invariance_even_with_pressure_and_wireless(self):
        n = 85
        imu = dict(v=np.full(n,.65+0j),turn=np.zeros(n),quality=np.full(n,.8))
        a = dict(t=np.arange(n)/2,s=np.zeros((n,3)),gps=np.full((n,3),np.nan),
                 start=np.array([0.,40.,-3.,0.]),origin=np.array([40.,-3.]),
                 height=4.3, pressure=np.linspace(1000.,999.2,n+1))
        a['s'][3] = np.nan
        burst = (np.array([6.+0j,8.+2j]),np.array([0,1]),np.array([.65,.75]),
                 np.array([.88,.92]),.6)
        obs = {k:burst for k in range(0,n,6)}
        cores = np.array([20.+2j])
        output = tracker.estimate(a,None,imu,obs,cores=cores)
        compare.profile(output)
        for k in (1,6,37,63):
            cut = dict(a,t=a['t'][:k],s=a['s'][:k],gps=a['gps'][:k],pressure=a['pressure'][:k+1])
            views = tracker.estimate(cut,None,{u:v[:k] for u,v in imu.items()},
                                     {i:o for i,o in obs.items() if i<k},cores=cores)
            np.testing.assert_array_equal(views,output[:k])

    def test_calibration_and_vertical_unknown(self):
        ratio = np.full(19,1.14*np.exp(.18j))
        scale,yaw = calibration.solve([np.r_[ratio,-12.-2j]])
        self.assertAlmostEqual(scale,1.14)
        self.assertAlmostEqual(yaw,.18)
        np.testing.assert_equal(landings.activity(np.array([np.nan]*4),4.),np.zeros(3))

    def test_cut_removes_positions_and_after_cut_receipts(self):
        data = b'POSI;bad\nGYRO;0.7;0;1;2;3;9\nACCE;0.8;0;1;2;3;9\n'
        self.assertEqual(model.cut(data,.7),b'GYRO;0.7;0;1;2;3;9')


if __name__=='__main__':
    unittest.main()
