"""Analytic checks of marker-level error accounting. No real observations."""
import unittest

import numpy as np

from outage import diagnostics as d


class Contributions(unittest.TestCase):
    def test_pure_initial_length_and_bearing_effects(self):
        row = d.decompose([4j, 0j, 0j], [3., 3., 3.], [3., 5., 3j])
        np.testing.assert_allclose(row['start_term'], [4., 0., 0.])
        np.testing.assert_allclose(row['length_term'], [0., 2., 0.])
        np.testing.assert_allclose(row['bearing_term'], [0., 0., np.sqrt(18)])
        np.testing.assert_allclose(row['angle'], [0., 0., 90.])

    def test_cross_terms_cancellation_and_rotation(self):
        initial = np.array([5., 2.-4j, 4j])
        truth = np.array([10., -3.+13j, 4j])
        pred = np.array([5., 6j, 6.-2j])
        a = d.decompose(initial, truth, pred)
        # Carrying five metres of error and undershooting by five cancels.
        self.assertEqual(a['end'][0], 0.)
        self.assertEqual(a['interaction'][0], -50.)
        np.testing.assert_allclose(sum(a[k+'_term'] for k in d.FACTORS), a['end'])
        np.testing.assert_allclose(a['start']**2+a['length2']+a['bearing2']+a['interaction'],
                                   a['end']**2)
        phase = np.exp(1.4j)
        b = d.decompose(initial*phase, truth*phase, pred*phase)
        for name in a:
            np.testing.assert_allclose(a[name], b[name], atol=1.e-10)

    def test_zero_displacements_have_no_heading(self):
        a = d.decompose([0., 0., 1.], [0., 5j, 0.], [3., 0., 0.])
        self.assertTrue(np.isnan(a['angle']).all())
        np.testing.assert_allclose(a['length_term'], [3., 5., 0.])
        np.testing.assert_allclose(a['bearing_term'], 0.)
        with self.assertRaises(ValueError):
            d.decompose(0., 5j, np.nan)


class MarkerAccounting(unittest.TestCase):
    def test_receipt_bins_are_disjoint_and_include_silence(self):
        masks = d.ages(np.array([0., 5., 5.001, 15., 15.001, np.inf]))
        np.testing.assert_array_equal(np.flatnonzero(masks['recent_5']), [0, 1])
        np.testing.assert_array_equal(np.flatnonzero(masks['age_5_15']), [2, 3])
        np.testing.assert_array_equal(np.flatnonzero(masks['older_15']), [4, 5])
        with self.assertRaises(ValueError):
            d.ages([1., -2.])

    def test_return_to_floor_does_not_make_an_unbroken_span(self):
        q = np.arange(7, dtype=float)
        level = np.array([0, 1, 0, 0, 0, 0, 1])
        t = q.astype(complex)
        rows = d.intervals(q, level, t, t, t, q, 3)
        self.assertEqual(len(rows['age']), 1)
        self.assertEqual(rows['age'][0], 5.)
        self.assertEqual(rows['fused_end'][0], 0.)

    def test_marker_cuts_no_future_no_interpolation(self):
        t = np.arange(1, 13)*.5
        view = np.c_[t, np.zeros((len(t), 2))]
        velocity = .5*np.ones(len(t), complex)
        y = np.zeros((4, 4))
        y[:, 0] = [0., 1.49, 2., 3.25]
        truth = np.array([0., 1., 2., 3.], complex)
        view[t > 3.25, :2] = 999.
        velocity[t > 3.25] = 999.
        recency = np.where(t < 2., np.inf, t-2.)
        parts, age = d.marker_series(t, view, velocity, recency, y, truth)
        np.testing.assert_allclose(age, [np.inf, 0., 1.25])
        for span in parts:
            np.testing.assert_allclose(span['fused_end'], 0.)
            np.testing.assert_allclose(span['imu_end'], 0.)
        y[-1, 0] = t[-1]+.51
        with self.assertRaises(ValueError):
            d.marker_series(t, view, velocity, recency, y, truth)

    def test_previous_error_recovery_and_new_outage(self):
        q = 20.*np.arange(5)
        truth = np.arange(5)*8.+0j
        view = truth+[0., 7., 9., 0., 6.]
        elapsed = np.array([np.inf, 19., 39., 59., 18.])
        part = d.intervals(q, np.zeros(5), truth, view, truth, elapsed, 1)
        result = d.aggregate([part])
        old = result['older_15']
        self.assertEqual(old['n'], 4)
        self.assertEqual(old['no_scan_between'], 2)
        self.assertEqual((old['new_miss'], old['still_outside'], old['recovered']), (2, 1, 1))
        self.assertEqual(result['first_old']['new_miss'], 2)
        self.assertEqual(result['continuing_old']['recovered'], 1)
        # IMU displacement was perfect, but the old display offset remains.
        self.assertEqual(old['imu']['endpoint_mae_m'], old['start_mae_m'])
        self.assertIsNone(result['recent_5']['fused']['heading_mae_deg'])


if __name__ == '__main__':
    unittest.main()
