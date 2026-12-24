"""Synthetic feature tests and checks of anonymous counts. No IMU files required."""
import json
import unittest

import numpy as np

from magnetic_carry import study as m


def static():
    t = np.r_[0.,.5-np.arange(9,-1,-1)/20.]
    a = np.tile([0.,0.,9.81], (len(t),1))
    b = np.tile([3.,4.,-12.], (len(t),1))
    return t,a,b


class TestMagneticCarry(unittest.TestCase):
    def test_projection_and_clipping(self):
        t,a,b = static()
        r = m.observe(t,a,b,a)
        self.assertTrue(r['ready'][0])
        np.testing.assert_allclose(r['values'][0],[13.,-12.,5.])
        np.testing.assert_allclose(r['moving'],0.)
        np.testing.assert_allclose(r['fixed'],0.)
        self.assertTrue(r['constant'][0])
        b[:] = [0,0,-235.]
        r = m.observe(t,a,b)
        np.testing.assert_allclose(r['values'][0],[150.,-150.,0.])
        self.assertTrue(r['clipped'][0])

    def test_exact_thresholds(self):
        t,a,b = static()
        for value in (3.,300.):
            b[1:6] = [0,0,value]
            b[6:] = [0,0,4.]
            self.assertTrue(m.observe(t,a,b)['ready'][0])
            b[6] = [0,0,value]
            r = m.observe(t,a,b)
            self.assertEqual(r['valid'][0],4)
            self.assertFalse(r['ready'][0])
        b[:] = [10,0,0]
        a[:] = [0,0,2.5]
        self.assertFalse(m.observe(t,a,b)['ready'][0])
        a[:] = [0,0,2.51]
        self.assertTrue(m.observe(t,a,b)['ready'][0])

    def test_axis_precedes_magnitude_filter(self):
        t,a,b = static()
        a[1:6] = [9.81,0,0]
        b[1:6] = [0,0,0]
        b[6:] = [0,0,10.]
        r = m.observe(t,a,b)
        self.assertEqual(r['coverage'][0],10)
        self.assertEqual(r['valid'][0],5)
        np.testing.assert_allclose(r['values'][0],[10.,np.sqrt(50),np.sqrt(50)])

    def test_same_mean_axis_can_hide_motion(self):
        t,a,b = static()
        a[1:6] = [9.81,0,0]
        b[1:6] = [6.,0,0]
        b[6:] = [0,0,6.]
        r = m.observe(t,a,b,a/9.81)
        np.testing.assert_allclose(r['swing'],90.)
        np.testing.assert_allclose(r['tilt'],0.,atol=1e-10)
        np.testing.assert_allclose(r['fixed'],0.,atol=1e-10)
        np.testing.assert_allclose(r['moving'][0],[6.-np.sqrt(18.),np.sqrt(18.)])

    def test_no_magnetometer_or_stale_pairs(self):
        t,a,b = static()
        summary = m.summarize([m.observe(t,a)])
        self.assertIsNone(summary['field'])
        self.assertNotIn('reference',summary)
        t = np.array([0.,1.])
        r = m.observe(t,a[:2],b[:2])
        self.assertTrue((r['coverage']<5).all())
        self.assertFalse(r['ready'].any())
        self.assertIsNone(m.summarize([r])['swing_deg'])

    def test_real_function_rotation_prefix(self):
        t = np.arange(351)/100.
        a = np.column_stack((np.sin(t),np.cos(2*t),9.+t))
        b = np.column_stack((22.+t,7.+np.sin(t),-33.+np.cos(t)))
        ref = np.tile([0.,0.,1.],(len(t),1))
        x = m.checked(t,a,b,ref)
        rotation = np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
        y = m.checked(t,a@rotation,b@rotation,ref@rotation)
        for key in x:
            np.testing.assert_allclose(x[key],y[key],atol=1e-8,rtol=0.)
        for channel in (a,b,ref):
            channel[t>1.5] *= -7.
        changed = m.observe(t,a,b,ref)
        for key in x:
            np.testing.assert_array_equal(x[key][:3],changed[key][:3])

    def test_invalid_input(self):
        t,a,b = static()
        with self.assertRaises(ValueError):
            m.observe(t[::-1],a,b)
        with self.assertRaises(ValueError):
            m.observe(t,a,gravity=a)
        a[4,0] = np.nan
        with self.assertRaises(ValueError):
            m.observe(t,a,b)

    def test_aggregate_only(self):
        data = json.loads((m.HERE/'aggregate.json').read_text('utf8'))
        m.verify(data)
        rows = [r for ds in data['groups'].values() for r in ds.values()]
        self.assertEqual(sum(r['records'] for r in rows),45)
        self.assertEqual(sum(r['field']['ready'] for r in rows if r['field']),17161)
        self.assertEqual(sum(r['windows'] for r in rows if not r['field']),1018)
        data['groups']['OxIOD']['hand_walking']['windows'] += 1
        with self.assertRaises(ValueError):
            m.verify(data)


if __name__=='__main__':
    unittest.main()
