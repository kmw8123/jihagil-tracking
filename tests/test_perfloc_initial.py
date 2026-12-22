import unittest
import numpy as np
from perfloc_source.initial import stabilize


class Start(unittest.TestCase):
    def test_linear_slope_and_offset(self):
        t=np.arange(1,11)*.5
        truth=1.2*(t-t[0])
        z=truth.copy()
        self.assertFalse(stabilize(t,z)[1])
        z[1:]+=2.5
        out,active=stabilize(t,z)
        self.assertTrue(active)
        np.testing.assert_allclose(out[5:],truth[5:])
        for i in range(1,len(t)):
            short,_=stabilize(t[:i],z[:i])
            np.testing.assert_array_equal(short,out[:i])

    def test_missing_start_unchanged(self):
        z=np.array([np.nan]*8)
        out,change=stabilize(np.arange(8),z)
        self.assertFalse(change)
        np.testing.assert_array_equal(z,out)
