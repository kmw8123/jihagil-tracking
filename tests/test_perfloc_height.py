from io import BytesIO
import unittest
import numpy as np
from perfloc_source import height as h
from tests.test_perfloc_sensors import sized,num


class Heights(unittest.TestCase):
    def test_unavailable_pressure(self):
        t,z=h.predict(np.empty((0,2)),100)
        a=h.score(t,z,np.array([100,200,500]),np.array([2.,5.,1.]))
        self.assertEqual((a['references'],a['missing'],a['segments'],a['right_direction']),(2,2,2,0))
        self.assertIsNone(a['median_m'])

    def test_launch_and_staleness(self):
        a=h.score(np.array([1.,2.]),np.array([3.,-1.]),np.array([0,1000,2000,3000]),
                  np.array([1.,4.,0.,4.]))
        self.assertEqual((a['missing'],a['within_1m'],a['right_direction']),(1,2,2))

    def test_no_backfill(self):
        p=np.array([[600,1000.],[800,1000.],[1700,999.]])
        t,z=h.predict(p,0)
        self.assertTrue(np.isnan(z[0]))
        self.assertEqual(z[1],0.)
        _,short=h.predict(p[:2],0)
        np.testing.assert_array_equal(z[:len(short)],short)
        with self.assertRaises(ValueError):
            h.predict(p[::-1],0)

    def test_frames(self):
        buf=b''.join(sized(b'\x10'+num(100+i)+b'\x08'+num(i)) for i in range(5))
        self.assertEqual(list(h.dot_reader(BytesIO(buf))),[(i,100+i) for i in range(5)])
        with self.assertRaises(ValueError):
            list(h.dot_reader(BytesIO(sized(b'\x08\x01\x08\x02'))))
