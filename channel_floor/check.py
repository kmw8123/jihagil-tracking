"""Synthetic-only checks. No real identifiers or evaluation input."""
import unittest
import numpy as np
from .model import extract, predict, records, validation_obs, F


class Fixed:
    def predict_proba(self, x):
        return np.eye(3)[np.where(x[:, 0] > 50, 1, 2)]


class Check(unittest.TestCase):
    def test_numeric_only(self):
        a = b'WIFI;2.50;2.01;opaque;opaque;2412;-83;\r\nWIFI;2.50;2.01;opaque;opaque;2412;-40\n'
        b = a.replace(b'opaque', b'\xff;\xfe')
        t, x = extract(a)
        np.testing.assert_array_equal(t, [2.5])
        np.testing.assert_array_equal(x[0, ::len(F)], [80, 2, 1])
        np.testing.assert_array_equal(extract(b)[1], x)

    def test_delay(self):
        a = b'WIFI;10;1;;x;2412;-83\nWIFI;11;2;;x;2412;-40\n'
        m = Fixed(), np.ones(len(F)*3, bool)
        p = predict(m, extract(a), np.array([9.5, 10, 11, 17, 17.5]))
        np.testing.assert_allclose(p[1:4], [[0,0,1],[0,.5,.5],[0,1,0]])
        self.assertTrue(np.isnan(p[[0,4]]).all())
        self.assertTrue(np.isnan(predict(m, extract(b'POSI;1;0;2'), [0, 1])).all())

    def test_development_only(self):
        with self.assertRaises(ValueError):
            next(records("test"))
        with self.assertRaises(IndexError):
            validation_obs(-1)


if __name__ == "__main__":
    unittest.main()
