from io import BytesIO
import unittest
from zipfile import ZipFile

import numpy as np

from .transfer import sensor


class TestTransfer(unittest.TestCase):
    def test_never_sort_backwards_time(self):
        with ZipFile(BytesIO(), 'w') as archive:
            archive.writestr('stream/Accelerometer.txt',
                             '100000000,1,2,3\n300000000,4,5,6\n200000000,7,8,9\n400000000,0,1,2')
            data, rejected = sensor(archive, 'stream', 'Accelerometer', 4)
        self.assertEqual(rejected, 1)
        np.testing.assert_allclose(data[:, 0], [.1, .3, .4])
        np.testing.assert_equal(data[:, 1], [1, 4, 0])

    def test_empty_pressure_allowed(self):
        with ZipFile(BytesIO(), 'w') as archive:
            rows, rejected = sensor(archive, 'stream', 'Barometer', 2)
        self.assertEqual(rejected, 0)
        self.assertEqual(rows.shape, (0, 2))

    def test_ignore_nonphysical_pressure(self):
        with ZipFile(BytesIO(), 'w') as archive:
            archive.writestr('stream/Barometer.txt', '1,0\n2,1024.5\n3,2000')
            rows, rejected = sensor(archive, 'stream', 'Barometer', 2)
        self.assertEqual(rejected, 2)
        self.assertEqual(rows.shape, (1, 2))
        self.assertEqual(rows[0, 1], 1024.5)
