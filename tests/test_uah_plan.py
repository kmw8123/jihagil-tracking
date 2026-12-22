"""Synthetic geography by default. Opt in for a training-only alignment check."""
from io import BytesIO
import os
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from uah_trial import plan


def fixture(angle=90, scale=0.1, floors="3 1 2 0"):
    rows = ["% synthetic example", "UAH_N3.jpg UAH_N1.jpg UAH_N2.jpg UAH_N0.jpg",
            floors, "20 20 20 20", "30 30 30 30", "40 40 40 40",
            f"{angle} 0 0 0", " ".join([str(scale)] * 4)]
    image = np.full((301, 301), 255, np.uint8)
    cv2.rectangle(image, (20, 20), (280, 280), 0, 2)
    cv2.rectangle(image, (120, 120), (180, 180), 0, 2)
    cv2.line(image, (225, 80), (225, 220), 0, 3)
    blob = cv2.imencode(".jpg", image)[1].tobytes()
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr(plan._DIR + "calib_mapa_UAH.cal", "\n".join(rows))
        for level in range(4):
            archive.writestr(plan._DIR + f"UAH_N{level}.jpg", blob)
    return ZipFile(stream)


class TestSyntheticPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with fixture() as archive:
            cls.p = plan.build(archive, np.array([30, 40]))

    def test_rotation_floor_order_and_scale(self):
        # Positive 90 degrees maps south to image right, east to image up.
        z = np.array([-7.5j, 7.5, 7.5j, -7.5], complex)
        np.testing.assert_array_equal(self.p.penalty(z, 3) > 0.5, [1, 0, 0, 0])
        np.testing.assert_array_equal(self.p.penalty(z, 1) > 0.5, [0, 1, 0, 0])
        origin = np.array([29.999, 39.999])
        with fixture() as archive:
            shifted = plan.build(archive, origin)
        offset = 111.32 * (np.cos(np.deg2rad(origin[0])) + 1j)
        np.testing.assert_allclose(shifted.penalty(z + offset, 3), self.p.penalty(z, 3))

    def test_void_outside_wall_and_corridor(self):
        z = np.array([[0, -14.7, -25], [7.5, 7.9, 9]])
        cost = self.p.penalty(z, 1)
        self.assertEqual(cost.shape, z.shape)
        self.assertTrue(np.all((0 <= cost) & (cost <= 1)))
        self.assertTrue(np.all(cost[0] > 0.9))
        self.assertTrue(0.8 > cost[1, 0] > cost[1, 1] > cost[1, 2])
        self.assertLess(cost[1, 2], 0.01)
        np.testing.assert_array_equal(self.p.penalty(z[0], 0), [0, 0, 0])

    def test_invalid_input(self):
        for level in [0, 1]:
            np.testing.assert_array_equal(self.p.penalty([np.nan, np.inf], level), [1, 1])
            self.assertEqual(self.p.penalty([], level).shape, (0,))
        with self.assertRaises(KeyError):
            self.p.penalty(0j, 4)
        for params in [dict(angle="nan"), dict(scale=0), dict(floors="2 1 2 0")]:
            with fixture(**params) as archive, self.assertRaises(ValueError):
                plan.build(archive, [30, 40])


@unittest.skipUnless(os.getenv("JIHAGIL_VERIFY_UAH_PLAN") == "1",
                     "opt-in check on the official training ZIP")
class TestTrainingPlan(unittest.TestCase):
    def test_training_alignment(self):
        from history_rank import ipin16_source as source

        directory = "2016_IPIN_Competition_Track03/01-Logifles/01-Training/"
        rows = []
        with ZipFile(source.OUT / source.NAME) as archive:
            for route in (1, 2, 4):
                for device in (3, 4):
                    name = f"logfile_UAH_R{route}_S{device}.txt"
                    with archive.open(directory + name) as walk:
                        for line in walk:
                            if line.startswith(b"POSI;"):
                                rows.append(list(map(float, line.split(b";")[3:6])))
            points = np.array(rows)
            origin = points[0, :2]
            p = plan.build(archive, origin)
        lat, lon, floor = points.T
        z = 111320 * ((lon - origin[1]) * np.cos(np.deg2rad(origin[0]))
                      + 1j * (lat - origin[0]))
        self.assertEqual(len(rows), 320)
        for level in range(4):
            # Alignment sanity checks, not an estimate of navigation accuracy.
            costs = p.penalty(z[floor == level], level)
            self.assertLess(float(np.median(costs)), 0.25)
            self.assertLess(float(np.max(costs)), 0.75)


if __name__ == "__main__":
    unittest.main()
