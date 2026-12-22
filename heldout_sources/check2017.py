"""Offline IPIN 2017 tests. All generated numbers are synthetic."""
import unittest

import numpy as np

from . import ipin2017 as src


class Fake:
    def namelist(self):
        names = [
            src.BASE + src.FOLDERS[p] + f"logfile_{b}_{i}.txt"
            for p, counts in src.COUNTS.items()
            for b, n in counts.items()
            for i in range(n)
        ]
        names += [src.BASE + src.FOLDERS["test"] + f"{i}.txt" for i in range(7)]
        names += [src.PACKAGE + f"/03-Evaluation/GT/GT_evaluation_logfile_{i:02}.csv"
                  for i in range(1, 8)]
        return names

    def read(self, member):
        allowed = tuple(src.BASE + src.FOLDERS[p] for p in ("train", "validation"))
        if not member.startswith(allowed):
            raise AssertionError("Evaluation content accessed")
        return (b"ACCE;2;1;0;0;9.8;3\nGYRO;2;1;.1;.2;.3;3\nPRES;2;1;998;3\n"
                b"AHRS;2;1;10;20;30;0;0;1;3\nAHRS;3;2;10;20;30;1;1;1;3\n"
                b"GNSS;5;4;0;0;100;45;15;0;1;1\nPOSI;6;99;0;0;2;3;\n")


class Check(unittest.TestCase):
    def test_development_only(self):
        for forbidden in ("test", "GT", "evaluation", "../train"):
            with self.assertRaises(ValueError):
                next(src.development(Fake(), forbidden))
            with self.assertRaises(ValueError):
                next(src.read_local(forbidden))
        for part, expected in (("train", 25), ("validation", 9)):
            rows = list(src.development(Fake(), part))
            self.assertEqual(len(rows), expected)
            data = rows[0][1]
            self.assertEqual(set(data), {"ACCE", "GYRO", "PRES", "AHRS", "GNSS", "POSI"})
            np.testing.assert_array_equal(data["ACCE"], [[2, 0, 0, 9.8]])
            np.testing.assert_array_equal(data["GYRO"], [[2, .1, .2, .3]])
            np.testing.assert_array_equal(data["PRES"], [[2, 998]])
            np.testing.assert_array_equal(data["AHRS"], [[2, 0, 0, 1]])
            np.testing.assert_array_equal(data["GNSS"], [[5, 0, 0, 15]])
            np.testing.assert_array_equal(data["POSI"], [[6, 0, 0, 2]])

    def test_missing_channels(self):
        data = src.parse(b"ACCE;1;0;1;2;3;3\n")
        for key in ("AHRS", "GYRO", "GNSS"):
            self.assertEqual(data[key].shape, (0, 4))
        self.assertEqual(data["PRES"].shape, (0, 2))

    def test_building_indices(self):
        self.assertEqual([src.building_of(f"validation-{i:03}") for i in range(9)],
                         ["CAR"] * 3 + ["UJITI"] * 2 + ["UJIUB"] * 4)
        self.assertEqual([src.building_of(f"train-{i:03}") for i in range(25)],
                         ["CAR"] * 9 + ["UJITI"] * 4 + ["UJIUB"] * 12)
        for unknown in ("validation-009", "test-000", "train-025", "../"):
            with self.assertRaises(ValueError):
                src.building_of(unknown)

    def test_layout(self):
        names = Fake().namelist()
        swap = [names[0].replace("_CAR_", "_UJITI_"), *names[1:]]
        for invalid in (names[1:], names[:-1], names + names[:1], swap):
            with self.assertRaises(ValueError):
                src.split_members(invalid)


if __name__ == "__main__":
    unittest.main()
