"""In-memory tests with no sensor dataset access."""
import unittest
import numpy as np
from . import ipin2018 as src


class Fake:
    def namelist(self):
        return [src.GT_PATH] + [
            src.BASE + token + f"{i:02}.txt"
            for token, count in zip(src.FOLDERS.values(), (22, 15, 1))
            for i in range(count)
        ]

    def read(self, name):
        if not name.startswith((src.BASE+src.FOLDERS["train"], src.BASE+src.FOLDERS["validation"])):
            raise AssertionError("Held-out file accessed")
        return b"AHRS;2;1;0;0;0;0;0;1;3\nPRES;4;3;1000;1\n"


class Check(unittest.TestCase):
    def test_only_development(self):
        with self.assertRaises(ValueError):
            next(src.development(Fake(), "test"))
        with self.assertRaises(ValueError):
            next(src.read_local("test"))
        for part, wanted in (("train", 22), ("validation", 15)):
            rows = list(src.development(Fake(), part))
            self.assertEqual(len(rows), wanted)
            np.testing.assert_array_equal(rows[0][1]["AHRS"], [[2, 0, 0, 1]])
            np.testing.assert_array_equal(rows[0][1]["PRES"], [[4, 1000]])
            self.assertEqual(rows[0][1]["POSI"].shape, (0, 4))

    def test_layout(self):
        names = Fake().namelist()
        for invalid in (names[1:], names[:-1], names + names[:1]):
            with self.assertRaises(ValueError):
                src.split_members(invalid)


if __name__ == "__main__":
    unittest.main()
