"""Offline tests with synthetic data. Never read the NILoc corpus."""
import io
import unittest
import zipfile

import numpy as np

from niloc_source.source import index, member, plan
from niloc_source.walk import encode_channels, reference, rotation_xyz, timeline


class Sources(unittest.TestCase):
    def test_exclude_both_devices_of_reserved_session(self):
        entries = {s + ".hdf5": dict(span=9, size=12, name=s) for s in
                   ["A_i", "A_t", "B_i", "B_t", "C_i", "D_i"]}
        entries.update({k + ".txt": None for k in ("train", "val", "test")})
        train, report = plan(entries, dict(
            train=["A_i", "A_t", "B_i", "C_i", "A_i", "absent_i"], val=["B_t"], test=["C_i"]))
        self.assertEqual([x["name"] for x in train], ["A_i"])
        self.assertEqual(report["excluded_same_session_as_val_or_test"], 2)
        self.assertEqual(report["split_absent"]["train"], 1)

    def test_bad_split_fails_closed(self):
        listing = {"A_i.hdf5": {}, "train.txt": {}, "val.txt": {}, "test.txt": {}}
        with self.assertRaises(ValueError):
            plan(listing, dict(train=["A_i"], val=["wrong"], test=["B_t"]))
        with self.assertRaises(ValueError):
            plan(listing, dict(train=["A_i"], test=["B_t"]))

    def test_zip_ranges_do_not_read_neighbors(self):
        class Archive:
            def __init__(self):
                buf = io.BytesIO()
                with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                    for key in ("left", "train", "right"):
                        z.writestr(key, key.encode() * 512)
                    self.left = z.getinfo("train").header_offset
                    self.right = z.getinfo("right").header_offset
                self.data = buf.getvalue()
                self.size = len(self.data)
                self.requests = []

            def read(self, start, n):
                self.requests.append((start, start + n))
                return self.data[start:start+n]

        zipdata = Archive()
        entries, _ = index(zipdata)
        self.assertTrue(all(start > zipdata.right for start, _ in zipdata.requests))
        f = entries["train"]
        spec = dict(offset=f.header_offset, name="train", method=f.compress_type, size=f.file_size,
                    crc=f.CRC, packed=f.compress_size, span=entries["right"].header_offset-f.header_offset)
        self.assertEqual(member(zipdata, spec), b"train" * 512)
        self.assertEqual(zipdata.requests[-1], (zipdata.left, zipdata.right))
        with self.assertRaises(ValueError):
            member(zipdata, spec | {"crc": f.CRC ^ 1})


class Sensors(unittest.TestCase):
    def test_streams_without_reference_and_no_fake_pressure(self):
        n = 401
        data = {"synced/time": 10 + np.arange(n) / 200,
                "synced/rv": np.tile([1., 0., 0., 0.], (n, 1)),
                "synced/acce": np.tile([0., 0., 9.81], (n, 1)),
                "synced/gyro": np.zeros((n, 3))}
        out = encode_channels(data)
        self.assertEqual(out["PRES"].shape, (0, 2))
        self.assertEqual(out["AHRS"].shape, (n, 4))
        self.assertEqual(out["GYRO"][-1, 0], 2.)
        data["computed/aligned_pos"] = np.column_stack([np.arange(n) / 100, np.zeros(n)])
        np.testing.assert_allclose(reference(data), [[0, 0, 0], [1, 2, 0], [2, 4, 0]])

    def test_quaternion_sign_and_channel_order(self):
        wxyz = np.array([[.6, .8, 0., 0.], [-.6, -.8, 0., 0.]])
        np.testing.assert_allclose(rotation_xyz(wxyz), [[.8, 0., 0.], [.8, 0., 0.]])
        with self.assertRaises(ValueError):
            rotation_xyz(np.zeros((1, 4)))

    def test_unexpected_clock_fails(self):
        with self.assertRaises(ValueError):
            timeline({"synced/time": [0, .005, .015]})


if __name__ == "__main__":
    unittest.main()
