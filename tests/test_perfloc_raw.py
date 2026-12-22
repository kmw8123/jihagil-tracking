"""Synthetic development cache tests. No real archive or ground truth."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from perfloc_source.sensors import Event
from perfloc_track import raw


def sizes(**counts):
    return dict.fromkeys(raw.CHANNELS.values(), 0) | counts


class RawTests(unittest.TestCase):
    def test_receipt_clock_and_causal_correction(self):
        t = 1_710_000_000_333
        stream = [Event(t, 999, 1, (1, 2, 3)), Event(t - 3, 99999, 4, (4, 5, 6)),
                  Event(t - 1, 1, 1, (7, 8, 9)), Event(t + 4, 0, 2, (4, 5, 6))]
        rows, jitter = raw.convert(stream, sizes(ACCE=2, GYRO=1, MAGN=1))
        np.testing.assert_array_equal(rows['ACCE'], [[t / 1000., 1, 2, 3], [t / 1000., 7, 8, 9]])
        np.testing.assert_array_equal(rows['GYRO'], [[t / 1000., 4, 5, 6]])
        self.assertEqual(rows['MAGN'][0, 0], (t + 4) / 1000.)
        self.assertEqual(jitter, dict(corrected=2, max_delay_ms=3))
        self.assertEqual(rows['PRES'].shape, (0, 2))
        self.assertEqual(rows['AHRS'].shape, (0, 4))
        self.assertTrue(all(x.dtype == np.float64 for x in rows.values()))
        short, _ = raw.convert(stream[:2], sizes(ACCE=1, GYRO=1))
        for k, a in short.items():
            np.testing.assert_array_equal(a, rows[k][:len(a)])

    def test_rotation_sign_and_channel_selection(self):
        stream = [Event(100, 0, 11, (.5, .5, .5, -.5, 9)),
                  Event(200, 0, 11, (-.5, -.5, -.5, .5)),
                  Event(10000, 0, 15, (.5, .5, .5, .5)),
                  Event(300, 0, 11, (.5, .5, .5)),
                  Event(350, 0, 6, (1000.,))]
        data, jitter = raw.convert(stream, sizes(AHRS=3, PRES=1))
        np.testing.assert_array_equal(data['AHRS'], [[.1, -.5, -.5, -.5], [.2, -.5, -.5, -.5],
                                                     [.3, .5, .5, .5]])
        np.testing.assert_array_equal(data['PRES'], [[.35, 1000.]])
        self.assertEqual(jitter['corrected'], 0)

    def test_rejects_bad_clock_nonfinite_and_counts(self):
        e = Event(2000, 1, 6, (1000.,))
        for stream, n in [([e, e._replace(receipt_ms=999)], 2), ([e], 0), ([], 1),
                          ([e._replace(values=(np.nan,))], 1)]:
            with self.assertRaises(ValueError):
                raw.convert(stream, sizes(PRES=n))
        with self.assertRaises(ValueError):
            raw.validate({'POSI': np.empty((0, 4))}, sizes())

    def test_paths_restricted_to_development(self):
        with self.assertRaises(ValueError):
            raw.path('AS7', 'LG')
        with self.assertRaises(ValueError):
            raw.path('AS1', 'Pixel')
        with patch.object(raw, 'OUT', raw.ROOT):
            with self.assertRaises(ValueError):
                raw.path('AS1', 'LG')

    def test_individual_read_before_seal_and_corruption_guards(self):
        counts = sizes(PRES=1)
        data, jitter = raw.convert([Event(22, 0, 6, (1000.,))], counts)
        with TemporaryDirectory() as temp, patch.object(raw, 'OUT', Path(temp)), \
                patch.object(raw, 'expected', return_value=counts):
            target = raw.path('AS4', 'LG')
            raw._publish(target, lambda f: np.savez_compressed(f, **data))
            with self.assertRaises(FileNotFoundError):
                raw.load('AS4', 'LG')
            meta = dict(file=target.name, sha256=raw.digest(target), source=raw.version(),
                        counts=counts, jitter=jitter)
            raw._store(target.with_suffix('.json'), meta)
            got = raw.load('AS4', 'LG')
            np.testing.assert_array_equal(got['PRES'], data['PRES'])
            with self.assertRaises(FileExistsError):
                raw._publish(target, lambda f: f.write(b'overwrite'))
            self.assertEqual(raw.digest(target), meta['sha256'])
            with patch.object(raw, 'version', return_value={'archive': 'different'}):
                with self.assertRaises(ValueError):
                    raw.load('AS4', 'LG')
            with self.assertRaises(ValueError):
                raw._store(target.with_suffix('.json'), {})
            target.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                raw.load('AS4', 'LG')

    def test_global_manifest_requires_all_devices(self):
        data, jitter = raw.convert([], sizes())
        with TemporaryDirectory() as temp, patch.object(raw, 'OUT', Path(temp)), \
                patch.object(raw, 'expected', return_value=sizes()):
            src = raw.version()
            for task in raw.TASKS:
                for device in raw.DEVICES:
                    file = raw.path(task, device)
                    raw._publish(file, lambda f: np.savez_compressed(f, **data))
                    raw._store(file.with_suffix('.json'), dict(file=file.name, counts=sizes(),
                               sha256=raw.digest(file), source=src, jitter=jitter))
            raw._store(raw.OUT / 'manifest.json', raw._manifest())
            self.assertEqual(len(raw.ready()['files']), 24)
            raw.path('AS5', 'LG').unlink()
            with self.assertRaises(FileNotFoundError):
                raw.ready()


if __name__ == '__main__':
    unittest.main()
