import unittest
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from blind_track import layout, forecast, score, guard


class ProtocolTests(unittest.TestCase):
    def test_one_label_only(self):
        class Stream:
            def open(self, name):
                return self

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def __iter__(self):
                yield b'timestamp, longitude, latitude, floor\n'
                yield b'9.5; -1; 49; -1\n'
                raise AssertionError('Lookahead at launch')
        np.testing.assert_array_equal(layout.launch(Stream(), 'any'), [9.5, 49, -1, -1])

    def test_schema(self):
        z = list(layout.markers([b'1,41,2,0,2\n', b'2.5,41,2,1,2\n']))
        self.assertEqual(layout.nearest({'a': np.array([[41, 2]]), 'b': np.array([[41, 3]])}, z[0]), 'a')
        with self.assertRaises(ValueError):
            list(layout.markers([b'9,41,2,0\n', b'10,2,41,1\n']))
        self.assertEqual(len(layout.CASES), 10)

    def test_official_app_epoch(self):
        rows = list(layout.markers([b'1515688724000,-1,45,1,1',
                                    b'1515688786500,-1,45,0,2']))
        self.assertEqual([r[0] for r in rows], [0., 62.5])
        with self.assertRaises(ValueError):
            next(layout.markers([b'1800000000000,-1,45,0']))

    def test_measurements_only(self):
        blob = b'POSI;3\nWIFI;2\nPOSI;2\n#GPS\nACCE;5\nGARBAGE;7\n'
        self.assertEqual(layout.ROWS.findall(blob), [b'WIFI;2', b'ACCE;5'])

    def test_changed_forecast(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            k = sorted(layout.CASES)[0]
            np.savez(p/(k+'.npz'), x=1)
            guard.write(p/(k+'.json'), forecast.receipt(p/(k+'.npz')))
            forecast.result(p, k)
            np.savez(p/(k+'.npz'), x=2)
            with self.assertRaises(ValueError):
                forecast.result(p, k)

    def test_unsupported_is_missed(self):
        def fail(*args):
            raise ValueError()
        e = SimpleNamespace(predict=fail, Unsupported=ValueError)
        y = np.array([[0, 43, 1, 0], [1, 43, 1, 0]])
        a, missing = forecast.forecast(e, None, b'', y[0], 'external')
        self.assertTrue(missing)
        a.update(site=np.array('test'), gyro=np.array(False), pressure=np.array(False),
                 gnss=np.empty((0,4)))
        self.assertEqual(score.grade.summarize([score.score(a, y)])['scores']['after']['missing'], 1)

    def test_ablation_is_scoped(self):
        timing = SimpleNamespace(measurements=object())
        active = timing.measurements
        engine = SimpleNamespace(lower18=SimpleNamespace(timing=timing),
                                 predict=lambda *args: timing.measurements)
        self.assertIs(forecast.forecast(engine, None, b'', None, 'no_seoul')[0], forecast.no_station_fixes)
        self.assertIs(timing.measurements, active)
        self.assertIs(forecast.forecast(engine, None, b'', None, 'research')[0], active)
