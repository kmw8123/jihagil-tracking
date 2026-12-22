"""Launch isolation and optional parity on the original development replays."""
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from blind_track import portable17 as model
from heldout_sources import ipin2017 as release
from route_transfer import combined, infer, site17
from signal_sequence import history


class Inputs(unittest.TestCase):
    point = [0., 40., 1., 2.]
    launch = b'POSI;0;0;40;1;2;\r\n'
    observations = b'ACCE;.1;0;0;0;9;\r\nWIFI;.25;0;local;tag;-63;\r\n'

    def test_later_markers_and_headers_excluded_before_parse(self):
        hidden = (b'POSI;1;0;10;10;0;\n', b'POSI;masked;\r\n', b'POSI;0;0;5;6;7;')
        query = b'header\n' + self.launch + self.observations
        with patch.object(release, 'parse', wraps=release.parse) as parser:
            for tail in hidden:
                clean, start = model._query(query + tail, None)
                parser.assert_called_once_with(self.launch.rstrip())
                parser.reset_mock()
                np.testing.assert_array_equal(start, self.point)
                self.assertEqual(clean.splitlines(), self.launch.splitlines() + self.observations.splitlines())

    def test_out_of_band_launch(self):
        with patch.object(release, 'parse', side_effect=AssertionError('read masked marker')):
            clean, _ = model._query(b'POSI;masked;\n' + self.observations, self.point)
        self.assertEqual(clean.splitlines(), self.launch.splitlines() + self.observations.splitlines())

    def test_no_search_for_later_launch(self):
        for blob in (self.observations, b'POSI;invalid;\n' + self.launch + self.observations):
            with self.assertRaises(ValueError):
                model._query(blob, None)
        for point in ([0, 0, 0], [0, np.nan, 0, 1], [0, 92, 0, 2], [0, 0, 0, 1.1]):
            with self.assertRaises(ValueError):
                model._query(self.observations, point)
        with self.assertRaises(model.Unsupported):
            model._query(self.launch, None)

    def test_reject_unknown_site_and_changed_weights(self):
        with patch.object(model, '_train', side_effect=AssertionError('unexpected access')):
            with self.assertRaises(ValueError):
                model.prepare('unknown')
            with patch.object(model.train, 'digest', return_value='changed'):
                with self.assertRaises(ValueError):
                    model.prepare('CAR')

    def test_only_training_files_read(self):
        class Training:
            def __init__(self):
                self.prefix = release.BASE + release.FOLDERS['train'] + 'logfile_CAR_'
                self.entries = [self.prefix + str(i) + '.txt' for i in range(9)]
                self.read_names = []

            def namelist(self):
                return ['unregistered', *reversed(self.entries)]

            def read(self, name):
                self.read_names.append(name)
                return b'POSI;0;0;40;1;2;\n'

        archive = Training()
        with (patch.object(release, 'verify'),
              patch.object(model, 'ZipFile') as opened,
              patch.object(site17, 'geometry', return_value=({'origin': None}, {}, {})),
              patch.object(site17, 'field'), patch.object(site17, 'segments'),
              patch.object(site17, 'build', return_value={}) as build):
            opened.return_value.__enter__.return_value = archive
            bank = model._train('CAR')
            self.assertEqual(archive.read_names, archive.entries * 2)
            self.assertTrue(all(call.args[1] is True for call in build.call_args_list))
            with self.assertRaises(TypeError):
                bank[3]['extra'] = 1


@unittest.skipUnless(os.getenv('JIHAGIL_PORTABLE17_PARITY') == '1',
                     'Requires local training archive, frozen model and development forecasts')
class Replay(unittest.TestCase):
    def test_full_and_half_walks(self):
        package = release.ROOT / (release.PACKAGE + '.zip')
        release.verify(package)
        manifest = site17.ready()
        files = infer.frozen()
        ticks = walks = 0
        with threadpool_limits(limits=1), ZipFile(package) as z:
            for site in site17.SITES:
                bank = model.prepare(site)
                refs = site17.training(site, manifest)
                keys = history.channels(refs)
                landmarks = history.join([history.marker(w, keys) for w in refs])
                multi = len(np.unique(landmarks['floor'])) > 1
                prefix = release.BASE + release.FOLDERS['validation'] + 'logfile_' + site + '_'
                names = sorted(k for k in z.namelist() if k.startswith(prefix) and k.endswith('.txt'))
                saved = site17.validation(site, manifest)
                for i, (name, (code, w)) in enumerate(zip(names, saved, strict=True)):
                    with self.subTest(code=code):
                        a = infer.get(site, i, 'external', files)
                        ref = combined.project(w, a, 'external', keys, landmarks, multi and not bool(w['gyro']))
                        blob = site17.scrub(z.read(name))
                        expected = dict(t=a['t'], start=w['start'], origin=a['origin'], base=a['s'], view=ref)
                        out = model.predict(bank, blob)
                        self.assertEqual(set(out), set(expected))
                        for key, value in expected.items():
                            np.testing.assert_allclose(out[key], value, rtol=0, atol=1.e-7)
                        # Truncate the raw sensor receipts, not processed model outputs.
                        cut = out['t'][len(ref)//2]
                        short = b'\n'.join(line for line in model.SENSORS.findall(blob)
                                          if float(line.split(b';', 2)[1]) <= cut)
                        small = model.predict(bank, short, out['start'])
                        n = len(small['t'])
                        self.assertLessEqual(abs(n - len(ref)//2), 1)
                        for key in ('t', 'base', 'view'):
                            np.testing.assert_allclose(small[key], out[key][:n], rtol=0, atol=1.e-7)
                        ticks += len(ref)
                        walks += 1
        self.assertEqual((walks, ticks), (9, 14739))


if __name__ == '__main__':
    unittest.main()
