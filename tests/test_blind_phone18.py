"""Synthetic by default. Set JIHAGIL_CHECK_PHONE18=1 for the 15 validation walks."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from blind_track import phone18 as app


LAUNCH = b'POSI;13;0;47;-1;-1;\r\n'
MOTION = (b'ACCE;14;99;1;2;3;\nGYRO;14;98;0;0;1;\nPRES;14;97;1020;\n'
          b'GNSS;14;96;47;-1;8;4;7;\nAHRS;14;95;1;2;3;0;.1;.2;\nMAGN;14;94;9;8;7;')


class Phone18Test(unittest.TestCase):
    def test_single_launch_and_receipt_time(self):
        s, d, m = app._query(LAUNCH + MOTION)
        np.testing.assert_array_equal(s, [13, 47, -1, -1])
        self.assertEqual(set(d), set(app.rec.CHANNELS))
        np.testing.assert_array_equal(d['GNSS'], [[14, 47, -1, 7]])
        np.testing.assert_array_equal(d['AHRS'], [[14, 0, .1, .2]])
        np.testing.assert_array_equal(d['PRES'], [[14, 1020]])
        np.testing.assert_array_equal(m, [[14, 94, 9, 8, 7]])

    def test_forbidden_rows_removed_before_parser(self):
        junk = b'WIFI;1;2;3;-60;\nBLE4;1;2;3;-70;\nPOSI;0;0;0;0;0;\n'
        with patch.object(app.extract, 'parse', wraps=app.extract.parse) as aux, \
                patch.object(app.release, 'parse', wraps=app.release.parse) as parser:
            s, _, _ = app._query(LAUNCH + junk + MOTION)
            self.assertEqual(s[0], 13)
            self.assertEqual(aux.call_args.args[0], MOTION)
            self.assertEqual([c.args[0] for c in parser.call_args_list], [LAUNCH.strip(), MOTION])

    def test_explicit_start_and_invalid_launch(self):
        s, _, _ = app._query(LAUNCH + MOTION, [10, 47, -1, 1])
        np.testing.assert_array_equal(s, [10, 47, -1, 1])
        for bad in [MOTION, b'POSI;foo;\n' + LAUNCH, b'POSI;1;0;91;0;1;',
                    b'POSI;1;0;0;0;.5;', b'POSI;1;0;0;0;nan;']:
            with self.assertRaises(ValueError):
                app._query(bad)

    def test_unsupported_profile_does_not_run_models(self):
        with self.assertRaises(app.Unsupported):
            app.predict(SimpleNamespace(levels=[0]), LAUNCH + MOTION)
        with self.assertRaises(app.Unsupported):
            app.predict(SimpleNamespace(levels=[-1]), LAUNCH)


def validation_blob(i, cut=None):
    """Round-trip only cached measurement arrays and the permitted launch."""
    s, data = app.rec.record('2018', i)
    with np.load(app.extract.target(('2018', 'validation', i)), allow_pickle=False) as f:
        data['MAGN'] = f['MAGN']
    formats = {'AHRS': 'AHRS;%r;0;0;0;0;%r;%r;%r;', 'PRES': 'PRES;%r;0;%r;',
               'GNSS': 'GNSS;%r;0;%r;%r;0;0;%r;', 'MAGN': 'MAGN;%r;%r;%r;%r;%r;'}
    lines = ['POSI;%r;0;%r;%r;%r;' % tuple(s.tolist())]
    for k, v in data.items():
        if cut is not None:
            v = v[v[:, 0] <= cut]
        fmt = formats.get(k, k + ';%r;0;%r;%r;%r;')
        lines.extend(fmt % tuple(row) for row in v.tolist())
    return '\n'.join(lines).encode('ascii')


@unittest.skipUnless(os.environ.get('JIHAGIL_CHECK_PHONE18') == '1', 'Requires development cache')
class Phone18Parity(unittest.TestCase):
    def test_frozen_and_prefix(self):
        bank, files = app.prepare(), app.infer.frozen()
        for i in range(15):
            with self.subTest(i=i):
                w = app.infer.get('2018', i, 'phone', files)
                ref = app.online_check.replay('phone', w['s'], w['v'], w)[0]
                p = app.predict(bank, validation_blob(i))
                for k, val in [('base', w['s']), ('view', ref), ('t', w['t']), ('origin', w['origin'])]:
                    np.testing.assert_allclose(p[k], val, rtol=0, atol=1e-6)
                n = len(p['t']) // 2
                q = app.predict(bank, validation_blob(i, p['t'][n - 1] + .24))
                for k in ('base', 'view', 't'):
                    np.testing.assert_allclose(q[k], p[k][:n], rtol=0, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
