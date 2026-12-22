"""Synthetic 2016 UAH sensor format checks. No recording or archive access."""
import unittest

import numpy as np

from heldout_sources.ipin2017 import parse
from signal_match.extract import parse as parse_aux
from slot_signal.extract import packets, compress
from uah_trial import convert


def magnet(t, hardware):
    return f'MAGN;{t};{hardware};23;4;-18;3;\n'.encode()


def wifi(t, hardware, key=1, name=b'private;name'):
    # Synthetic locally administered test network.
    tag = b'02:00:00:00:00:%02X' % key
    return b';'.join((b'WIFI', str(t).encode(), str(hardware).encode(), name, tag, b'-55;\n'))


def compressed(blob):
    index = {}
    rows, _ = packets(blob, index, True)
    return compress(rows, parse_aux(blob, '2018')['MAGN'])


class Converter(unittest.TestCase):
    def test_sensor_units_timestamp_and_launch_isolation(self):
        pos1 = b'POSI;1.000;0;0.0001;0;1;0;'
        pos2 = b'POSI;1.210;1;0.0002;0;1;0;'
        data = b'\r\n'.join([
            b'% participant header', b'% POSI;0;0;1;2;3;4;', pos1,
            b'ACCE;1.025;109.1;0;0;9.81;3;',
            b'GYRO;1.030;109.2;0.2;0.3;0.4;3;',
            b'AHRS;1.040;109.3;30;40;50;.1;.2;.3;3;',
            b'PRES;1.050;109.4;994.1;3;', b'LIGH;1.054;109.42;12;3;',
            b'GNSS;1.065;109.5;0;0;5;13;8;.2;12;7;', pos2])
        train = convert.training(data)
        sensors = convert.query(data)
        self.assertEqual([x for x in train.splitlines() if x.startswith(b'POSI;')], [pos1, pos2])
        self.assertEqual(sensors, convert.query(data.replace(pos1, b'').replace(pos2, b'')))
        self.assertEqual([x[:4] for x in sensors.splitlines()],
                         [b'ACCE', b'GYRO', b'AHRS', b'PRES', b'GNSS'])
        rows = parse(sensors)
        self.assertEqual(rows['POSI'].shape, (0, 4))
        np.testing.assert_array_equal(rows['ACCE'], [[1.025, 0., 0., 9.81]])
        np.testing.assert_array_equal(rows['GYRO'], [[1.030, .2, .3, .4]])
        np.testing.assert_array_equal(rows['AHRS'], [[1.040, .1, .2, .3]])
        np.testing.assert_array_equal(rows['PRES'], [[1.050, 994.1]])
        np.testing.assert_array_equal(rows['GNSS'], [[1.065, 0., 0., 8.]])

    def test_common_clock_exact_and_network_tokens_match(self):
        src = magnet(2., 302.) + wifi(2., 300., 11)
        out = convert.training(src)
        for part in (b'private', b'name', b'02:00:', b'POSI'):
            self.assertNotIn(part, out)
        np.testing.assert_array_equal(parse_aux(out, '2018')['MAGN'], [[2., 302., 23., 4., -18.]])
        np.testing.assert_array_equal(compressed(out)['age'], [2.])
        index = {}
        ref, _ = packets(out, index, True)
        other = magnet(5., 305.)+wifi(5., 304., 11, b'alias')+wifi(5., 304., 12)
        received, seen = packets(convert.query(other), index, False)
        self.assertEqual(seen[0], 2)
        np.testing.assert_array_equal(received[:, 3], ref[:, 3])
        np.testing.assert_array_equal(received[:, 0], [5.])

    def test_epoch_offset_retains_wifi_and_rejects_stale_scans(self):
        epoch = 1_600_000_000.
        first = magnet(1., epoch)+wifi(1., 500.)
        second = magnet(8., epoch+7)+wifi(8., 503.)
        stale = magnet(19., epoch+18)+wifi(19., 500.)
        future = magnet(24., epoch+23)+wifi(24., 523.4)
        prefix = convert.query(first+second+stale)
        all_rows = convert.query(first+second+stale+future)
        self.assertTrue(all_rows.startswith(prefix))
        result = compressed(all_rows)
        np.testing.assert_array_equal(result['time'], [1., 8., 24.])
        np.testing.assert_allclose(result['age'], [0., 4., 0.], atol=1.e-6)

    def test_no_magnetometer_or_sensor_timestamp(self):
        out = convert.query(wifi(2., 700.)+magnet(3., 701.)+wifi(3., 0.))
        np.testing.assert_array_equal(parse_aux(out, '2018')['WIFI'][:, 1], [0., 0.])
        np.testing.assert_array_equal(compressed(out)['age'], [0., 0.])

    def test_bad_rows_never_pass_hidden_identifiers(self):
        self.assertEqual(convert.query(b'POSI;hidden;metadata\n% header\n'), b'')
        for row in (b'ACCE;1;2;id;0;1;3', b'MAGN;1;2;3;4;3', b'WIFI;1;2;id;asset;-40;'):
            with self.assertRaises(ValueError):
                convert.query(row)


if __name__ == '__main__':
    unittest.main()
