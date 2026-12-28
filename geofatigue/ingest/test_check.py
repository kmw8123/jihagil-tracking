"""Synthetic inputs only. No paths or records from a real acquisition."""
import unittest
from unittest.mock import patch
import numpy as np
from . import check


def csv_bytes(offsets=(0,10),value='1'):
    columns=['unused']*22
    for i,k in zip(check.COLUMNS,check.NAMES):
        columns[i]=k
    result=[','.join(columns)]
    for ms in offsets:
        row=['ignored-string']*22
        for k in check.COLUMNS[1:]:
            row[k]=value
        row[0]=f'2000-01-01T00:00:00.{ms:03d}Z'
        result.append(','.join(row))
    return ('\n'.join(result)+'\n').encode()


class Inputs(unittest.TestCase):
    def test_only_sensor_columns_and_relative_milliseconds(self):
        r=check._parse(csv_bytes((100,111,325)))
        self.assertEqual(r.shape,(3,14))
        np.testing.assert_array_equal(r[:,0],[0,11,225])
        np.testing.assert_array_equal(r[:,1:],1.)

    def test_denies_unknown_file_before_opening(self):
        with patch('pathlib.Path.open') as read:
            with self.assertRaises(ValueError):
                check._read('not-listed.csv')
            read.assert_not_called()

    def test_malformed_values_do_not_escape(self):
        for blob in (csv_bytes((9,9)),csv_bytes((30,12)),csv_bytes(value='NaN'),
                     csv_bytes(value='hidden-row'),csv_bytes().replace(b'wx',b'wrong')):
            with self.assertRaisesRegex(ValueError,'Invalid sensor') as err:
                check._parse(blob)
            self.assertNotIn('hidden-row',str(err.exception))

    def test_flat_pressure_is_not_a_new_measurement(self):
        x=np.zeros((101,14))
        x[:,0]=np.arange(len(x))*10.
        x[:,10]=900.
        obj=check.pressure_health([x,x.copy()])
        self.assertEqual(obj['changed_rows'],0)
        self.assertIsNone(obj['between_changes_ms'])
        self.assertEqual(obj['with_any_row'],4)
        self.assertEqual(obj['with_value_change'],0)

    def test_inter_file_reset_and_exact_half_boundary(self):
        a=np.zeros((4,14))
        a[:,0]=[0,500,501,1000]
        a[:,10]=[890,891,891,891]
        b=a.copy()
        b[:,10]+=8.
        obj=check.pressure_health([a,b])
        self.assertEqual((obj['changed_rows'],obj['with_value_change']),(2,2))
        self.assertEqual((obj['as_hpa_in_envelope'],obj['as_pa_in_envelope']),(8,0))
        self.assertIsNone(obj['between_changes_ms'])

    def test_slow_x_rotation_and_gravity(self):
        x=np.zeros((11,14))
        x[:,0]=np.arange(11)*10.
        x[:,7]=.5
        x[:,12]=np.rad2deg(.5*x[:,0]/1000.)
        q=check.checks(x,10)
        np.testing.assert_allclose(q[0,:3],q[0,3:6],atol=1.e-6)
        self.assertAlmostEqual(q[0,6],.05)
        self.assertAlmostEqual(q[0,7],.05)
        x[-1,0]=200
        self.assertEqual(len(check.checks(x,10)),0)

    def test_heading_does_not_change_vertical_and_wrap_is_small(self):
        angles=np.array([[179.,13.,-30.],[-179.,13.,-30.]])
        u=check.vertical(angles)
        np.testing.assert_allclose(u[0],u[1])
        np.testing.assert_allclose(check.norm(u),1.)
        q=check.quaternion(angles)
        np.testing.assert_allclose(check.norm(q),1.)
        self.assertAlmostEqual(np.degrees(2*np.arccos(abs(q[0]@q[1]))),2.)
