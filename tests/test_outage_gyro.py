"""Synthetic phone data, unrelated to any survey or evaluation recording."""
import unittest

import numpy as np

from outage.gyro import increments


def stream(yaw, up=(0., 0., 1.), batched=False, epoch=0.):
    """50 Hz angular rate about gravity. Each batch fits in a receipt tick."""
    axis = np.asarray(up)
    lines = []
    for i in range(25*len(yaw)+1):
        sample = i/50.
        stamp = ((i+4)//5)/10. if batched else sample
        velocity = yaw[max(0, i-1)//25] * axis
        for name, values in [('ACCE', 9.81*axis), ('GYRO', velocity)]:
            lines.append(';'.join([name, str(stamp), str(epoch+sample),
                                   *map(str, values), '3']))
    return ('\n'.join(lines)+'\n').encode(), .5*np.arange(1, len(yaw)+1)


class AngularIncrementTests(unittest.TestCase):
    def test_counterclockwise_and_tilt(self):
        rates = np.r_[np.full(16, .4), np.full(16, -.7)]
        for up in ((0., 0., 1.), (0., .6, .8), (0., 1., 0.)):
            raw, t = stream(rates, up)
            np.testing.assert_allclose(increments(raw, t), .5*rates, atol=1.e-10)

    def test_delayed_callbacks_keep_distinct_sample_intervals(self):
        rates = np.full(20, .65)
        raw, t = stream(rates, batched=True, epoch=1_459_000_000.)
        np.testing.assert_allclose(increments(raw, t), .5*rates, atol=1.e-9)

    def test_clock_reset_duplicate_and_gap(self):
        raw = (b'GYRO;0;42;0;0;1;3\nGYRO;.1;42.01;0;0;1;3\n'
               b'GYRO;.2;42.01;0;0;1;3\nGYRO;.3;0;0;0;1;3\n'
               b'GYRO;1.5;1.2;0;0;1;3\n')
        np.testing.assert_allclose(increments(raw, [.5, 1., 1.5]), [.01, 0., .025])

    def test_zero_rate_calibration_and_turn(self):
        rates = np.r_[np.full(120, -.012), np.full(10, .488)]
        raw, t = stream(rates)
        result = increments(raw, t)
        self.assertLess(abs(result[119]), .001)
        np.testing.assert_allclose(result[-5:], .25, atol=.001)
        # The ten seconds of available pre-launch samples warm the filter.
        late = increments(raw, t[20:])
        np.testing.assert_allclose(late, result[20:], atol=1.e-12)

    def test_prefix_is_unchanged_by_a_future_turn(self):
        rates = np.r_[np.full(36, .012), np.full(8, -.8), np.full(20, .018)]
        raw, t = stream(rates)
        short, ticks = stream(rates[:40])
        np.testing.assert_array_equal(increments(raw, t)[:40], increments(short, ticks))

    def test_missing_inputs_and_forbidden_labels(self):
        np.testing.assert_array_equal(increments(b'', [.5, 1.]), [0., 0.])
        self.assertEqual(increments(b'', []).shape, (0,))
        with self.assertRaises(ValueError):
            increments(b'POSI;1;1;1;1;1;1\n', [.5])
        with self.assertRaises(ValueError):
            increments(b'', [1., 1.6])


if __name__ == '__main__':
    unittest.main()
