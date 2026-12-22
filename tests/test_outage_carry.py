"""Synthetic signed turns, time order and reference masking. No external data."""
import unittest

import numpy as np

from outage import carry


def spin(rate, up=(0., 0., 1.)):
    t = np.arange(-5, 2401)/200.
    axis = np.broadcast_to(np.asarray(up), (len(t), 3))
    return np.c_[t, 9.81*axis], np.c_[t, rate*axis]


class TestCarry(unittest.TestCase):
    def test_signed_turn_in_either_mounting(self):
        for up in [(0, 0, 1), (0, 1, 0), (0, -1, 0)]:
            for rate in (-.65, .8):
                out = carry.predict(*spin(rate, up))
                np.testing.assert_allclose(out["native"], rate, atol=1.e-9)
                np.testing.assert_array_equal(out["bias"], 0.)
                np.testing.assert_array_equal(out["calibrated"], out["native"])

    def test_quiet_bias_and_prefix(self):
        a, g = spin(.02)
        result = carry.predict(a, g)
        np.testing.assert_array_equal(result["bias"][:7], 0.)
        self.assertGreater(result["bias"][-1], 0.)
        self.assertLess(result["calibrated"][-1], result["native"][-1])
        g[g[:, 0] > 6., 3] = -1.
        changed = carry.predict(a, g)
        for k in ("calibrated", "native", "bias"):
            n = 12 if k == "bias" else 5
            np.testing.assert_allclose(result[k][:n], changed[k][:n], atol=1.e-9)

    def test_wrap_and_invalid_optical_pairs(self):
        x = np.deg2rad([-179., 70.])
        self.assertEqual(carry.metrics(x, -x)["mae_deg"], 71.)
        t = np.arange(8*60+1)/60.
        seconds = np.arange(9)
        pos = np.column_stack([np.interp(t, seconds, v) for v in
                               ((0, 1, 2, 3, 3, 4, 4, 4, 4),
                                (0, 0, 0, 0, 1, 1, 2, 2, 2))])
        valid = np.ones(len(t), bool)
        valid[5*60] = False
        y = dict(native=np.full(7, np.pi/2), calibrated=np.full(7, -np.pi/2),
                 bias=np.zeros(16))
        out = carry.score(y, pos, valid)
        self.assertEqual((out["pairs"], out["excluded"]), (1, 2))
        self.assertEqual(out["scores"]["native"]["mae_deg"], 0.)
        self.assertEqual(out["scores"]["calibrated"]["mae_deg"], 180.)

    def test_no_extra_participants_or_missing_imu(self):
        with self.assertRaises(ValueError):
            carry.session(4)
        a, g = spin(.1)
        with self.assertRaises(ValueError):
            carry.predict(a, g[::8])


if __name__ == "__main__":
    unittest.main()
