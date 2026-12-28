import unittest
import numpy as np
from .horizontal import infer
from .test_evidence import ride, sample


def route(bins, x=.2):
    return infer([[.5*(i+1), 'moving', x, 0.] for i in range(len(bins)//2)], bins)


class TestMotionProtection(unittest.TestCase):
    def test_still_and_walking_preserved(self):
        bins = [sample()]*40
        out = route(bins)
        np.testing.assert_allclose(out, .2)

    def test_wait_reduces_displacement_only_after_braking(self):
        bins = ride(1)
        out = route(bins)
        pause = np.flatnonzero(out[:, 1] == 0.)
        changes = np.flatnonzero(out[:, 2] != out[:, 0])
        self.assertGreater(len(pause), 1)
        self.assertEqual(changes.tolist(), [pause[-1]])
        self.assertAlmostEqual(out[:, 2].sum(), out[:, 1].sum())
        self.assertLess(out[:, 1].sum().real, out[:, 0].sum().real)
        np.testing.assert_equal(out[:pause[-1]], route(bins[:pause[-1]*2]))

    def test_no_retrospective_change_on_unpaired_signal(self):
        bins = ride(1)[:28]+[sample(height=3.)]*104
        out = route(bins)
        np.testing.assert_equal(out[:, 2], out[:, 0])
        self.assertLess(out[:, 1].sum().real, out[:, 0].sum().real)
        self.assertEqual(out[-1, 1], out[-1, 0])
