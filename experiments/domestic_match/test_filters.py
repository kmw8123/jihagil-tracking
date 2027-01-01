"""Public regression tests for both causal matchers, using only synthetic data."""
from dataclasses import replace
import unittest

import numpy as np

from .filters import Bank
from .toy import parallel


METHODS = ("pf", "hmm")


class TestFilters(unittest.TestCase):
    def setUp(self):
        self.plans, self.frames, self.observed, self.truth, self.corner = parallel()

    def replay(self, method, path, *, frames=None, plans=None, seed=7):
        # At tick k only the first k displacements are supplied. Copy outputs
        # immediately so a filter reusing an output buffer cannot rewrite them.
        frames = self.frames if frames is None else frames
        plans = self.plans if plans is None else plans
        bank = Bank(plans, frames, method, seed=seed)
        mass = np.empty((len(path), len(frames)))
        offsets = np.empty(len(path), dtype=complex)
        for k in range(len(path)):
            if k:
                self.assertIsNone(bank.advance(complex(path[k] - path[k-1])))
            weights = bank.mass()
            self.assertIsInstance(weights, np.ndarray)
            self.assertEqual(weights.shape, (len(frames),))
            mass[k] = weights
            offsets[k] = bank.estimate()
        self.assertTrue(np.isfinite(mass).all())
        self.assertTrue(((mass >= 0.) & (mass <= 1.)).all())
        np.testing.assert_allclose(mass.sum(axis=1), 1., rtol=0., atol=1e-6)
        self.assertTrue(np.isfinite(offsets).all())
        np.testing.assert_allclose(mass[0], [.5, .5], atol=1e-6)
        return mass, offsets

    def test_parallel_corridors_need_history(self):
        starts = np.array([f.edge.b for f in self.frames])
        plan = self.plans[self.frames[0].edge.dest]
        # Both final points are on the floor. The intervening wall is the clue.
        self.assertTrue((plan.sample(starts + self.observed[-1]) > 0).all())
        walls = plan.sample(starts[:, None] + self.observed, wall=True)
        self.assertFalse(walls[:, :self.corner + 1].any())
        self.assertEqual(walls.any(axis=1).tolist(), [False, True])
        for method in METHODS:
            with self.subTest(method=method):
                mass, offset = self.replay(method, self.observed)
                self.assertGreater(mass[-1, 0], mass[-1, 1])
                self.assertGreater(mass[-1, 0], mass[self.corner, 0])
                # estimate() returns a correction, never the absolute map pose.
                end = starts[0] + self.observed[-1] + offset[-1]
                self.assertLess(abs(end - self.truth[-1]), abs(starts[0] - starts[1])/2)

    def test_reversing_candidates_keeps_the_open_corridor(self):
        for method in METHODS:
            with self.subTest(method=method):
                mass, _ = self.replay(method, self.observed, frames=self.frames[::-1])
                self.assertGreater(mass[-1, 1], mass[-1, 0])

    def test_quarter_turn_of_phone_coordinates(self):
        rotated = [replace(f, turn=1j) for f in self.frames]
        for method in METHODS:
            with self.subTest(method=method):
                _, reference = self.replay(method, self.observed)
                mass, offset = self.replay(method, 1j*self.observed, frames=rotated)
                self.assertGreater(mass[-1, 0], mass[-1, 1])
                # Undo the frame rotation on the phone-relative correction.
                # Allow a sample of motion for particle or grid discretization.
                step = abs(self.observed[-1] - self.observed[-2])
                self.assertLessEqual(abs(offset[-1]/1j - reference[-1]), step)

    def test_shared_prefix_has_identical_posteriors_before_future_changes(self):
        stopped = self.observed.copy()
        stopped[self.corner+1:] = stopped[self.corner]
        for method in METHODS:
            with self.subTest(method=method):
                turning = self.replay(method, self.observed)
                waiting = self.replay(method, stopped)
                for a, b in zip(turning, waiting):
                    np.testing.assert_array_equal(a[:self.corner+1], b[:self.corner+1])

    def test_seed_replays_every_step(self):
        for method in METHODS:
            with self.subTest(method=method):
                first = self.replay(method, self.observed, seed=37)
                second = self.replay(method, self.observed, seed=37)
                for a, b in zip(first, second):
                    np.testing.assert_array_equal(a, b)

    def test_missing_floor_preserves_odometry_and_equal_priors(self):
        for method in METHODS:
            with self.subTest(method=method):
                mass, offset = self.replay(method, self.observed, plans={})
                np.testing.assert_allclose(mass, .5, atol=1e-6)
                np.testing.assert_allclose(offset, 0j, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
