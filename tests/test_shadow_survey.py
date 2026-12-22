import unittest
import numpy as np
from radio_shadow.survey import Survey


def walk(z=(0, 8), floor=1, n=8):
    t = np.arange(n)*.5
    mark = np.zeros((2, 4))
    mark[:, 0] = (-.5, t[-1])
    mark[:, 3] = floor
    return dict(mark=mark, t=t, z=np.asarray(z, complex),
                f=np.full(n, floor, float), v=np.full(n, (z[1]-z[0])/n, complex))


class SurveyFeatures(unittest.TestCase):
    def test_distances_density_and_direction(self):
        s = Survey([walk()])
        h = np.array([1., -11., 4j, 0j])
        a = s.describe(np.full(4, 3.5), np.ones(4), h)
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a.shape, (4, 6))
        np.testing.assert_allclose(a[0], [.5, 3.5, 0., 1., 1., 1/8])
        np.testing.assert_array_equal(a[1], a[0])
        np.testing.assert_array_equal(a[2:, 3:5], 0.)
        self.assertEqual(s.describe([0], [1], [0])[0, 1], 0.)
        self.assertEqual(Survey([walk(), walk()]).describe([3.5], [1], [1])[0, 5], 2/8)

    def test_far_direction_and_batching(self):
        s = Survey([walk()])
        z = np.array([3.5+4j, 3.5+7j, -100j])
        out = s.describe(z, [1]*3, [1]*3)
        np.testing.assert_allclose(out[:, 3], 0.)
        np.testing.assert_allclose(out[:, 4], [np.exp(-16./18.), 0., 0.])
        np.testing.assert_array_equal(out[2], [20., 20., 20., 0., 0., 0.])
        many = s.describe(np.resize(z, 32769), np.ones(32769), np.ones(32769))
        np.testing.assert_array_equal(many, np.tile(out, (10923, 1)))

    def test_level_isolation_and_unknowns(self):
        s = Survey([walk(), walk((3.5-3.5j, 3.5+4.5j), floor=-1)])
        out = s.describe([3.5]*3, [-1, 1, 2], [1j]*3)
        np.testing.assert_array_equal(out[:, 3], [1., 0., 0.])
        np.testing.assert_array_equal(out[2], [20., 20., 20., 0., 0., 0.])
        np.testing.assert_array_equal(Survey([]).describe([3.5], [1], [1]), out[2:])
        self.assertEqual(s.describe([], [], []).shape, (0, 6))

    def test_no_interpolation_across_levels_or_walks(self):
        a = walk()
        a['mark'][-1, 3] = 2
        b = walk((8, 9), floor=2, n=1)
        s = Survey([a, b])
        out = s.describe([8., 8.5], [1, 2], [1., 1.])
        np.testing.assert_array_equal(out[0, :2], [20., 8.])
        np.testing.assert_array_equal(out[1, :2], [.5, .5])
        np.testing.assert_array_equal(out[:, 2:5], [[20., 0., 0.]]*2)

    def test_no_join_across_unreliable_section(self):
        # The two middle ends remain reliable but their intervening survey
        # uncertainty exceeds 2 m. They cannot supply a direction between them.
        a = walk((0, 15), n=10)
        a['v'][:] = 1.
        x = Survey([a]).describe([7.5], [1], [1])[0]
        np.testing.assert_allclose(x[:3], [1.5, 7.5, 2.25])
        a['v'][:] = 0.
        x = Survey([a]).describe([15], [1], [1])[0]
        np.testing.assert_array_equal(x[:5], [0., 0., 20., 0., 0.])

    def test_bad_queries_and_unlabelled_rows(self):
        with self.assertRaises(ValueError):
            Survey([dict(t=np.arange(10))])
        s = Survey([walk()])
        for args in (([np.nan], [0], [0]), ([0], [1j], [0]), ([0], [1], []),
                     ([0], [1], [np.inf]), ([0], [np.nan], [1]), ([[]], [[]], [[]])):
            with self.assertRaises(ValueError):
                s.describe(*args)
