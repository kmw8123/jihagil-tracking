"""Synthetic radius fitting checks. No local station archive or model is needed."""
from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from station_radius import fit, network as nn


def experiment():
    # Different zones may have exactly the same local xy.
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 30., 3.]])
    basis, y = nn.basis(points)
    template = np.array([[54, 41, 0, 0, 0, 0, 30],
                         [0, 0, 55, 43, 0, 0, 30],
                         [0, 0, 0, 0, 51, 45, 30]], np.float32)
    ids = np.tile([1, 2, 0], 181)  # partial final batch
    return basis, y, template, ids


def signals(x, mag):
    r = csr_matrix(x, dtype=np.float32)
    return fit.model.Signals(r, csr_matrix(r.shape), np.asarray(mag, np.float32))


class GeometryTests(unittest.TestCase):
    def test_zones_and_negative_coordinates_are_separate(self):
        xy = np.array([[3., -1., 0.], [3., 0., 0.], [3., 2., 2.],
                       [3., 3., 0.], [5., 0., 0.]])
        info, target = nn.basis(xy)
        expected = np.array([[3., -1., 0.], [3., 1., 1.], [3., 3., 0.], [5., 0., 0.]])
        np.testing.assert_allclose(info['centres'], expected)
        d = nn.distances(xy, expected)
        other = xy[:, 0, None] != expected[None, :, 0]
        np.testing.assert_array_equal(np.isinf(d), other)
        np.testing.assert_array_equal(target[other], 0.)
        np.testing.assert_array_equal(info['kernel'][other], 0.)
        np.testing.assert_allclose(target.sum(1), 1., atol=1.e-6)
        self.assertAlmostEqual(target[0, 1]/target[0, 0], np.exp(-.5*5./1.7**2), places=6)

    def test_inclusive_five_metre_disk_and_mass_over_single_peak(self):
        xy = np.array([[0., 0., 0.], [0., 3., 4.], [0., 9., 4.], [1., 100., 20.]])
        info, _ = nn.basis(xy)
        self.assertAlmostEqual(info['kernel'][0, 1], .65+.35*np.exp(-.5*(5./2.8)**2), places=6)
        self.assertLess(info['kernel'][1, 2], .10)
        # Two nearby modes together beat the highest isolated probability.
        p = np.array([[.29, .29, 0., .42]])
        z = nn.decode(info, p)
        self.assertEqual(z[0, 0], 0.)
        self.assertTrue(0. < z[0, 1] < 3. and 0. < z[0, 2] < 4.)
        np.testing.assert_allclose(nn.decode(info, np.array([[.5, .5, 0., 0.]])), z)
        np.testing.assert_allclose(nn.decode(info, np.array([[0., 0., 0., 1.]])), xy[-1:])

    def test_bad_points_and_empty_mass(self):
        for bad in (np.zeros((3, 2)), np.array([[0., 0., np.nan]])):
            with self.assertRaises(ValueError):
                nn.distances(bad, np.ones((1, 3)))
        basis, y, _, _ = experiment()
        with self.assertRaises(ValueError):
            nn.decode(basis, np.zeros_like(y))

    def test_posterior_and_subcell_position_are_batch_independent(self):
        # Both centres contribute to fractional predicted coordinates.
        points = np.array([[7., .5, .25], [7., 4., .75]])
        template, _ = nn.basis(points)
        net = dict(template, A=np.eye(5, dtype='f'), b=np.zeros(5, 'f'),
                   B=np.eye(5, dtype='f'), c=np.zeros(5, 'f'),
                   C=np.eye(5, 2, dtype='f'), d=np.zeros(2, 'f'))
        x = np.array([[18., 16., 34.], [20., 28., 41.], [35., 13., 27.]], 'f')
        p = nn.forward(nn.transform(x), net)[2]
        together = nn.predict(net, x, np.ones(3, bool))
        self.assertTrue(np.all((.5 < together[:, 1]) & (together[:, 1] < 4.)))
        for j, sample in enumerate(x):
            one = nn.forward(nn.transform(sample[None]), net)[2]
            np.testing.assert_allclose(p[j], one[0], atol=1.e-6)
            np.testing.assert_allclose(together[j], nn.decode(net, one)[0], atol=1.e-6)


class LearningTests(unittest.TestCase):
    def test_mean_cross_entropy_derivatives(self):
        rng = np.random.default_rng(405)
        x = rng.normal(size=(6, 4))
        target = rng.dirichlet(np.ones(3), size=len(x))
        params = {k:rng.normal(size=shape) for k, shape in
                  dict(A=(4, 3), b=(3,), B=(3, 4), c=(4,), C=(4, 3), d=(3,)).items()}
        h, g, _ = nn.forward(x, params)
        for hidden in (h, g):
            self.assertTrue((hidden == 0.).any() and (hidden > .01).any())
        def loss():
            p = nn.forward(x, params)[2]
            return -(target*np.log(p)).sum()/len(x)
        gradients = nn.gradient(x, target, params)
        self.assertEqual(set(gradients), set(params))
        eps = 1.e-6
        for key, w in params.items():
            numerical = np.empty_like(w)
            for idx in np.ndindex(w.shape):
                origin = w[idx]
                w[idx] = origin+eps
                plus = loss()
                w[idx] = origin-eps
                minus = loss()
                w[idx] = origin
                numerical[idx] = (plus-minus)/(2*eps)
            np.testing.assert_allclose(gradients[key], numerical, rtol=1.e-5,
                                       atol=1.e-8, err_msg=key)

    def test_synthetic_fit_and_immutable_checkpoints(self):
        basis, y, templates, ids = experiment()
        x = templates[ids]
        original = x.copy()
        with threadpool_limits(limits=1):
            for noise in (False, True):
                snapshots = nn.train(x, y, ids, (1, 7, 14), noise)
                epoch, first = next(snapshots)
                self.assertEqual(epoch, 1)
                saved = {k:v.copy() for k, v in first.items()}
                remaining = dict(snapshots)
                self.assertEqual(list(remaining), [7, 14])
                for k in saved:
                    np.testing.assert_array_equal(first[k], saved[k])
                    self.assertFalse(np.shares_memory(first[k], remaining[14][k]))
                np.testing.assert_array_equal(x, original)
                p0 = nn.forward(nn.transform(templates), first)[2]
                p1 = nn.forward(nn.transform(templates), remaining[14])[2]
                self.assertGreater(float((p1*y).sum()), float((p0*y).sum()))
                net = dict(basis, **remaining[14])
                pos = nn.predict(net, templates, np.ones(len(templates), bool))
                np.testing.assert_allclose(pos, basis['points'], atol=1.e-4)

    def test_chunk_boundary_single_observation_and_abstention(self):
        basis, y, templates, ids = experiment()
        with threadpool_limits(limits=1):
            weights = dict(nn.train(templates[ids], y, ids, (7,), False))[7]
            net = dict(basis, **weights)
            x = np.tile(templates, (700, 1))
            keep = np.arange(len(x))%4 != 0
            keep[[1023, 1024, 2047, 2048]] = [False, True, True, False]
            x[~keep] = np.nan
            pred = nn.predict(net, x, keep)
            self.assertTrue(np.isnan(pred[~keep]).all())
            self.assertTrue(np.isfinite(pred[keep]).all())
            for j in (1, 2, 1023, 1024, 1025, 2047, 2048, 2099):
                one = nn.predict(net, x[j:j+1], keep[j:j+1])
                np.testing.assert_allclose(one, pred[j:j+1], atol=1.e-5, equal_nan=True)
            reverse = nn.predict(net, x[::-1], keep[::-1])
            np.testing.assert_allclose(reverse[::-1], pred, atol=1.e-5, equal_nan=True)
            self.assertEqual(nn.predict(net, x[:0], keep[:0]).shape, (0, 3))

    def test_invalid_training_data(self):
        _, y, templates, ids = experiment()
        x = templates[ids]
        x[0, 0] = np.nan
        for rows, labels in [(x, ids), (x[1:], ids), (x[:0], ids[:0])]:
            with self.assertRaises(ValueError):
                next(nn.train(rows, y, labels, (1,), False))


class SplitTests(unittest.TestCase):
    def test_design_ignores_unselected_channels(self):
        s = signals([[8, 9, 1], [7, 8, 52], [0, 0, 90], [9, 22, 0], [60, 23, 17]],
                    [1, 4, 5000, np.nan, 90])
        x, valid = fit.design(s, np.arange(5), np.array([1, 0]))
        np.testing.assert_array_equal(valid, [True, False, False, True, True])
        np.testing.assert_array_equal(x[:, -1], [0, 4, 0, 0, 90])
        np.testing.assert_array_equal(x[0], [9, 8, 0])
        before = x.copy()
        isolated = np.vstack([nn.transform(row[None]) for row in x])
        np.testing.assert_array_equal(nn.transform(x), isolated)
        x[1:] = 1.e5
        np.testing.assert_array_equal(nn.transform(x)[0], isolated[0])
        self.assertEqual(isolated.shape[1], before.shape[1]+2)

    def test_clipped_fingerprints_and_split_priority(self):
        x = np.array([[7, 72, 0.], [0, 90, -0.], [6, 80, 0.], [8, 72, 0.],
                      [7, 72, 50.], [7, 72, 51.]], np.float32)
        k = fit.fingerprint(x)
        self.assertEqual(k.dtype.itemsize, 16)
        np.testing.assert_array_equal(k[:3], np.repeat(k[0:1], 3))
        self.assertEqual(len(np.unique(k)), 4)
        train = k[[0, 3, 4, 5, 5]]
        val = k[[1, 3, 3]]
        test = k[[2, 2, 4]]
        original = test.copy()
        t, v = fit.keep((train, val, test))
        np.testing.assert_array_equal(t, [False, False, False, True, True])
        np.testing.assert_array_equal(v, [False, True, True])
        np.testing.assert_array_equal(test, original)
        x[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            fit.fingerprint(x)

    @staticmethod
    def partition(extra, collision):
        # Days 0,1 are train. The last two days are validation and test.
        n = 72
        x = np.zeros((n, 5), 'f')
        x[:, :2] = (35., 26.)
        x[:10, 2] = 20.
        x[:9, 3] = 20.
        x[36:, 3:] = extra  # frequent only outside training
        m = np.arange(n, dtype='f')+10.
        if collision:
            m[[36, 54, 55]] = m[20]
        d = dict(day=np.repeat(np.arange(4), 18), sig=np.arange(n),
                 pid=np.zeros(n, int), device=np.zeros(n, int))
        with patch.object(fit.np, 'load', return_value=d), \
             patch.object(fit.model.Signals, 'read', return_value=signals(x, m)):
            return fit.data('fake', 'day')

    def test_no_holdout_slot_statistics_and_effective_duplicates(self):
        _, a, tr, va, te, slots, _ = self.partition(0., False)
        _, b, t, v, e, chosen, stats = self.partition(88., True)
        np.testing.assert_array_equal(slots, [0, 1, 2])
        np.testing.assert_array_equal(chosen, slots)
        np.testing.assert_array_equal(te, np.arange(54, 72))
        np.testing.assert_array_equal(e, te)
        np.testing.assert_array_equal(t, tr[tr != 20])
        np.testing.assert_array_equal(v, va[va != 36])
        self.assertEqual((stats['drop_train'], stats['drop_val']), (1, 1))
        np.testing.assert_array_equal(fit.design(a, t, slots)[0], fit.design(b, t, chosen)[0])

    def test_original_slot_order_resolves_cutoff_ties(self):
        n = 48
        x = np.full((n, 388), 15., 'f')
        x[24:, :384] = 0.  # only other slots visible outside training
        d = dict(day=np.repeat(np.arange(4), 12), sig=np.arange(n),
                 pid=np.zeros(n, int), device=np.zeros(n, int))
        with patch.object(fit.np, 'load', return_value=d), \
             patch.object(fit.model.Signals, 'read', return_value=signals(x, np.arange(n)+5)):
            _, _, _, _, _, slots, _ = fit.data('fake', 'day')
        np.testing.assert_array_equal(slots, np.arange(384))

    def test_selection_uses_train_centres_and_only_validation_scores(self):
        # Poison test label 99 cannot be indexed. One training row has
        # only one transmitter so its location must not enter the lattice.
        d = dict(points=np.array([[0., 0., 0.], [1., 0., 0.], [2., 8., 3.], [3., 1., 0.]]),
                 pid=np.array([0, 1, 2]+[3]*6+[99]), day=np.arange(10))
        raw = [[12, 11], [11, 19], [17, 0]]+[[16, 21]]*6+[[41, 11]]
        data = (d, signals(raw, [44]*10), np.arange(3), np.arange(3, 9),
                np.array([9]), np.arange(2), {})
        def fake_train(x, y, ids, steps, noise):
            self.assertEqual(x.shape, (2, 3))
            np.testing.assert_array_equal(ids, [0, 1])
            for step in steps:
                yield step, dict(model_id=step+100*int(noise))
        def predict(net, x, mask):
            np.testing.assert_array_equal(net['points'], d['points'][:2])
            np.testing.assert_array_equal(x, [[16., 21., 44.]]*6)
            return np.zeros((len(x), 3))
        values = iter([(3, 2, 6), (4, 1, 4), (4, 2, 4), (4, 2, 5), (4, 2, 5), (3, 3, 6)])
        def accuracy(y, pred, day):
            np.testing.assert_array_equal(y, np.repeat(d['points'][3:4], 6, axis=0))
            np.testing.assert_array_equal(day, np.arange(3, 9))
            return dict(zip(('5m', '3m', 'zone'), next(values)))
        dst = MagicMock()
        dst.__truediv__.return_value.exists.return_value = False
        with patch.object(fit, 'LOCAL', dst), patch.object(fit, 'HERE', dst), \
             patch.object(fit, 'data', return_value=data), patch.object(fit, 'source', return_value={}), \
             patch.object(nn, 'train', fake_train), patch.object(nn, 'predict', predict), \
             patch.object(fit.regions, 'accuracy', accuracy), patch.object(fit.np, 'savez') as write, \
             patch.object(fit, 'digest', return_value='stub'), patch.object(fit, 'save') as save, \
             redirect_stdout(StringIO()):
            fit.select('fake', 'day')
        self.assertEqual(save.call_args.args[1]['choice'], 'noise3')
        self.assertEqual(write.call_args.kwargs['model_id'], 103)


if __name__ == '__main__':
    unittest.main()
