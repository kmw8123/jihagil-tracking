"""Offline static-adapter checks using only synthetic inputs and frozen weights."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from aihub71420.frozen import _features, _weights, rerank
from corridor_bank.network import infer


def data(n=4, k=8):
    rng = np.random.default_rng(71420)
    cos = np.sort(rng.uniform(0.01, 1.0, (n, k)).astype('f4'), axis=1)[:, ::-1]
    xy = rng.normal(size=(n, k, 2)) * 5
    seed = xy[:, :3].mean(axis=1) if k else np.zeros((n, 2))
    return cos, xy, seed


class StaticPassageTests(unittest.TestCase):
    def test_frozen_identity(self):
        folder = Path(__file__).resolve().parents[1] / 'passage_match'
        recorded = json.loads((folder / 'training.json').read_text('utf8'))
        digest = hashlib.sha256((folder / 'dense.npz').read_bytes()).hexdigest()
        self.assertEqual(digest, recorded['training']['dense']['hash'])
        self.assertTrue(all(not v.flags.writeable for v in _weights().values()))

    def test_first_frame_parity(self):
        from passage_match.fingerprint import TOP, features
        for k in (1, 7, TOP):
            with self.subTest(k=k):
                cos, xy, seed = data(1, k)
                z = np.zeros((1, TOP), complex)
                z[0, :k] = xy[0, :, 0] + 1j * xy[0, :, 1]
                mask = np.arange(TOP)[None, :] < k
                attr = np.zeros((1, TOP, 6), 'f4')
                attr[0, :k, 3] = cos[0]
                attr[0, :k, 4] = 4 * cos[0]
                attr[0, :k, 5] = 1
                answers = dict(z=z, mask=mask, features=attr)
                # At the first frame the displacement is identically zero
                # because the earlier and current index coincide.
                _, _, original = features(answers, np.array([0]), np.array([0]),
                                           np.zeros(1, complex), np.array([complex(*seed[0])]))
                distances = np.abs(z[:, :k, None] - z[:, None, :k])
                snapshot = _features(cos, xy, seed, distances**2)
                np.testing.assert_allclose(snapshot, original[:, :k], atol=1e-6, rtol=0.)
                weight = infer(original, mask, _weights())[0, :k]
                kernel = np.exp(-0.5 * (distances[0] / 3.)**2)
                local = weight * kernel[(kernel @ weight).argmax()]
                expected = np.average(xy[0], axis=0, weights=local)
                np.testing.assert_allclose(rerank(cos, xy, seed)[0], expected, atol=1e-5)

    def test_singleton_and_no_signal(self):
        cos, xy, seed = data(2, 1)
        cos[1] = 0
        result = rerank(cos, xy, seed)
        np.testing.assert_allclose(result[0], xy[0, 0])
        self.assertTrue(np.isnan(result[1]).all())
        self.assertEqual(rerank(*data(0, 4)).shape, (0, 2))

    def test_no_history_or_batch_leakage(self):
        cos, xy, seed = data(519, 9)
        cos[511] = 0.
        before = [a.copy() for a in (cos, xy, seed)]
        result = rerank(cos, xy, seed)
        for arr, saved in zip((cos, xy, seed), before):
            np.testing.assert_array_equal(arr, saved)
        selected = [518, 8, 0, 512, 511]
        sliced = rerank(cos[selected], xy[selected], seed[selected])
        np.testing.assert_allclose(result[selected], sliced, atol=1e-5, equal_nan=True)

    def test_metric_invariance(self):
        cos, xy, seed = data()
        rot = np.array([[0., -1.], [1., 0.]])
        translation = np.array([500000., 4000000.])
        expected = rerank(cos, xy, seed) @ rot + translation
        actual = rerank(cos, xy @ rot + translation, seed @ rot + translation)
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=0.)

    def test_reject_malformed_candidate_batches(self):
        cos, xy, seed = data()
        for inputs in (data(1, 0), data(2, 25), (cos[:, ::-1], xy, seed),
                       (cos, xy[:-1], seed), (cos, xy, seed[:, 0]),
                       (cos - 1., xy, seed), (cos + 2., xy, seed),
                       (cos, xy, seed * np.nan), (cos, xy * np.nan, seed),
                       (cos * np.nan, xy, seed)):
            with self.assertRaises(ValueError):
                rerank(*inputs)


if __name__ == '__main__':
    unittest.main()
