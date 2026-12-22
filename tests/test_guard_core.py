"""Synthetic inputs only, never read a hidden query or marker."""
import unittest
import numpy as np
from field16 import model, sequence
from match_guard import guard, live, relative, options, train, select, sources
from tests.test_guard_longer import walk, survey


class Toy:
    def predict(self, x):
        if x.shape[1] != 40 or not np.isfinite(x).all():
            raise ValueError('Bad features')
        return .7*np.exp(-x[:, 0].astype(float)/5.)


def fixture(n=103):
    args = walk(n)
    f, r, h, q, level = args
    z = np.cumsum(r)
    y = sequence.profile(f, r, h, q, atlas=(z, level, q))
    return args, model.Reference(y, z[y.tick], level[y.tick]), survey(args)


class RelativeTests(unittest.TestCase):
    def test_undirected_grouping(self):
        base = np.c_[np.arange(4), np.arange(4), np.zeros((4, 2))]
        markers = [base, base[::-1], base+1., base+2., base+3., base.copy()]
        seen = []
        for q, a in train.blocks(markers):
            self.assertFalse(set(q) & set(a))
            self.assertEqual(0 in q, 1 in q)
            self.assertEqual(0 in q, 5 in q)
            seen.extend(q)
        self.assertEqual(sorted(seen), list(range(6)))

    def test_malformed_row(self):
        kept = [b'ACCE;0;0;1;2;3;', b'GYRO;0;0;1;2;3;', b'MAGN;0;0;1;2;3;']
        filtered, skipped = sources._valid_rows(b'\n'.join(kept+[b'GYRO;0;1;2', b'MAGN;0;0;1;2;x;']))
        self.assertEqual(skipped, 2)
        self.assertEqual(filtered.splitlines(), kept)

    def test_exclude_unknown_files(self):
        for year, i in [('2016', 0), ('2022', -1), ('2025', 72), ('2018', True)]:
            with self.assertRaises(ValueError):
                sources._file(year, i)

    def test_offset_invariance(self):
        args, bank, _ = fixture()
        t = bank.trail
        shifted = sequence.Trail(t.tick+100, t.mag.astype(float)+[60., -40., 15.], t.line, t.q)
        np.testing.assert_allclose(relative.key(t), relative.key(shifted), atol=1.e-10)
        a = relative.lookup(Toy(), bank, *args)
        b = relative.lookup(Toy(), model.Reference(t, bank.z+600j, bank.floor), *args)
        np.testing.assert_array_equal(a['transfer'], b['transfer'])
        mask = a['transfer'] > 0
        np.testing.assert_allclose(a['z'][mask]+600j, b['z'][mask])

    def test_tied_and_short_indices(self):
        for n in (1, 10, 32, 55):
            a, b = np.ones((2, 10)), np.ones((n, 10))
            _, ids, d = next(relative.pairs(None, None, (a, b)))
            self.assertFalse(d.any())
            self.assertEqual(set(ids[0]), set(range(min(n, 32))))

    def test_prefix_floor_absence_and_gap(self):
        args, bank, _ = fixture()
        args[-1][48:65] = 2
        args[0][39] = np.nan
        a = relative.lookup(Toy(), bank, *args)
        b = relative.lookup(Toy(), bank, *(x[:89] for x in args))
        for k in a:
            np.testing.assert_array_equal(a[k][:89], b[k])
            self.assertFalse(a[k][39:85].any())
        self.assertTrue(a['transfer'][-1].any())

    def test_no_hindsight(self):
        s = {'prior': dict(pass5=25, pass3=15), 'bad': dict(pass5=24, pass3=20),
             'new': dict(pass5=25, pass3=18)}
        dev = {k: dict(scores=s) for k in ['full', 'none', 'sparse']}
        dev['regression'] = dict(scores={'bad': dict(pass5=100)})
        self.assertEqual(select.choose(dev), 'new')

    def test_streaming(self):
        args, bank, long = fixture(155)
        f, r, h, q, level = args
        level[83:90] = 2.
        f[53] = np.nan
        m = live.Stream(bank, long, Toy())
        prior = np.c_[r.cumsum().real-2., np.ones(len(r)), level]
        expected = relative.lookup(Toy(), bank, *args)
        expected['long_z'], expected['long_p'] = live.longer.lookup(long, *args)
        current = options.matches(options.candidates(expected), level, r)
        age = np.arange(len(r)) % 30.
        current['memory'] = current['double']
        screen = options.generate(guard.atlas(bank), current, prior, age, r)
        for i, obs in enumerate(zip(f, r, h, q, r, prior, age, strict=True)):
            for k, row in m.tick(*obs).items():
                np.testing.assert_allclose(row, screen[k][i], rtol=0, atol=1.e-7)
        self.assertTrue(all(np.isnan(row).all() for row in
                m.tick(f[-1], 0j, 0j, 0., 0j, np.full(3, np.nan), np.inf).values()))
        with self.assertRaises(ValueError):
            m.tick(f[0], 0j, 0j, 0., 0j, prior[-1], -1.)


class GuardTests(unittest.TestCase):
    def test_support(self):
        args, bank, _ = fixture()
        path = np.cumsum(args[1])
        view = np.c_[path.real, path.imag, args[-1]]
        view[50:60, 2] = 2.
        x, y = guard.support(guard.atlas(bank), view, args[1], path+4j, np.ones(len(path)))
        self.assertEqual(x[57], 30.)
        self.assertAlmostEqual(x[60], 0.)
        self.assertAlmostEqual(x[-1], 0.)
        self.assertTrue(np.all(y == 4.))
        self.assertLess(guard.discount(10., 8., 0., True), guard.discount(10., 8., np.inf, True))

    def test_bad_pairs(self):
        with self.assertRaises(ValueError):
            train.fit(np.zeros((4, 40)), np.full(4, np.nan))
        with self.assertRaises(ValueError):
            guard.support({}, np.zeros((4, 3)), np.zeros(3), np.zeros(4), np.ones(4))
