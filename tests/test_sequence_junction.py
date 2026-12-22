"""Synthetic transfers and frozen, anonymized regression checks. No sensor data required."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from sequence_match import align, samples
from signal_sequence import history as h
from sequence_junction import transfer


def survey(index, level=0):
    t = np.arange(9) / 2.
    d = 1j if index else 1.
    labels = np.array([[-.5, 1+index, 1., level], [2., 0., 0., level], [4., 1+index, 2., level]])
    return dict(t=t, mark=labels, z=np.array([-2.5, 0., 2.]) * d, v=np.full(9, .5*d, complex),
                f=np.full(9, level), mag=np.zeros((9, 3)), valid=np.zeros(9, bool),
                time=t, source=np.zeros(9, int), kind=np.zeros(9, int), db=np.full(9, -50.),
                age=np.zeros(9))


class Transfer(unittest.TestCase):
    def setUp(self):
        self.rows = [survey(0), survey(1)]
        self.keys, self.banks = align.build(self.rows, [0, 1])
        self.joins = transfer.build(self.rows, self.banks)
        self.a, self.l = self.banks[0], self.joins[0]
        self.n = len(self.a['step1'])
        self.base = np.zeros(self.n, 'f4')
        self.base[2] = 10.
        self.dst = 8
        self.ev = np.zeros((5, self.n), 'f4')
        self.ev[:, self.dst] = [2., .9, 0., 1., 0.]

    def test_distinct_training_landmarks(self):
        self.assertEqual(len(self.l['starts']), 1)
        np.testing.assert_array_equal(np.sort(self.l['src']), [2, 7, 12, 17])
        rows = [survey(0), survey(1, 1)]
        self.assertTrue(all(v is None for v in transfer.build(rows, align.build(rows, [0, 1])[1]).values()))
        self.rows[1]['mark'][1, 1] += 1.e-5
        self.assertIsNone(transfer.build(self.rows, self.banks)[0])

    def test_nearby_valid_interpolant_required(self):
        self.a['z'][7] += 2.
        self.assertIsNone(transfer.build(self.rows, self.banks)[0])

    def test_entry_uses_current_signal_once(self):
        y, roots, n = transfer.advance(self.base, self.l['own'], self.base, self.a, 1., self.l, self.ev)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(y[8], .94 * (10. - 1.2) + 2., places=5)
        self.assertEqual(roots[8], 0)
        _, j, used = transfer.distinct(y, self.a, roots)
        self.assertEqual((list(j), used), ([8], 1))

    def test_no_chain_from_a_transferred_score(self):
        # A large mixed score exists, but the original unswitched donor bank is empty.
        y, _, n = transfer.advance(self.base, self.l['own'], self.base*0, self.a, 1., self.l, self.ev)
        self.assertEqual(n, 0)
        self.assertEqual(y[8], 2.)

    def test_no_repeated_donor_or_distant_jump(self):
        self.base[7] = 11.
        self.assertEqual(transfer.inject(self.base.copy(), self.l['own'].copy(),
                                        self.base, self.l, self.ev), 0)
        self.base[7] = 0.
        self.l['z'][8] += 5.
        self.assertEqual(transfer.inject(self.base.copy(), self.l['own'].copy(),
                                        self.base, self.l, self.ev), 0)

    def test_no_signal_no_jump_or_score_drift(self):
        for field in (0, 1, 3):
            bad = self.ev.copy()
            bad[field] = 0.
            exact = align.step(self.base, bad[0], self.a, 1.)
            y, _, n = transfer.advance(self.base, self.l['own'], self.base, self.a, 1., self.l, bad)
            self.assertEqual(n, 0)
            np.testing.assert_array_equal(y, exact)

    def test_reverse_entry_and_ble(self):
        self.ev[:, 13] = [1., 0., .9, 1., 0.]
        self.ev[:, 8] = 0.
        y, roots, n = transfer.advance(self.base, self.l['own'], self.base, self.a, 1., self.l, self.ev)
        self.assertEqual(n, 1)
        self.assertGreater(y[13], 1.)
        self.assertEqual(roots[13], 0)

    def test_prefix_and_restart(self):
        w = self.rows[0]
        q = samples.sequence(w, w['v'], w['f'], self.keys, 'full')
        q['reset'][3] = True
        off, _ = transfer.search(q, self.banks, {0: None})
        for k, x in align.search(q, self.banks).items():
            np.testing.assert_array_equal(off[k], x)
        whole, _ = transfer.search(q, self.banks, self.joins)
        for piece in [slice(0, 3), slice(3, None)]:
            sub, _ = transfer.search(h.pick(q, piece), self.banks, self.joins)
            for k, x in sub.items():
                np.testing.assert_array_equal(whole[k][piece], x)


class Aggregate(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).resolve().parents[1]
        self.folder = self.repo / 'sequence_junction'
        self.data = json.loads((self.folder / 'metrics.json').read_text('utf8'))
        self.prior = self.repo / 'sequence_match' / 'metrics.json'
        self.base = json.loads(self.prior.read_text('utf8'))

    def test_source_hashes(self):
        def file(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def digest(d):
            return hashlib.sha256(json.dumps(d, sort_keys=True).encode('utf8')).hexdigest()

        s = self.data['source']
        self.assertEqual(s['prior'], file(self.prior))
        self.assertEqual(s['evaluator'], file(self.folder / 'evaluate.py'))
        self.assertEqual(s['baseline'], digest(self.base['source']))
        self.assertEqual(s['weights'], self.base['training']['weights'])
        retrieval = dict(inputs=self.base['source']['model']['retrieval'],
                         label=file(self.repo / 'signal_match' / 'score.py'),
                         truncate=file(self.repo / 'signal_sequence' / 'predict.py'))
        for name in ('transfer.py', 'collect.py', 'PLAN.md'):
            retrieval[name] = file(self.folder / name)
        self.assertEqual(s['retrieval'], digest(retrieval))
        for module, sha in s.items():
            if '.' in module:
                self.assertEqual(sha, file(self.repo.joinpath(*module.split('.')).with_suffix('.py')))

    def test_paired_counts(self):
        self.assertEqual(self.data['retrieval']['checks'], 63)
        self.assertEqual(set(self.data['modes']), {'fast', 'full'})
        for mode, result in self.data['modes'].items():
            self.assertEqual(result['counts']['checks'], 63)
            old = self.base['modes'][mode]['scores']['strict']
            self.assertEqual(result['groups']['original_fast_neither']['marks'], 21)
            self.assertEqual(result['groups']['all']['marks'], 691)
            a, b = result['scores']['baseline'], result['scores']['junction']
            for key, value in old.items():
                if key != 'vs_baseline':
                    self.assertEqual(a[key], value)
            self.assertEqual(a['floor_count'], b['floor_count'])
            self.assertEqual(a['pass5'], 650)
            for radius in ('3', '5'):
                change = b['vs_baseline'][radius + 'm']
                attr = 'pass' + radius
                self.assertEqual(a[attr] + change['gain'] - change['loss'], b[attr])
                self.assertEqual(b[attr], result['groups']['all']['junction_' + attr])


if __name__ == '__main__':
    unittest.main()
