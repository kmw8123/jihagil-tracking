"""Synthetic, offline checks for paired snapshot counts and measurement-day intervals."""
import json
import unittest

import numpy as np

from aihub71420.paired import report


class PairedSnapshots(unittest.TestCase):
    def test_radius_edges_wrong_zone_and_unresolved(self):
        truth = np.tile([2., 10., 20.], (6, 1))
        p = np.array([[2, 13., 20.], [2, 13., 24.], [2, 15.00001, 20.],
                      [1, 10., 20.], [2, np.nan, 20.], [np.nan, np.nan, np.nan]])
        result = report(truth, {'frozen': p}, [1, 2, 1, 2, 1, 2])
        self.assertEqual((result['n'], result['days']), (6, 2))
        row = result['models']['frozen']
        self.assertEqual(row['unresolved'], 2)
        for key, hits in (('zone', 3), ('3m', 1), ('5m', 2)):
            self.assertEqual(row[key], dict(n=6, hits=hits, pct=100. * hits / 6,
                                            delta_pp=0., gained=0, lost=0))
        json.dumps(result, allow_nan=False)

    def test_crossover_not_only_net_change(self):
        truth = np.zeros((5, 3))
        old = np.array([[0, 2, 0], [0, 6, 0], [0, 4, 0], [1, 0, 0], [0, 0, 0]])
        new = np.array([[0, 4, 0], [0, 0, 0], [0, 7, 0], [0, 0, 0], [0, 0, 0]])
        out = report(truth, {'new': new, 'old': old}, np.arange(5), baseline='old')
        self.assertEqual(out['baseline'], 'old')
        row = out['models']['new']
        self.assertEqual(row['zone']['gained'], 1)
        for key, hits in (('3m', 3), ('5m', 4)):
            self.assertEqual(row[key], dict(n=5, hits=hits, pct=20. * hits, delta_pp=20.,
                                            gained=2, lost=1))

    def test_group_weighting_and_shared_draws(self):
        # One date carries 91 successful baseline rows. Nine dates carry
        # just one loss each. A row bootstrap or equal-day mean is very different.
        days = np.repeat(np.arange(10) + 20260701, [91] + [1] * 9)
        truth = np.zeros((100, 3))
        old, new = truth.copy(), truth.copy()
        old[91:] = np.nan
        new[:91] = np.nan
        pred = {'new': new, 'frozen': old, 'copy': old.copy()}
        out = report(truth, pred, days)
        self.assertEqual(out['days'], 10)
        a = out['models']
        for key in ('zone', '3m', '5m'):
            self.assertEqual(a['new'][key]['pct'], 9.)
            self.assertEqual(a['new'][key]['delta_pp'], -82.)
            # k ~ Binomial(10,.1) copies of the large date, 95% range k=0..3.
            # At k=3 the new model wins 7 rows and loses 273 of the 280 rows.
            self.assertEqual(a['new'][key]['delta_pp_ci95'], [-95., 100.])
            self.assertEqual(a['frozen'][key]['pct_ci95'], [0., 97.5])
            self.assertEqual(a['copy'][key]['delta_pp_ci95'], [0., 0.])
        json.dumps(out, allow_nan=False)
        perm = np.random.default_rng(11).permutation(len(days))
        rev = {k: pred[k][perm] for k in reversed(pred)}
        self.assertEqual(report(truth[perm], rev, days[perm]), out)
        few = report(truth, pred, days % 9)
        self.assertEqual(few['days'], 9)
        self.assertNotIn('ci95', json.dumps(few))

    def test_bad_shapes_dates_and_references(self):
        truth = np.zeros((3, 3))
        ok = {'frozen': truth}
        dates = [1, 1, 2]
        for args in ((truth, {}, dates), (truth, {'other': truth}, dates),
                     (truth, ok, dates[:2]), (truth, ok, np.array(dates, float)),
                     (truth, ok, np.array(dates)[:, None]), (truth * np.nan, ok, dates),
                     (truth[:, 1:], ok, dates), (truth[:0], {'frozen': truth[:0]}, []),
                     (truth, {'frozen': truth[:2]}, dates),
                     (truth, {'frozen': truth, 'bad': truth + np.inf}, dates)):
            with self.assertRaises(ValueError):
                report(*args)


if __name__ == '__main__':
    unittest.main()
