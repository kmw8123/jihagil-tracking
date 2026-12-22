"""Synthetic mask checks. Invoke directly for all 63 label-free parity checks."""
import unittest
from unittest.mock import patch

import numpy as np

from fix_risk import replay as r


class FixReplay(unittest.TestCase):
    def test_remove_complete_observations_without_modifying_raw(self):
        fix = np.array([[1., 2., 3., .9], [np.nan]*4, [2., 1., 3., .4]])
        old = fix.copy()
        out = r._masked(fix, [False, True, True])
        self.assertTrue(np.isnan(out[:2]).all())
        np.testing.assert_array_equal(out[2], old[2])
        np.testing.assert_array_equal(fix, old)
        np.testing.assert_array_equal(r._masked(fix, np.ones(3, bool)), old)
        with self.assertRaises(ValueError):
            r._masked(fix, np.ones(3))
        with self.assertRaises(ValueError):
            r._masked(fix, np.ones((3, 1), bool))
        with self.assertRaises(ValueError):
            r._masked(fix, np.ones(2, bool))

    def test_patch_starts_from_original_goal_and_preserves_prefix(self):
        n = 12
        d = dict(prior=np.zeros((n, 3)), active=np.zeros(n, complex), take=np.zeros(n, bool))
        fix = np.full((n, 4), np.nan)
        fix[[2, 8]] = [[0., 2., 0., .87], [0., -2., 0., .7]]
        target = np.zeros(n, complex)
        raw = dict(fix=fix, target=target, goal=np.full(n, 999j))
        c = dict(d=d, bands={})

        def read_goal(keep):
            with patch.object(r.pm, 'display', side_effect=StopIteration) as display:
                with self.assertRaises(StopIteration):
                    r._upper(('2018', 'validation', 0), c, raw, r._masked(fix, keep), {})
                return display.call_args.args[2]

        full = read_goal(np.ones(n, bool))
        early = read_goal(np.arange(n) < 8)
        np.testing.assert_array_equal(read_goal(np.zeros(n, bool)), target)
        np.testing.assert_array_equal(full[:8], early[:8])
        self.assertNotEqual(full[8], early[8])
        self.assertNotEqual(full[2], target[2])

    def test_floor_change_invalidates_floor_dependent_retrievals(self):
        s = np.zeros((6, 3))
        v = np.zeros(len(s), complex)
        bank = dict(grid=object(), quality=object())
        c = dict(query={}, prior=dict(s=s.copy()))
        s[4:, 2] = 1.
        with patch.object(r.research18, 'support', return_value=(s, {})) as retrieve, \
                patch.object(r.infer, 'rank', return_value={}) as rank:
            r._support(bank, c, s, v)
            retrieve.assert_called_once_with(bank, s, v, c['query'], 'full')
            np.testing.assert_array_equal(rank.call_args.args[2], s[:, 2])

    def test_unknown_walk_rejected_before_loading_any_files(self):
        with patch.object(r.pm, 'jobs', return_value=[('2018', 'validation', 0)]), \
                patch.object(r.timing, 'load') as load:
            with self.assertRaises(ValueError):
                r.inputs('2018', 99)
            load.assert_not_called()


def development_parity():
    jobs = list(r.pm.jobs())
    if len(jobs) != 63 or any(split != 'validation' for _, split, _ in jobs):
        raise ValueError('Expected only the 63 development walks')
    ticks = 0
    for site in r.b.p.YEARS:
        bank = r.prepare(site)
        for year, _, i in jobs:
            if year != site:
                continue
            raw = r.inputs(site, i)
            keep = np.ones(len(raw['t']), bool)
            actual = r.replay(bank, site, i, raw, keep)
            np.testing.assert_array_equal(actual, r.reference(bank, site, i))
            ticks += len(actual)
        print(site, 'exact parity, cumulative ticks', ticks, flush=True)


if __name__ == '__main__':
    development_parity()
