"""Tests use synthetic samples and published aggregate counts only."""
import unittest
from pathlib import Path

import numpy as np

from .compare import combined, historical, inspect, load, read, verify


def walk(levels, screen=None):
    y = np.zeros((len(levels), 4))
    y[:, 0] = np.arange(len(y))*12
    y[:, 3] = levels
    t = np.arange(.5, y[-1, 0]+.5, .5)
    view = np.zeros((len(t), 3))
    if screen is not None:
        view[:, 2] = screen(t)
    return inspect(y, t, np.zeros(2), True, {'now': view}, '2022')


class FloorComparison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = read('floor_comparison/report.json')

    def test_archives(self):
        self.assertEqual(historical(), self.r['archived'])
        self.assertEqual(self.r['archived']['single']['all']['within5'], 15664)
        self.assertEqual(self.r['archived']['multi']['all']['hit5'], 169)

    def test_common(self):
        d = self.r['common']
        self.assertEqual(d['records'], 48)
        for key, ref in read('paired/validation_baseline.json').items():
            verify(d['groups'][key.replace('stable','same')]['old'], ref)
        for group in d['groups'].values():
            m = np.asarray(group['old_to_now'])
            for axis, model in ((1,'old'), (0,'now')):
                z = group[model]
                self.assertEqual(m.sum(axis).tolist(), [z[k] for k in ('hit5','xy_only','floor_only','both')])
            self.assertEqual(group['gained']-group['lost'], group['now']['hit5']-group['old']['hit5'])

    def test_totals(self):
        ref = read('signal_path/replay.json')['scores']
        for subset, source in (('common','previous'), ('current','all')):
            groups = self.r[subset]['groups']
            verify(groups['all']['now'], ref[source]['live'])
            for k in ('n','hit5','hit3','floor_ok','xy_ok','floor_only','xy_only','both'):
                total = sum(groups[g]['now'][k] for g in ('before_first','single','multi','next_same','onward'))
                self.assertEqual(total, groups['all']['now'][k])
        self.assertEqual(self.r['directed_2022_routes'], 4)
        self.assertEqual(self.r['records_per_pressure_group'], 12)

    def test_transition_groups(self):
        for subset in ('common', 'current'):
            for group, model in self.r[subset]['changes'].items():
                for name, t in model.items():
                    self.assertEqual(t['n'],sum(t[k] for k in
                        ('exact','unchanged','opposite','magnitude_error')))
                    self.assertEqual(t['n']-t['bad_floor'],t['exact']-t['exact_wrong_floor']
                                     +t['fixed_despite_wrong_delta'])
                    self.assertLessEqual(t['joint_recovered'],t['floor_recovered'])
                    self.assertLessEqual(t['floor_recovered'],t['next_same_available'])
        now = self.r['current']['changes']['change']['now']
        self.assertEqual((now['bad_floor'], now['failed_from_known']), (12,12))
        self.assertEqual((now['floor_recovered'],now['next_same_available']), (8,9))
        self.assertEqual(now['display_10s'], {'eligible':8, 'displayed_2s':4})
        for k in ('all','single','multi','change','same','next_same','onward'):
            g = self.r['current']['groups']
            self.assertEqual(g['matched_pressure_'+k]['now']['n'],
                             g['matched_no_pressure_'+k]['now']['n'])

    def test_error_and_later_recovery(self):
        # Output changes 0.5s after the first mark. Never credit a future change.
        a = walk([0,1,1,1], lambda t: (t>12).astype(int))
        b = walk([0,2])
        d = combined([a,b], ('now',))
        self.assertEqual(d['groups']['change']['now']['floor_ok'], 0)
        self.assertEqual(d['groups']['next_same']['now']['n'], 1)
        self.assertEqual(d['groups']['onward']['now']['n'], 1)
        c = d['changes']['change']['now']
        self.assertEqual(c['next_same_available'], 1)
        self.assertEqual(c['floor_recovered'], 1)
        self.assertEqual(c['display_5s'], {'eligible':1,'displayed_2s':1})

    def test_brief_switch_and_consecutive_change(self):
        a = walk([0,1,2,2], lambda t: 2*((t>24)&(t<=26)))
        b = walk([0,0])
        d = combined([a,b], ('now',))
        self.assertEqual(d['groups']['consecutive']['now']['n'], 1)
        self.assertEqual(d['groups']['before_first']['now']['n'], 1)
        self.assertEqual(d['changes']['change']['now']['display_10s']['displayed_2s'], 0)

    def test_limits(self):
        for yr, j in (('2022',24), ('2022',-1), ('test',0), ('2025',2)):
            with self.assertRaises(ValueError):
                load(Path('.'),yr,j)


if __name__ == '__main__':
    unittest.main()
