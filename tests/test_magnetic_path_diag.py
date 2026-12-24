"""Synthetic regressions only. Load the standalone diagnostic without running package setup."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np


summarize = run_path(str(Path(__file__).resolve().parents[1]/'magnetic_path'/'diagnose.py'))['summarize']
KEYS = ('n same before after instant gain loss possible reverse_only coast_possible new_only '
        'coast_only exposed instant_gain instant_loss kept_gain other_gain lost_in_display').split()


def empty(n):
    return dict(previous=np.full(n,np.inf), final=np.full(n,np.inf), instant=np.full(n,np.inf),
                options=np.full((n,4),np.inf), valid=np.zeros((n,4),bool),
                reverse=np.zeros((n,4),bool), coast=np.full((n,4),np.inf),
                multi=np.zeros(n,bool))


def reference(x, radius, group):
    """Direct per-marker specification independent of the vectorized implementation."""
    r = dict.fromkeys(KEYS, 0)
    for i,d in enumerate(x['previous']):
        if group != 'all' and bool(x['multi'][i]) != (group=='multi'):
            continue
        r['n'] += 1
        if not isfinite(d):
            continue
        r['same'] += 1
        now = x['instant'][i] <= radius
        end = x['final'][i] <= radius
        picks = [j for j in range(4) if x['valid'][i,j]]
        close = [j for j in picks if x['options'][i,j] <= radius]
        other = min(x['coast'][i]) <= radius
        if now:
            r['instant'] += 1
            if not end:
                r['lost_in_display'] += 1
        if end:
            r['after'] += 1
        if d <= radius:
            r['before'] += 1
            if not now:
                r['instant_loss'] += 1
            if not end:
                r['loss'] += 1
            if len(close) < len(picks):
                r['exposed'] += 1
            continue
        if now:
            r['instant_gain'] += 1
        if end:
            r['gain'] += 1
            r['kept_gain' if now else 'other_gain'] += 1
        if close:
            r['possible'] += 1
            if all(x['reverse'][i,j] for j in close):
                r['reverse_only'] += 1
            if not other:
                r['new_only'] += 1
        elif other:
            r['coast_only'] += 1
        if other:
            r['coast_possible'] += 1
    return r


class DiagnosticTests(unittest.TestCase):
    def test_missing_floor_cannot_be_recovered(self):
        x = empty(3)
        x['multi'][0] = True
        x['valid'][:] = True
        for k in ('instant','final','coast','options'):
            x[k][:] = 1.
        result = summarize(**x)
        for group,n in [('all',3),('multi',1),('single',2)]:
            for radius in ('3','5'):
                exact = dict.fromkeys(KEYS,0)
                exact['n'] = n
                self.assertEqual(result[group][radius],exact)
        self.assertEqual(summarize(**empty(0))['all']['3'],dict.fromkeys(KEYS,0))

    def test_reverse_only_and_coast_are_paired_per_marker(self):
        x = empty(5)
        x['previous'][:] = 10
        x['options'][:4] = [[3,3,2,1],[2,5,8,0],[2,2,2,2],[0,2,5,1]]
        x['valid'][:4] = [[1,1,1,1],[1,1,1,0],[0,0,0,0],[0,1,1,0]]
        x['reverse'][:4] = [[1,1,1,1],[1,0,0,0],[1,1,1,1],[0,0,0,1]]
        x['coast'][1,:2] = [2.,5.]
        x['coast'][2] = 3.
        r = summarize(**x)['all']
        self.assertEqual([r[k]['reverse_only'] for k in ('3','5')],[2,1])
        for row in r.values():
            self.assertEqual([row[k] for k in ('possible','coast_possible','new_only','coast_only')],
                             [3,2,2,1])

    def test_display_retention_and_residual_without_current_candidate(self):
        x = empty(6)
        x['previous'][:] = [9,9,9,3,5,3]
        x['instant'][:] = [5,6,3,3,6,np.inf]
        x['final'][:] = [5,5,8,6,5,np.inf]
        x['options'][[0,2],0] = 3.
        x['valid'][[0,2],0] = True
        x['valid'][3,:] = True
        x['options'][3] = [1,6,7,8]
        x['multi'][:3] = True
        d = summarize(**x)
        row = d['all']['5']
        self.assertEqual(row,dict(n=6,same=6,before=3,after=3,instant=3,gain=2,loss=2,
                                  possible=2,reverse_only=0,coast_possible=0,new_only=2,
                                  coast_only=0,exposed=1,instant_gain=2,instant_loss=2,
                                  kept_gain=1,other_gain=1,lost_in_display=2))
        self.assertEqual(d['multi']['5']['lost_in_display'],1)
        self.assertEqual(d['single']['5']['lost_in_display'],1)
        self.assertEqual(d['multi']['5']['other_gain'],1)
        self.assertEqual(d['all']['3']['before'],2)
        self.assertEqual(d['all']['3']['after'],0)

    def test_exact_thresholds_and_exposure(self):
        x = empty(4)
        x['previous'][:] = [3,np.nextafter(3.,4.),5,np.nextafter(5.,6.)]
        x['options'][:] = 3
        x['options'][0,1] = np.inf
        x['valid'][:,0] = True
        x['valid'][2,1] = True
        x['options'][2,1] = 6
        a,b = summarize(**x)['all'].values()
        self.assertEqual((a['before'],a['possible'],a['exposed']),(1,3,0))
        self.assertEqual((b['before'],b['possible'],b['exposed']),(3,1,1))

    def test_aggregates_against_scalar_reference(self):
        rng = np.random.default_rng(392)
        for n in (1,4,35,220):
            x = empty(n)
            for a in x.values():
                if a.dtype.kind == 'b':
                    a[:] = rng.integers(0,2,size=a.shape)
                else:
                    a[:] = rng.choice([0,2,3,4,5,7,11,np.inf],size=a.shape)
                a.setflags(write=False)
            rows = summarize(**x)
            self.assertEqual(json.loads(json.dumps(rows,allow_nan=False)),rows)
            for group in ('all','multi','single'):
                for r in (3,5):
                    self.assertEqual(rows[group][str(r)],reference(x,r,group))
            order = [3,1,0,2]
            for name in ('valid','options','reverse','coast'):
                x[name] = x[name][:,order]
            self.assertEqual(summarize(**x),rows)

    def test_input_validation(self):
        for name in ('previous','instant','final','options','coast'):
            for value in (np.nan,-np.inf,-1):
                x = empty(2)
                x[name].flat[0] = value
                with self.subTest(name=name,value=value), self.assertRaises(ValueError):
                    summarize(**x)
        for name in empty(2):
            x = empty(2)
            x[name] = x[name].reshape(-1,1)
            with self.subTest(shape=name), self.assertRaises(ValueError):
                summarize(**x)
            x = empty(2)
            x[name] = np.zeros(x[name].shape,bool if x[name].dtype.kind=='f' else int)
            with self.subTest(dtype=name), self.assertRaises(ValueError):
                summarize(**x)
        x = empty(2)
        x['valid'] = np.ma.masked_all((2,4),dtype=bool)
        with self.assertRaises(ValueError):
            summarize(**x)
        x = empty(2)
        x['options'] = np.ones((2,3))
        with self.assertRaises(ValueError):
            summarize(**x)


if __name__ == '__main__':
    unittest.main()
