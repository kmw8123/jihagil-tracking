"""Offline checks, no recordings or training cache required."""
import unittest
import json
import hashlib
from pathlib import Path
import numpy as np
from .hold import GRID,confirm

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class LevelCheck(unittest.TestCase):
    def test_short_proposal_and_gap(self):
        x=np.array([0.,1.,0.,1.,1.,1.,np.nan,0.,0.])
        pts=np.array([[0.,0.,0.],[0.,0.,1.]])
        z=np.zeros((len(x),2))
        out=confirm(0.,x,pts,z,[2,None])
        np.testing.assert_array_equal(out,[0.,0.,0.,0.,0.,1.,np.nan,0.,0.])
        np.testing.assert_array_equal(confirm(0.,x,pts,z,[0,None]),x)

    def test_past_only(self):
        rng=np.random.default_rng(71)
        x=np.array([1.,2.,2.,1.,1.,0.,0.,0.,0.,1.,1.,1.,2.,np.nan,2.,0.])
        pts=np.array([[2.,1.,0.],[1.,1.,1.],[0.,2.,2.]])
        z=rng.dirichlet(np.ones(3),size=len(x))
        for rule in GRID:
            whole=confirm(0.,x,pts,z,rule)
            for n in range(1,len(x)):
                np.testing.assert_array_equal(confirm(0.,x[:n],pts,z[:n],rule),whole[:n])

    def test_verified_tables(self):
        for name in ('fit','recovery','audit','windows'):
            for f,h in read(name)['hashes'].items():
                raw=(HERE/f).read_bytes().replace(b'\\r\\n',b'\\n')
                self.assertEqual(hashlib.sha256(raw).hexdigest(),h)
        fit=read('fit')['training']
        self.assertEqual(sum(x['records'] for x in fit.values()),311)
        self.assertEqual(sum(x['points'] for x in fit.values()),4032)
        groups=read('audit')['results']
        for k,r in groups.items():
            a=r['all']
            self.assertEqual(a['points'],691)
            self.assertEqual(a['episode']+a['ongoing'],a['wrong'])
            self.assertEqual(a['wrong_floor_only']+a['both'],a['wrong'])
            self.assertEqual(a['wrong']+a['floor'],691)
            self.assertEqual(a['pass5']+a['wrong_xy_only'],a['floor'])
            self.assertEqual(a['changed'],98)
            for pair in [('same','change'),('pressure','absent')]:
                self.assertEqual(sum(r[p]['wrong'] for p in pair),a['wrong'])
            prev=groups[k.split('_')[0]+'_base']['all']
            self.assertEqual(prev['floor']+a['recovered']-a['lost'],a['floor'])
            self.assertEqual(prev['pass5']+a['gain5']-a['loss5'],a['pass5'])

        windows=read('windows')['summary']
        for a in ('all','same','change','absent_change','pressure_change'):
            w=windows[a]
            self.assertEqual(w['wrong'],groups['combined_base'][a]['wrong'])
            self.assertLessEqual(w['still_previous'],w['wrong'])
            for dt in ('2','5','10'):
                self.assertLessEqual(w['hit_'+dt],w['observed_'+dt])
                self.assertLessEqual(w['observed_'+dt],w['wrong'])
