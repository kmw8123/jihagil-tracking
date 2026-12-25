from hashlib import sha256
import json
from pathlib import Path
import unittest
import numpy as np

from sample_recovery.overlap import samples

HERE=Path(__file__).resolve().parents[1]/'sample_recovery'
def load(f):
    return json.loads((HERE/f).read_text('utf8'))

def stamp(f):
    return sha256((HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


class Recovery(unittest.TestCase):
    def test_motion_recovered_separately(self):
        r=load('recovery.json')['st-1032']
        self.assertEqual((r['matches'],r['variants'],r['points']),(1,1,73))
        self.assertEqual(load('../floor_sync/pace.json')['rebuildFailed'],1)
        self.assertEqual(len(r['checks']),5)
        self.assertEqual(sum(s['ticks'] for s in r['checks'].values()),101)
        self.assertEqual(sum(s['pending'] for s in r['checks'].values()),8)
        for s in r['checks'].values():
            self.assertEqual(s['resume'],1)
            self.assertEqual(s['pass5']+s['pending'],s['ticks'])
            self.assertEqual(s['wrong'],0)

    def test_surface_capture_winding_and_range(self):
        # Horizontal, upside down, too high and degenerate triangles.
        a=np.array([[0.,0.,0.],[0.,0.,2.],[2.,0.,0.]])
        survey=np.stack([a,a[::-1],a+[0,.070,0],a*0])
        pts=np.asarray([[.1,.004,.1],[.5,.01,1.5],[1.1,0,1.1]])
        self.assertEqual(list(samples(pts,survey)),[(0,0,-4.),(1,0,-10.),(1,2,60.)])

    def test_all_stations_accounted(self):
        d=load('edges.json')
        self.assertEqual(stamp('edges.mjs'),d['report'])
        self.assertEqual(len(set(r['id'] for r in d['rows'])),102)
        for k,v in d['total'].items():
            self.assertEqual(v,sum(r[k] for r in d['rows']))
        self.assertEqual(d['total']['shortLow'],306)
        self.assertEqual(d['total']['adjacent'],79853933)
        over=load('overlap.json')
        self.assertEqual({r['id']:(r['edges'],r['digest']) for r in over},
                         {r['id']:(r['shortLow'],r['digest']) for r in d['rows'] if r['shortLow']})
        self.assertEqual(len(over),8)
        self.assertEqual(sum(r['contacts'] for r in over),537)
        self.assertEqual(sum(r['overlap'] for r in over),520)
        for r in over:
            self.assertTrue(0<=r['within5mm']<=r['overlap']<=r['own']<=r['contacts'])

    def test_trajectories(self):
        d=load('journey.json')
        for k,v in d['source'].items():
            self.assertEqual(stamp(k),v)
        self.assertEqual(sum(s['menus'] for s in d['stations'].values()),100)
        for r in d['stations'].values():
            self.assertEqual(r['repeats'][1],0)
            self.assertEqual(len(r['cases']),6)
            for case in r['cases'].values():
                self.assertEqual(case['old']['ticks'],case['trial']['ticks'])
                self.assertEqual(case['trial']['end']-case['old']['end'],case['won']-case['lost'])
                for k in ['old','trial']:
                    m=case[k]
                    self.assertEqual(m['ticks'],sum(m[name] for name in ['pending','wrong','far','joint5']))
                    self.assertLessEqual(m['joint3'],m['joint5'])
                    self.assertEqual(m['trips'],r['menus'])
