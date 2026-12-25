"""Regression checks for archived map probes. No private map files needed."""
from hashlib import sha256
from pathlib import Path
import json
import unittest

ROOT=Path(__file__).resolve().parents[1]/'blocked_motion'
def read(name):
    return json.loads((ROOT/(name+'.json')).read_text('utf8'))


class MotionTests(unittest.TestCase):
    def test_provenance(self):
        for k in ('audit','seoul'):
            doc=read(k)
            for f,h in doc['source'].items():
                self.assertEqual(sha256((ROOT/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),h)
            for field in ('"origin":','"point":','"latitude":','"longitude":','"coords":'):
                self.assertNotIn(field,json.dumps(doc))

    def test_frozen_directions(self):
        before=read('baseline')['stations']
        stations=read('audit')['stations']
        self.assertEqual(set(before),{s['id'] for s in stations})
        causes=[]
        for s in stations:
            b=before[s['id']]
            self.assertEqual((s['digest'],s['stats']),(b['digest'],b['replay']))
            self.assertEqual(sum(len(o['attempts']) for o in s['origins']),
                             s['stats']['started']-s['stats']['moving'])
            for o in s['origins']:
                by_axis={v['direction']:v for v in o['sides']}
                for a in o['attempts']:
                    self.assertEqual(a['maxMm'],89)
                    sides=[by_axis[v] for v in a['headings']]
                    for side in sides:
                        self.assertFalse(side['same'] or side['canStep'] or side['furniture'])
                        self.assertLessEqual(side['directMm'],100)
                        self.assertFalse(any(side['scene']['adjacent']))
                    if all(v['visible']['side'] and v['envelope']['side'] for v in sides):
                        causes.append('clearance')
                    elif any(v['scene']['foot'][0] for v in sides):
                        self.assertTrue(any(all(v['original']['near']) and not any(v['scene']['near']) for v in sides))
                        causes.append('render')
                    else:
                        causes.append('edge')
        self.assertCountEqual(causes,['edge']*6+['clearance']*4+['render'])

    def test_guided_walks(self):
        checks=[o['checks'] for s in read('audit')['stations'] for o in s['origins']]
        self.assertEqual(len(checks),9)
        self.assertEqual([sum(c[k] for c in checks) for k in
                          ('menus','arrived','normal','elevator','rides')],[67,67,43,24,49])
        self.assertEqual([v for c in checks for v in c['controls'].values()],[True]*11)

    def test_seoul_recheck(self):
        d=read('seoul')
        self.assertEqual((d['kept'],d['extra']),(168,3))
        self.assertEqual(d['audit'],[dict(status='arrived',rides=3)]*3)
        self.assertEqual(d['restored']['near'],[True]*3)
        self.assertEqual(d['restored']['foot'],[True]*4)
        self.assertTrue(d['restored']['body']['center'])
        self.assertEqual(d['stats'],read('baseline')['stations']['st-0150']['replay'])


if __name__=='__main__':
    unittest.main()
