import json,unittest
from collections import Counter
from pathlib import Path
from hashlib import sha256

HERE=Path(__file__).resolve().parent
TRANSIT=('through','straight','left','right')

def load(name):
    return json.loads((HERE/name).read_text('utf8'))

def combined(d,arm):
    total=Counter()
    for k in TRANSIT:total.update(d['total'][k][arm])
    return total

class Comparison(unittest.TestCase):
    def test_hashes_and_real_map_groups(self):
        prev=load('../velocity/guarded.json')
        for name in ('extension.json','replay.json','stress.json'):
            v=load(name)
            self.assertEqual(set(v['stations']),set(prev['stations']))
            self.assertTrue(v['synthetic'] and not (v['fieldVerified'] or v['deployed']))
            self.assertEqual(v['models'],prev['models'])
            for f,d in v['source'].items():
                self.assertEqual(sha256((HERE/f).read_text('utf8').encode('utf8')).hexdigest(),d,f)
            for profile,row in v['total'].items():
                for k,block in row.items():
                    if type(block) is int:
                        self.assertEqual(block,sum(s[profile][k] for s in v['stations'].values()))
                        continue
                    for sub,x in block.items():
                        self.assertEqual(x,sum(s[profile].get(k,{}).get(sub,0) for s in v['stations'].values()),(profile,k,sub))

    def test_station_conditions(self):
        doc=load('replay.json')
        self.assertEqual(len(doc['total']),10)
        for name,methods in doc['total'].items():
            ref=load('../velocity/guarded.json')['bounded']['total'][name]
            self.assertEqual(methods['base']['hit'],ref['before'])
            self.assertEqual(methods['slope']['hit'],ref['after'])
            for arm,q in methods.items():
                self.assertEqual(q['n'],116)
                self.assertLessEqual(q['three'],q['hit'])
                if name in ('flat','opposite','standing','fold','half','earlyPlateau'):
                    self.assertEqual(q['wrong'],0)
        self.assertEqual(doc['total']['extraSlow']['plus']['hit'],47)

    def test_following_the_exit(self):
        doc=load('extension.json')
        for n,r in doc['total'].items():
            self.assertEqual(r['all'],116)
            for k in ('base','end','late','plus','confirm'):
                self.assertEqual(r[k]['n']+r['exit']+r['approach'],r['all'])
                self.assertLessEqual(r[k]['within3'],r[k]['within5'])
                self.assertLessEqual(r[k]['within5']+r[k]['missed']+r[k]['wrongFloor'],r[k]['stamps'])
        a=combined(doc,'base')
        b=combined(doc,'plus')
        c=combined(doc,'confirm')
        self.assertEqual((a['n'],a['hit'],b['hit'],c['hit']),(134,3,83,83))
        self.assertEqual((a['stamps'],a['within5'],b['within5'],c['within5']),(2183,45,1185,1019))
        self.assertEqual(c['otherLink']+c['wrong']+c['early']+c['lost'],0)
        self.assertEqual(doc['total']['nearBack']['base']['wrong'],22)
        self.assertEqual(doc['total']['nearBack']['confirm']['wrong'],0)
        self.assertEqual(doc['total']['biased']['plus']['early'],2)
        self.assertEqual(doc['total']['biased']['confirm']['early'],0)

    def test_do_not_promote_a_regressing_model(self):
        s=load('stress.json')['total']
        for q in s.values():
            for p in q.values():
                self.assertEqual(p['n'],116)
                self.assertEqual(p['paired'],94)
                self.assertLessEqual(p['hitPaired'],p['hit'])
        self.assertGreater(s['almost']['confirm']['wrong'],s['almost']['base']['wrong'])
        self.assertLess(s['higher']['confirm']['hit'],s['higher']['base']['hit'])
        self.assertEqual(s['roundtrip']['confirm']['hit'],66)
