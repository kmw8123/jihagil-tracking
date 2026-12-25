from pathlib import Path
import json,hashlib,unittest

HERE=Path(__file__).resolve().parents[1]/'continuity'


class Continuity(unittest.TestCase):
    def load(self,name):
        r=json.loads((HERE/name).read_text('utf8'))
        for k,v in r['source'].items():
            self.assertEqual(hashlib.sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),v,k)
        return r

    def check_score(self,v):
        self.assertEqual(v['joint5']+v['pending']+v['wrong']+v['far'],v['ticks'])
        self.assertLessEqual(v['joint3'],v['joint5'])
        self.assertLessEqual(v['end'],v['trips'])
        self.assertLessEqual(v['missing'],v['pending'])

    def test_station_pairs(self):
        doc=self.load('report.json')
        self.assertEqual(set(doc['stations']),{'st-0155','st-1005'})
        for station in doc['stations'].values():
            self.assertEqual(len(station['cases']),6)
            for c in station['cases'].values():
                self.assertEqual(c['live']['end']-c['baseline']['end'],c['won']-c['lost'])
                self.assertEqual(c['stage']['end']-c['live']['end'],c['stageWon']-c['stageLost'])
                for k in ('baseline','live','stage'):
                    d=c[k]
                    self.check_score(d)
                    self.assertEqual(d['ticks'],c['baseline']['ticks'])
                    self.assertEqual(d['trips'],station['menus'])
                    self.assertEqual(d['pending'],d['missing']+d['unresolved']+d['level_pending']+d['blocked'])
            c=station['cases']['0-0']['stage']
            self.assertEqual(c['trips'],c['end'])
            self.assertEqual(c['ticks'],c['joint5'])

    def test_failure_denominators(self):
        a=self.load('zones.json')
        b=self.load('cross.json')
        self.assertEqual(len(b['stations']),100)
        self.assertEqual(len(set(a['stations'])|set(b['stations'])),102)
        for doc in [a,b]:
            for method,total in doc['total'].items():
                self.assertEqual(total['trips'],100)
                for key,v in total.items():
                    self.assertEqual(v,sum(d[method][key] for d in doc['stations'].values()))
                for row in doc['stations'].values():
                    t=row[method]
                    self.check_score(t)
                    self.assertEqual(t['zoneUnknown'],t['pending'])
                    self.assertEqual(t['zone'],t['paid']+t['unpaid']+t['other']+t['transfer'])
                    self.assertLessEqual(t['passBoth'],t['joint5'])
        self.assertEqual(b['total']['skewBefore']['missing'],692)
        self.assertEqual(b['total']['skewAfter']['missing'],692)

    def test_regressions_not_dropped(self):
        b=self.load('cross.json')['stations']
        for old,new,worse,lost in [('before','after',11,8),('skewBefore','skewAfter',14,9)]:
            self.assertEqual(sum(row[old]['joint5']>row[new]['joint5'] for row in b.values()),worse)
            self.assertEqual(sum(row[old]['end']>row[new]['end'] for row in b.values()),lost)
            for row in b.values():
                self.assertEqual(row[old]['ticks'],row[new]['ticks'])
