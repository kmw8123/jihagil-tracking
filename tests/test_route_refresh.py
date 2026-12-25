import unittest,json,hashlib
from pathlib import Path

H=Path(__file__).resolve().parents[1]/'route_refresh'
def read(f):return json.loads((H/f).read_text('utf8'))
def stamp(f):return hashlib.sha256((H/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()


class GateRefresh(unittest.TestCase):
    def test_base_failure_kept(self):
        d=read('rolling.json')
        self.assertEqual(d['engine'],read('../sample_recovery/edges.json')['engine'])
        self.assertEqual(d['code'],stamp('rolling.mjs'))
        self.assertEqual(102,len(d['stations']))
        self.assertEqual(sum(s['failed']>0 for s in d['stations'].values()),12)
        self.assertEqual([d['total'][k] for k in ['menus','arrived','failed','gateLoop']],[3658,3374,284,284])
        for f in ['retry','tail','package-retry']:
            d=read(f+'.json')['total']
            self.assertEqual([d[k] for k in ('normal','elevator')],[204,80])
        self.assertEqual(read('retry.json')['total']['failed'],20)
        self.assertEqual(read('phase.json')['total']['arrived'],20)
        self.assertEqual(read('tail.json')['total']['failed'],15)

    def test_unchanged_full_list(self):
        b=read('rolling.json')
        seen=set()
        for f in ['final-0.json','final-1.json']:
            d=read(f)
            self.assertEqual(d['engine'],'d0146ea378d84edd6a62f0db46e39919be0787dc7297d589f5e409f006d50161')
            self.assertEqual(d['base'],b['engine'])
            self.assertEqual(d['simulation'],b['code'])
            self.assertEqual(d['check'],stamp('final.mjs'))
            self.assertEqual(d['replay'],stamp('phase.mjs'))
            self.assertEqual(d['package'],'b0010a076da8066d6bb202b2766af14a51037534d9155bd5a73c67faef7b50cf')
            self.assertEqual(len(d['stations']),51)
            for k,v in d['total'].items():
                self.assertEqual(v,sum(row.get(k,0) for row in d['stations'].values()))
            for key,row in d['stations'].items():
                self.assertNotIn(key,seen)
                seen.add(key)
                for k in ('normal','elevator','menus'):self.assertEqual(row[k],b['stations'][key][k])
                self.assertEqual(row['menus'],row['arrived'])
                self.assertEqual(row['menus'],row['dual'])
                self.assertEqual(row['failed'],0)
                self.assertEqual(row['backtracks'],0)
        self.assertEqual(seen,set(b['stations']))

    def test_reader_only_pairs(self):
        r=read('fare.json')
        self.assertEqual(r['tracker'],stamp('../continuity/live.mjs'))
        self.assertEqual(r['code'],stamp('fare.mjs'))
        base=read('../continuity/report.json')['stations']['st-1005']['cases']
        for k,entry in r['results'].items():
            for col in ['ticks','wrong','pending','joint3','joint5','far']:
                self.assertEqual(entry['reader'][col],base[k]['live'][col])
            for v in entry.values():
                self.assertEqual(v['joint5']+v['far']+v['pending']+v['wrong'],v['ticks'])
                self.assertEqual(v['trips'],60)
            self.assertLessEqual(entry['reader']['zone'],base[k]['live']['zone'])
        self.assertEqual(r['results']['0.36-0']['reader']['zone'],81)
        self.assertEqual(r['results']['0.36-0']['combined']['zone'],68)

    def test_step_pairs(self):
        r=read('../tread_link/report.json')
        for k,v in r['source'].items():self.assertEqual(stamp('../tread_link/'+k),v)
        rows=r['stations']
        self.assertEqual(len(rows),7)
        self.assertEqual(sum(s['pairs'] for s in rows.values()),1789)
        for k,v in rows.items():
            self.assertEqual(v['passed'],2*v['pairs'])
            self.assertEqual(v['fare'],0)
            self.assertEqual(v['prior']['ticks'],v['next']['ticks'])
            if k!='st-1703':self.assertEqual(v['prior'],v['next'])
            else:self.assertEqual([v['prior']['joint5'],v['next']['joint5']],[91,206])
