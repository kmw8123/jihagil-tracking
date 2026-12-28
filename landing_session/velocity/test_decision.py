import unittest
from hashlib import sha256
from .test_fit import read
from .fit import HERE

def check_sources(case,doc,root,key):
    for name,digest in doc[key].items():
        case.assertEqual(sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),digest,name)

class CombinedComparison(unittest.TestCase):
    def test_observations_are_development_only(self):
        s,n,g=read('station.json'),read('nist.json'),read('grade.json')
        self.assertEqual(s['models']['slope'],n['model_sha256'])
        self.assertEqual(s['models']['slope'],read('fit.json')['model'])
        self.assertTrue(n['baseline_reproduced'])
        self.assertFalse(n['field_verified'] or n['independent_test'] or n['deployed'])
        self.assertFalse(g['field_verified'] or g['independent_test'] or g['model_evaluation'])
        self.assertEqual(g['archive_sha256'],n['archive_sha256'])
        for doc in (g,n):
            check_sources(self,doc,HERE,'source_sha256_lf')
        h=read('../benchmarks/height_rate.json')
        check_sources(self,h,HERE.parent/'benchmarks','source_sha256_lf')
        self.assertEqual(h['people'],1)
        for k in ['AS4','AS5']:
            data=n['results'][k]
            self.assertEqual(len(data['devices']),4)
            for name,q in data['pooled'].items():
                self.assertEqual(q['n'],sum(v[name]['n'] for v in data['devices'].values()))
                for metric in ('net','path'):
                    c=q['change'][metric]
                    self.assertEqual(c['better']+c['worse']+c['same'],q['n'])

    def test_single_speed_replacement_rejected(self):
        measured=read('validation.json')
        same=measured['all']['sameFloor']
        stairs=measured['stairs']['floorChange']
        self.assertLess(stairs['after']['mae'],stairs['before']['mae'])
        self.assertGreater(same['after']['mae'],1.01*same['before']['mae'])
        self.assertFalse(read('station.json')['mapGatePassed'])
        self.assertTrue(read('nist.json')['nist_guards']['all_conditions'])

    def test_gate_by_approach(self):
        d=read('guarded.json')
        check_sources(self,d,HERE,'source')
        self.assertEqual(d['models'],read('station.json')['models'])
        self.assertTrue(d['synthetic'] and not d['fieldVerified'])
        self.assertEqual(d['total']['extraSlow']['after'],0)
        self.assertEqual(d['bounded']['total']['extraSlow']['after'],12)
        traces=read('trace.json')
        final=read('departure.json')
        for results in [traces,final]:
            check_sources(self,results,HERE,'source')
            self.assertTrue(results['synthetic'] and not results['fieldVerified'])
            self.assertEqual(set(results['stations']),set(d['stations']))
        for station,result in traces['stations'].items():
            very_slow=d['bounded']['stations'][station]['extraSlow']
            for counts in result.values():
                self.assertEqual(sum(counts.values()),very_slow['n'])
            self.assertEqual(result['stage'].get('hit',0),very_slow['after'])
            lost=result['stage']['removedNearEnd']
            self.assertEqual(result['status']['unknown'],lost)
            details=final['stations'][station]
            self.assertEqual(details['phase'],{'nearAndActive':lost})
            self.assertEqual(details['walking'],{'gait':lost})
            self.assertEqual(set(details['reason'])-{'outsidePolyline','pastEnd'},set())
            if station!='gangnam':
                self.assertEqual(details['reason'],{'pastEnd':lost})
                self.assertEqual(details['support'],{'eligible':lost})
            for counts in details.values():
                self.assertEqual(sum(counts.values()),lost)
        for r in (d,d['bounded']):
            self.assertEqual(set(r['stations']),{'gangnam','ddp','wangsimni'})
            self.assertEqual(len(r['total']),10)
            for profile,totals in r['total'].items():
                for k,value in totals.items():
                    self.assertEqual(value,sum(st[profile][k] for st in r['stations'].values()))
                self.assertEqual(totals['n'],116)
                self.assertEqual(totals['after']-totals['before'],totals['gained']-totals['lost'])
                if profile!='extraSlow':
                    b=read('station.json')['total'][profile]['stride']
                    self.assertEqual(totals['before'],b.get('hit',0))
                for key in ('wrong','early','lost','lost3'):
                    self.assertEqual(totals[key],0)
                if profile in ('flat','opposite','standing'):
                    self.assertEqual(totals['changed'],0)
