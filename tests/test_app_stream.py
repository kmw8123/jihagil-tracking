import unittest
from pathlib import Path
from map_filter.evaluate import stamp,read

ROOT=Path(__file__).resolve().parents[1]/'app_stream'


class Application(unittest.TestCase):
    def test_app_current_inputs(self):
        d=read(ROOT/'report.json')
        self.assertTrue(d['appMaps'] and d['simulatedTransport'])
        self.assertFalse(d['realDevice'] or d['fieldVerified'])
        self.assertEqual(d['stationCount'],d['mobileCount']+d['lineCount'])
        self.assertEqual((d['stationCount'],d['mobileCount'],d['origins'],d['unsupported']),(105,3,632,0))
        for k,v in d['source'].items():
            if '.' in k:
                self.assertEqual(stamp(ROOT/k),v)
        for name,count in [('mobile',40),('total',632)]:
            table=d[name]
            for mode in ['clean','gap']:
                n=table[mode+'_frames']
                self.assertEqual(n,count*16)
                self.assertEqual(n,table[mode+'_matchedFrames'])
                self.assertEqual(n,sum(table.get(mode+'_'+k,0) for k in
                                       ('blocked','mapped','missing','unresolved','level_pending')))
            self.assertEqual(table['gap_expectedGap'],table['gap_missing'])
            self.assertEqual(table['gap_signalRestored'],count)

    def test_renderer(self):
        d=read(ROOT/'renderer.json')
        q=d['counts']
        self.assertTrue(d['simulatedInterface'] and d['hostJVM'])
        self.assertFalse(d['fieldVerified'] or d['realDevice'])
        self.assertEqual(q['origins']*2,q['subscriptions'])
        for k in ['staleIgnored','starts','stops','gps']:
            self.assertEqual(q[k],q['subscriptions'])
        self.assertEqual(q['missingOutside']+q['earlyEnd']+q['failedOpen'],0)
        self.assertEqual(q['missing'],q['origins']*4)
        self.assertEqual(q['frames'],q['subscriptions']*16)
        self.assertEqual(q['restored'],q['origins'])
        self.assertGreater(q['comparisons'],0)

    def test_artifacts(self):
        for k in ['bundle.json','renderer.json']:
            d=read(ROOT/k)
            for name,value in d['sources'].items():
                self.assertEqual(stamp(ROOT/name),value)
        d=read(ROOT/'bundle.json')
        self.assertEqual(d['time'],stamp(ROOT/'../temporal_vote/time.json'))
        self.assertEqual(d['pace'],read(ROOT/'../pace_transfer/portable.json')['digest'])
        self.assertEqual(len(d['files']),4)
        self.assertTrue(d['buildOnly'])
        self.assertFalse(d['packaged'] or d['device'])
