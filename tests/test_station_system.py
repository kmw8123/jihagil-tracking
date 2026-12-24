import unittest
from station_system.registry import HERE,verify
from station_system.project import load,decision


class StationSystem(unittest.TestCase):
    def test_catalogue(self):
        d=load(HERE/'coverage.json')
        t=verify(d)
        self.assertGreaterEqual(t['stations'],105)
        self.assertEqual(t['stations'],t['station_replay'])
        self.assertEqual(t['origins'],t['reachable'])
        self.assertEqual(t['started'],4*t['origins'])
        self.assertEqual(t['ticks'],25*t['started'])
        self.assertEqual(t['menu'],t['normal']+t['elevator'])
        self.assertEqual(t['conversion_failed'],0)
        self.assertTrue(all(not r['mobileTrial'] and r['frame']=='unverified' for r in d['stations'].values()))

    def test_omit_or_upgrade(self):
        d=load(HERE/'coverage.json')
        partial={**d,'stations':dict(list(d['stations'].items())[:-1])}
        with self.assertRaises(ValueError):verify(partial)
        d['stations']['st-0222']['fieldVerified']=True
        with self.assertRaises(ValueError):verify(d)

    def test_field_gate(self):
        report=decision()
        self.assertFalse(report['all_station_scores_met'])
        self.assertFalse(report['field_evidence_complete'])
        self.assertEqual(report['stations_met'],0)
        self.assertEqual(len(report['per_station']),report['stations'])
        self.assertTrue(all(q['joint5_pct'] is None and q['status']=='no_test'
                           and len(q['missing_contexts'])==5 for q in report['per_station'].values()))
