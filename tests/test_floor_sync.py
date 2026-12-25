import unittest
from floor_sync.verify import verify,read,HERE


class FloorSyncTest(unittest.TestCase):
    def test_include_clustered_short_missing(self):
        totals=verify()
        for v in totals.values():
            self.assertEqual((v['n'],v['ticks']),(1396,26194))
            self.assertEqual(v['trial']-v['old'],v['fixed']-v['lost'])
            self.assertLessEqual(v['trial5']+v['pending']+v['wrong'],v['ticks'])
        self.assertEqual(totals['onTime']['trial'],1347)
        self.assertEqual(totals['gap']['lost'],2)
        self.assertEqual(totals['early1']['lost'],1)
        self.assertEqual(totals['early2']['lost'],1)
        self.assertLess(totals['onTime']['joint5'],totals['onTime']['end_pct'])

    def test_pace_and_stops(self):
        d=read(HERE/'pace.json')
        self.assertEqual(d['rebuildFailed'],1)
        self.assertEqual(d['cases']['before']['resume'],0)
        self.assertEqual(d['cases']['restart']['resume'],1118)
        self.assertEqual(d['cases']['before']['ticks'],d['cases']['restart']['ticks'])
        self.assertLess(d['cases']['stride8']['resume'],d['cases']['stride2']['resume'])

    def test_verified_1f_to_2f_now_in_isolated_set(self):
        old=read(HERE/'report.json')
        row=next(q for q in old['stations'] if q['id']=='st-1002')
        self.assertEqual((row['stats']['normal'],row['stats']['nearby'],row['count']),(2,0,2))
        self.assertFalse(any(q['id']=='st-1002' for q in read(HERE/'additional.json')['stations']))
        self.assertEqual(read(HERE/'additional.json')['counts']['collapsed'],62)
