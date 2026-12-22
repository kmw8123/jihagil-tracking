"""Published aggregate invariants, without laboratory data or development recordings."""
import json
from pathlib import Path
import unittest


class Evidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        cls.results=json.loads((root/'field_turn'/'metrics.json').read_text('utf8'))
        cls.control=json.loads((root/'track_pool'/'metrics.json').read_text('utf8'))

    def test_same_score_and_denominator(self):
        for key in ('evaluation','radio','near','gap','native'):
            for mode,record in self.results[key]['modes'].items():
                before=self.control['primary']['modes'][mode]['scores']['single']
                self.assertEqual(record['scores']['baseline']['pass5'],before['pass5'])
                for name,x in record['scores'].items():
                    self.assertEqual(x['floor_count'],before['floor_count'])
                    self.assertEqual(x['changes'],98)
                    self.assertEqual(x['references'],691)
                    self.assertEqual(x['references'],sum(x[k] for k in
                        ('pass5','wrong_xy_only','wrong_floor_only','wrong_both','missing')))
                    for d in ('3','5'):
                        pair=x['vs_baseline'][d+'m']
                        self.assertEqual(before['pass'+d]+pair['gain']-pair['loss'],x['pass'+d])
                    self.assertEqual(record['hands'][name]['references'],260)
                    a=record['strata'][name]
                    self.assertEqual((a['places']['groups'],a['routes']['groups']),(163,25))
                    u=a['subsets']['unfamiliar']
                    self.assertEqual((u['count'],u['place_count']),(6,3))

    def test_opportunity_is_not_a_recovery(self):
        for mode,s in self.results['reach']['modes'].items():
            for label in ('errors','far'):
                c=s[label]
                self.assertEqual(c['now_reachable'],0)
                self.assertLessEqual(c['whole_top'],c['whole_turn'])
                self.assertLessEqual(c['whole_turn'],c['whole_all'])
                self.assertLessEqual(c['whole_all'],c['whole_reachable'])
                self.assertLessEqual(c['whole_reachable'],c['count'])
                self.assertLessEqual(c['whole_new']+c['whole_previous'],c['whole_all'])
        self.assertLess(self.results['reach']['modes']['fast']['errors']['other_view'],15)

    def test_sources_and_coverage(self):
        s=self.results['sensor_counts']
        for split,n in [('train',311),('validation',63)]:
            self.assertEqual(sum(c['walks'] for c in s[split].values()),n)
            for c in s[split].values():
                self.assertLessEqual(c['angle'],c['strength'])
                self.assertLessEqual(c['strength'],c['ticks'])
        e=self.results['stream']
        self.assertEqual((e['counts']['checks'],e['counts']['ticks']),(189,56533))
        self.assertLessEqual(e['worst'],1.e-6)
        x=self.results['audit']['reception']
        self.assertLess(x['parsed_both']['ticks'],x['retained_wifi']['ticks'])

    def test_running_coverage(self):
        sessions=self.results['running']['sessions']
        self.assertEqual(set(sessions),{'A_hand','A_pocket','B_hand','B_pocket'})
        for session in sessions.values():
            self.assertEqual(set(session),{'0.5','2.0','6.0'})
            for window in session.values():
                self.assertGreater(window['n'],0)
                for rate in ('native','grid'):
                    self.assertEqual(window[rate]['mean'],window[rate]['shifted_mae'][1])
