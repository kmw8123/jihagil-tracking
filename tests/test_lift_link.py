import unittest
from lift_link.proof import build,load
from lift_link.long_replay import combine


class LiftLink(unittest.TestCase):
    def test_version(self):
        self.assertEqual(build(),load('proof.json'))

    def test_station_accounting(self):
        doc=load('confirmed.json')
        self.assertEqual(doc['evidence'],'synthetic_transfer_only')
        self.assertEqual(doc['independent_walks'],0)
        rows=list(doc['stations'].values())
        self.assertEqual(len(rows),105)
        self.assertEqual(sum(s['distinct']>0 for s in rows),98)
        for k in ('before','after','distinct','controls','records','unavailable'):
            self.assertEqual(sum(s[k] for s in rows),doc['totals'][k])
        for s in rows:
            self.assertEqual(s['before'],0)
            self.assertEqual(s['distinct'],s['after'])
            self.assertEqual(s['controls'],2*s['distinct'])
            self.assertEqual(s['unavailable'],0)
            self.assertLessEqual(set(s['issues']),{'same_level'})
        self.assertEqual(doc['totals']['after'],504)
        self.assertEqual(load('replay.json')['totals']['after'],365)

    def test_real_activity_counts(self):
        data=load('full.json')
        self.assertEqual(combine(load('activity.json'),load('long.json')),data)
        self.assertEqual(data['split'],'validation')
        self.assertFalse(data['use_for_station_accuracy'])
        self.assertFalse(data['clock_issues'])
        self.assertEqual((data['records'],data['subjects'],data['replayed_long']),(943,21,7))
        for method in ('unfiltered','seen'):
            group=data[method]
            self.assertEqual((group['all']['elevator'],group['all']['other']),(125,818))
            for name,value in group.items():
                self.assertEqual(sum(value[k] for k in ('correct_direction_only','omitted','opposite_at_least_once')),value['elevator'])
                self.assertTrue(0<=value['false_alarm']<=value['other'])
                self.assertTrue(all(v>=0 for v in value.values()))
            for k,v in group['all'].items():
                self.assertEqual(v,group['with_pressure'][k]+group['insufficient_pressure'][k])
        self.assertEqual(data['seen']['insufficient_pressure']['correct_direction_only'],0)
        self.assertEqual(data['seen']['insufficient_pressure']['false_alarm'],0)
