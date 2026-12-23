"""Synthetic trip logic and aggregate report checks only."""
import json
import unittest

from gate_context import Bank, Crossing, Tracker
from gate_context.check import DIR, HERE, RADII, observations, score, version


H = Bank(-1,0.,0.,1.,0.,2.,4.)
V = Bank(-2,0.,0.,0.,1.,2.,4.)
PATH = [(i/2,0.,-1) for i in range(-6,7)]


def replay(points, banks=(H,)):
    tracker = Tracker(banks)
    return [tracker.tick(p) for p in points]


def not_empty(seq):
    return [x for x in seq if x is not None]


class ProgressTests(unittest.TestCase):
    def test_both_directions_once_and_only_after_exit(self):
        result = replay(PATH)
        self.assertEqual(not_empty(result),[Crossing(0,1)])
        self.assertEqual(result[10],Crossing(0,1))
        self.assertEqual(not_empty(replay(PATH[::-1])),[Crossing(0,-1)])
        self.assertEqual(not_empty(replay(PATH+PATH[::-1])),[Crossing(0,1),Crossing(0,-1)])

    def test_stopped_near_exit_does_not_duplicate(self):
        path = PATH[:11]+[PATH[10]]*15+[PATH[9],PATH[10],PATH[11]]
        self.assertEqual(not_empty(replay(path)),[Crossing(0,1)])

    def test_reversal_before_or_after_centre_without_reaching_opposite_mouth(self):
        for i in (4,6,7,9,10):
            prefix=PATH[:i]
            self.assertFalse(not_empty(replay(prefix+prefix[::-1])))
            self.assertEqual(replay(prefix),replay(prefix+PATH[i:])[:i])

    def test_missing_frame_floor_or_large_jump_drops_evidence(self):
        for bad in (None,(0,0,-2),(float('nan'),0,-1)):
            self.assertFalse(not_empty(replay(PATH[:6]+[bad]+PATH[7:])))
        self.assertFalse(not_empty(replay(PATH[:4]+PATH[9:])))
        self.assertFalse(not_empty(replay(PATH[4:])))

    def test_adjacent_bank_and_width_not_lane_identity(self):
        adjacent=Bank(-1,0.,5.,1.,0.,2.,4.)
        for shift,want in ((-1.6,[Crossing(0,1)]),(1.7,[Crossing(0,1)]),
                           (2.5,[]),(5.,[Crossing(1,1)])):
            self.assertEqual(not_empty(replay([(x,shift,f) for x,_,f in PATH],(H,adjacent))),want)

    def test_axes_and_floor_are_local_to_bank(self):
        self.assertEqual(not_empty(replay([(0,x,-2) for x,_,_ in PATH],(H,V))),[Crossing(1,1)])
        self.assertFalse(not_empty(replay([(0,x,-1) for x,_,_ in PATH],(H,V))))
        self.assertFalse(not_empty(replay([(x,0,-2) for x,_,_ in PATH],(H,V))))

    def test_overlapping_decisions_abstain(self):
        tracker=Tracker([H,H])
        for point in PATH[:11]:
            self.assertIsNone(tracker.tick(point))
        self.assertTrue(tracker.ambiguous)
        tracker.reset()
        self.assertFalse(tracker.ambiguous)

    def test_side_entry_within_bank_does_not_arm(self):
        self.assertFalse(not_empty(replay([(0,3,-1),(0,1.5,-1)]+PATH[6:])))
        self.assertFalse(not_empty(replay(PATH[:4]+[(-1,1.5,-1),(0,2.1,-1),(0,1,-1)]+PATH[7:])))

    def test_displaced_retreat_can_be_a_false_alarm(self):
        a,b,mid=observations([(-10,0),(-2,0)],[(2,0),(5,0)])
        correct=Crossing(0,1)
        self.assertEqual(score([H],a,-1,(0,0),correct,mid)['correct'],1)
        self.assertEqual(score([H],b,-1,(0,0),correct,None)['false_alarm'],0)
        self.assertEqual(score([H],b,-1,(3,0),correct,None)['false_alarm'],1)
        self.assertEqual(score([H],a,-1,(3,0),correct,mid)['early'],1)

    def test_multiple_events_are_counted(self):
        p=[q[:2] for q in PATH]
        row=score((H,),p+p[::-1],-1,(0,0),Crossing(0,1),6)
        self.assertEqual((row['events'],row['duplicate'],row['opposite'],row['correct']),(2,1,1,0))
        with self.assertRaises(ValueError):
            Bank(0,0,0,1.,1.,2.,3.)


class AggregateTests(unittest.TestCase):
    def test_every_paired_direction_and_no_missed_cases(self):
        data=json.loads((HERE/'report.json').read_text(encoding='utf8'))
        self.assertEqual(data['source'],version())
        self.assertEqual((data['banks'],data['directions'],data['trials']),(11,72,5760))
        for r in RADII:
            row=data['offsets'][str(r)]
            self.assertEqual(set(row['by_direction']),set(DIR))
            for kind in ('through','return'):
                total=row['total'][kind]
                self.assertEqual(total['cases'],576)
                for key in total:
                    self.assertEqual(total[key],sum(s[kind][key] for s in row['by_direction'].values()))
            for d in DIR:
                positive=row['by_direction'][d]['through']
                negative=row['by_direction'][d]['return']
                self.assertEqual(positive['none']+positive['incorrect_event']+positive['correct'],72)
                self.assertEqual(negative['none']+negative['false_alarm'],72)
                if r==0:
                    self.assertEqual(row['by_direction'][d],row['by_direction']['E'])


if __name__=='__main__':
    unittest.main()
