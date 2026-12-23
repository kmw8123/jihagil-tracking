"""Synthetic delayed crossing, regression and denominator checks."""
import json
import unittest
from gate_context import Bank, Crossing
from gate_context.follow import Follow
from gate_context.follow_check import HERE, RADII, fingerprint, score


BANK = Bank(0,0,0,1,0,2,4)
IN = [(i*.5,0,0) for i in range(-5,5)]
AFTER = [(i*.5,0,0) for i in range(5,10)]


def replay(points):
    t=Follow([BANK])
    events=[]
    for p in points:
        event=t.tick(p)
        if event is not None:
            events.append(event)
    return t,events


class FollowTests(unittest.TestCase):
    def test_two_sides_and_wait_for_corroboration(self):
        t,events=replay(IN+AFTER[:3])
        self.assertFalse(events)
        self.assertEqual(t.pending,Crossing(0,1))
        self.assertEqual(t.tick(AFTER[3]),Crossing(0,1))
        self.assertIsNone(t.tick(AFTER[4]))
        _,reverse=replay([(-x,y,f) for x,y,f in IN+AFTER])
        self.assertEqual(reverse,[Crossing(0,-1)])

    def test_retrace_after_apparent_crossing_not_a_second_event(self):
        t,events=replay(IN+AFTER[:1]+IN[::-1]+[(-3,0,0),(-3.5,0,0),(-4,0,0)])
        self.assertFalse(events)
        self.assertEqual(t.counts['reverse'],1)
        self.assertEqual(t.counts['retrace'],1)

    def test_pause_short_resume_or_timeout(self):
        t,events=replay(IN+[IN[-1]]*2+AFTER)
        self.assertEqual(events,[Crossing(0,1)])
        self.assertEqual(t.counts['paused_ticks'],2)
        t,events=replay(IN+[IN[-1]]*10+AFTER)
        self.assertFalse(events)
        self.assertEqual(t.counts['timeout'],1)

    def test_no_continuation_across_gap_level_jump_or_turn(self):
        for p,key in ((None,'gap'),((2,0,1),'gap'),((2,.6,0),'turn'),
                      ((3.25,0,0),'speed'),((5,0,0),'gap')):
            t,events=replay(IN+[p]+AFTER)
            self.assertFalse(events)
            self.assertEqual(t.counts[key],1)

    def test_overlap_never_confirms(self):
        t=Follow([BANK,BANK])
        for p in IN+AFTER:
            self.assertIsNone(t.tick(p))
        self.assertFalse(t.pending)

    def test_pending_is_not_flushed_at_end_of_observations(self):
        points=[p[:2] for p in IN+AFTER[:2]]
        row=score([BANK],points,0,(0,0),Crossing(0,1),5)
        self.assertEqual((row['raw_correct'],row['correct'],row['lost']),(1,0,1))
        self.assertEqual((row['pending_end'],row['events']),(1,0))

    def test_hold_uses_half_of_full_bank_length_in_both_directions(self):
        for half in (1.5,2.,3.):
            for direction in (1,-1):
                tracker=Follow([Bank(0,0,0,1,0,half,4.)])
                for j in range(-6,8):
                    self.assertIsNone(tracker.tick((direction*j*half/4,0,0)))
                self.assertEqual(tracker.tick((direction*2*half,0,0)),Crossing(0,direction))
                self.assertEqual(tracker.wait,4)

    def test_prefix_independent_of_turn_or_forward_future(self):
        t=Follow([BANK])
        a=[t.tick(p) for p in IN]
        t.reset()
        b=[t.tick(p) for p in IN+AFTER]
        self.assertEqual(a,b[:len(a)])

    def test_false_reversal_with_large_offset_is_not_hidden(self):
        approach=[(i*.5,0) for i in range(-18,0)]
        back=approach+approach[-2::-1]
        a=score([BANK],back,0,(3,0),Crossing(0,1),None)
        self.assertEqual((a['raw_false_alarm'],a['false_alarm']),(1,0))
        b=score([BANK],back,0,(5,0),Crossing(0,1),None)
        self.assertEqual((b['raw_false_alarm'],b['false_alarm']),(1,1))


class ReportTests(unittest.TestCase):
    def test_denominators_and_original_baseline(self):
        d=json.loads((HERE/'follow.json').read_text(encoding='utf8'))
        self.assertEqual(d['source'],fingerprint())
        old=json.loads((HERE/'report.json').read_text(encoding='utf8'))
        self.assertEqual(set(d['rotations']),{'0.0','22.5'})
        for angle,block in d['rotations'].items():
            self.assertEqual(set(block),set(map(str,RADII)))
            for r,v in block.items():
                p,n=v['through'],v['return']
                self.assertEqual(p['cases'],576)
                self.assertEqual(n['cases'],576)
                self.assertEqual(p['correct']+p['none']+p['incorrect'],576)
                self.assertEqual(p['raw_correct']+p['gained']-p['lost'],p['correct'])
                self.assertEqual(n['none']+n['false_alarm'],576)
                self.assertEqual(n['raw_false_alarm']+n['new_alarm']-n['removed'],n['false_alarm'])
                if angle=='0.0':
                    self.assertEqual(old['offsets'][r]['total']['through']['correct'],p['raw_correct'])
                    self.assertEqual(old['offsets'][r]['total']['return']['false_alarm'],n['raw_false_alarm'])


if __name__=='__main__':
    unittest.main()
