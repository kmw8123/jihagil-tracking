import unittest

import numpy as np

from . import trial, measure, audit
from vertical_feed import study
from lift_inertial import review


class Synthetic(unittest.TestCase):
    def replay(self, original, candidate):
        record = dict(t=.5*np.arange(1,9), base=np.zeros(8),
                      y=np.array([0.,1.,2.,3.,3.,2.,1.,0.]),
                      marks=(np.array([0.,2.,4.]),np.array([0.,3.,0.])),
                      original=np.asarray(original),candidate=np.asarray(candidate))
        return measure.summary([record],'original','candidate')

    def test_first_after_boundary_is_a_repeat(self):
        s = self.replay([0,1,1,1,1,1,-1,-1],[0,1,0,0,0,0,-1,0])
        self.assertEqual(s['pairs'],{'right_right':1,'wrong_right':1})
        d = s['previous']
        r = d['interval']
        self.assertEqual((r['carry'],r['previousDirection'],r['recovered'],r['steady']),(1,1,1,1))
        self.assertEqual(d['timing']['firstCorrectAfterWrong']['medianMs'],1000)
        self.assertEqual(d['continuous']['sameAsLastTick'],5)
        self.assertEqual(s['candidate']['continuous']['sameAsLastTick'],0)

    def test_no_recovery_and_missing_are_separate(self):
        s = self.replay([0,1,1,0,0,1,1,1],[0]*8)
        self.assertEqual(s['pairs'],{'right_missing':1,'wrong_missing':1})
        d = s['previous']
        r = d['interval']
        self.assertEqual((r['ended'],r['unended'],r['recent'],r['unrecovered']),(0,1,1,1))
        self.assertIsNone(d['timing']['firstCorrectAfterWrong']['medianMs'])
        self.assertIsNone(s['deltaFirstCommonRight']['medianMs'])

    def test_no_earlier_cue(self):
        s = self.replay([0,0,0,0,0,0,0,1],[0,0,0,1,0,0,0,-1])
        a = s['previous']['interval']
        self.assertEqual(a['unrelated'],1)
        self.assertEqual(a['followsRight'],1)
        self.assertEqual(a['previousDirection'],1)
        self.assertEqual(a['steady'],0)

    def test_a_bracket_can_reverse_and_return(self):
        # End-to-end +3 m. First observed movement is -1 m, then +4 m.
        y = np.array([[10.,0.,0.,0.],[11.,0.,0.,-1.],[12.,0.,0.,3.]])
        frames = [[.5,0.,0.,0,[]],[1.,0.,-1.,-1,[]],
                  [1.5,0.,1.,1,[]],[2.,0.,3.,1,[]]]
        outputs = [[0,0,0],[0,0,0],[1,1,0],[0,1,0]]
        shape, stats, local = audit.classify(frames,outputs,y,'AS4')
        self.assertEqual(shape['reversed'],1)
        self.assertEqual(stats['old']['opposite'],1)
        self.assertEqual(stats['old']['localOpposite'],1)
        self.assertEqual(stats['old']['priorMeasured'],0)
        self.assertEqual(local['old']['right'],2)
        self.assertEqual(local['active']['missing'],1)


class Result(unittest.TestCase):
    def test_sealed_predictions(self):
        p = trial.HERE
        s = review.read(p/'lock.json')
        self.assertEqual(s['source'],trial.sources())
        self.assertEqual(s['original'],review.read(study.HERE/'lock.json')['digest'])
        self.assertEqual((s['streams'],s['frames'],s['prefixChecks'],s['halfFrameChecks']),
                         (8,7445,8,8))
        r = review.read(p/'report.json')
        self.assertEqual(r['score'],review.stamp(p/'measure.py'))
        self.assertEqual(r['lock'],review.stamp(p/'lock.json'))
        self.assertFalse(r['deployed'] or r['independentTest'] or r['fieldVerified'])
        self.assertTrue(r['reusedDevelopment'])

    def test_all_markers_and_gains(self):
        d = review.read(trial.HERE/'report.json')['results']
        for task, n in [('AS4',72),('AS5',24)]:
            for channel in ['pressure','lift']:
                r = d[task][channel]
                pair = r['pairs']
                self.assertEqual(sum(pair.values()),n)
                for arm in ('previous','candidate'):
                    q = r[arm]['interval']
                    self.assertEqual(q['right']+q['wrong']+q['missing'],n)
                    self.assertEqual(q['right'],q['upRight']+q['downRight'])
                    self.assertEqual(q['wrong'],q['recovered']+q['unrecovered'])
                    self.assertEqual(q['wrong'],q['carry']+q['recent']+q['unrelated'])
                    self.assertEqual(q['wrong'],q['ended']+q['unended'])
                a = r['previous']['interval']['right']
                b = r['candidate']['interval']['right']
                gain = sum(v for k,v in pair.items() if k.endswith('_right'))
                loss = sum(v for k,v in pair.items() if k.startswith('right_'))
                self.assertEqual(b-a,gain-loss)
        self.assertEqual(d['AS4']['pressure']['previous']['interval']['wrong'],25)
        self.assertEqual(d['AS5']['lift']['previous']['interval']['wrong'],10)

    def test_posthoc(self):
        d = review.read(trial.HERE/'audit.json')
        self.assertTrue(d['postHoc'])
        self.assertFalse(d['fieldVerified'] or d['independentTest'])
        self.assertEqual(d['source'], audit.signature())
        a = d['results']['AS4']
        self.assertEqual(a['survey']['reversed'],9)
        self.assertEqual(d['results']['AS5']['survey']['reversed'],0)
        for value in d['results'].values():
            for row in value['first'].values():
                self.assertEqual(row['right']+row['opposite']+row['missing'],
                                 value['survey']['segments']*4)
                self.assertLessEqual(row['priorMeasured'],row['reverseSegment'])
                self.assertLessEqual(row['localOpposite'],row['priorOrLocal'])
                self.assertLessEqual(row['priorOrLocal'],row['opposite'])
