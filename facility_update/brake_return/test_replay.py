import unittest

from ..lift_imu_evidence.test_evidence import sample
from ..lift_imu_evidence import horizontal
from .run import code, HERE, read
from .model import ARMS
from .nonlift import pulses, stats, version


class ReplayChecks(unittest.TestCase):
    def test_previous_outputs_identical(self):
        control = read(horizontal.HERE/'horizontal.json')
        locked = read(horizontal.HERE/'horizontal_lock.json')
        seal = read(HERE/'lock.json')
        self.assertEqual(seal['control'],locked['predictions'])
        self.assertEqual(seal['source'],locked['allBaseline'])
        self.assertEqual(seal['files'],code())
        self.assertEqual(seal['streams'],8)
        self.assertEqual(seal['prefixChecks'],seal['streams'])
        result = read(HERE/'report.json')
        self.assertEqual(list(ARMS),result['order'])
        self.assertEqual(result['scoring']['script'],
                         horizontal.digest((HERE/'score.py').read_bytes().replace(b'\r\n',b'\n')))
        for group, row in control['result'].items():
            new = result['result'][group]
            for name, val in row.items():
                self.assertEqual(val,new[name][:3] if isinstance(val,list) else new[name])

    def test_intervals_and_jumps(self):
        result = read(HERE/'report.json')
        self.assertTrue(result['developmentOnly'])
        self.assertFalse(result['deployed'] or result['independentTrial'])
        for key,n in [('lift',24),('adjacent',48),('stairs',728)]:
            q = result['result'][key]
            self.assertEqual(q['intervals'],n)
            for i in range(len(ARMS)):
                for suffix in ('Three','Five'):
                    errors = q['above'+suffix+'Metres']
                    self.assertEqual(errors[i],errors[0]-q['acquired'+suffix][i]+q['lost'+suffix][i])
                self.assertLessEqual(q['improvedIntervals'][i]+q['worseIntervals'][i],n)
                self.assertLessEqual(q['backwardTicks'][i],q['changedTicks'][i])
                if i>=3:
                    self.assertEqual(q['jumpsAboveOnePointFiveMetres'][i],0)
                    self.assertLessEqual(q['maxJumpMetres'][i],.925)
        self.assertEqual(result['result']['lift']['jumpsAboveOnePointFiveMetres'][2],2)

    def test_signs(self):
        bins = [sample(.8),sample(.7),sample(.7),sample(-.7),
                sample(-.7),sample(-.8),sample(.7)]
        out = pulses(bins)
        self.assertEqual(out.tolist(),[1,0,-1])
        self.assertEqual(stats([out,out[1:2]])['affectedIntervals'],1)

    def test_nonlift_lock(self):
        p = read(HERE/'nonlift_lock.json')
        self.assertEqual(p['code'],version())
        self.assertEqual(p['streams'],24)
        self.assertEqual(p['source'],read(horizontal.HERE/'lock.json')['source'])
        report = read(HERE/'nonlift.json')
        self.assertTrue(report['magnitudeOnly'] and report['developmentOnly'])
        self.assertEqual(report['summary']['lift']['intervals'],24)
        self.assertEqual(report['nonLift']['intervals'],4124)
        for k,n in report['nonLift'].items():
            self.assertEqual(n,sum(q[k] for label,q in report['summary'].items() if label!='lift'))

    def test_the_out_of_lift_harm_is_retained(self):
        result = read(HERE/'report.json')['result']
        v = ARMS.index('vertical')
        self.assertEqual(result['lift']['aboveThreeMetres'][v],0)
        self.assertEqual(result['lift']['aboveFiveMetres'][v],0)
        self.assertEqual(result['lift']['backwardTicks'][v],0)
        self.assertEqual(result['stairs']['worseIntervals'][v],7)
        self.assertEqual(result['adjacent']['worseIntervals'][v],12)
        i = ARMS.index('bounded')
        self.assertEqual(result['lift']['backwardTicks'][i],20)
        self.assertEqual(result['lift']['meanDistanceErrorMetres'][i],
                         result['lift']['meanDistanceErrorMetres'][2])
