import unittest
from unittest.mock import patch
from io import StringIO
from base64 import b64decode
import numpy as np

from lift_inertial import review
from . import study


class Grading(unittest.TestCase):
    def test_invalid_reading_not_a_conversion_or_clock_origin(self):
        e = study.sensors.Event
        samples = [e(999,0,6,(1800.,)), e(1004,5000000,6,(1000.,)),
                   e(1004,5000000,6,(1001.,)), e(1005,7000000,4,(1.,2.,3.))]
        out = StringIO()
        with patch.object(study.sensors, 'iter_events', return_value=iter(samples)):
            c = study.callbacks(b'',1000,out)
        self.assertEqual((c['seen'],c['sent'],c['invalidPressure'],c['dropped']),(4,2,1,2))
        rows = np.frombuffer(b64decode(out.getvalue().splitlines()[0]),'<f8').reshape(-1,6)
        np.testing.assert_array_equal(rows,[[4e6,4e6,6,1000.,0.,0.],[6e6,6e6,4,1.,2.,3.]])
        self.assertEqual(c['maxShiftNs'],1e6)

    def labels(self):
        # Launch time is given. Later readings are used exclusively for grading.
        return np.array([[10.,0.,0.,0.],[12.,0.,0.,3.],[14.,0.,0.,0.]])

    def frames(self):
        return [[.5*i,1.,float(i == 4)*3,0,[]] for i in range(1,9)]

    def test_first_cue_and_opposite_are_different(self):
        frames = self.frames()
        frames[1][3] = -1
        frames[2][3] = 1
        frames[3][4] = [1,-1]
        frames[4][3] = -1
        result = study.assess(frames,self.labels())
        self.assertEqual(result['up']['directionWrong'],1)
        self.assertEqual(result['up']['liftRight'],1)
        self.assertEqual(result['up']['liftOppositeEver'],1)
        self.assertEqual(result['down']['directionRight'],1)
        self.assertEqual(result['down']['liftMissing'],1)
        self.assertEqual(result['markers']['within1'],2)

    def test_no_mark_carryover_across_restarts(self):
        frames = self.frames()
        for row in frames[4:]:
            row[1] = 3.
        result = study.assess(frames,self.labels())
        self.assertEqual(result['markers']['within1'],1)
        self.assertEqual(result['up']['heightWithin1'],1)
        self.assertEqual(result['down']['heightAvailable'],0)

    def test_do_not_borrow_future_measurements(self):
        labels = self.labels()
        labels[1,0] -= .001
        frames = self.frames()
        frames[3][3] = 1
        frames[-1][2] = None
        result = study.assess(frames,labels)
        self.assertEqual(result['up']['directionMissing'],1)
        self.assertEqual(result['down']['directionWrong'],1)
        self.assertEqual(result['markers']['within1'],0)
        self.assertEqual(result['markers']['markers'],2)


class Evidence(unittest.TestCase):
    def test_source_and_model(self):
        lock = review.read(study.HERE/'lock.json')
        self.assertEqual(lock['source'],study.provenance())
        self.assertEqual(lock['archive'],study.reference.SPEC[1])
        self.assertEqual((lock['walks'],lock['streams']),(2,8))
        self.assertEqual(sum(q['invalidPressure'] for t in lock['counts'].values()
                             for q in t.values()),4)
        for t in study.TASKS:
            for d in study.raw.DEVICES:
                q = lock['counts'][t][d]
                self.assertEqual(q['sent']+q['dropped'],q['seen'])
                self.assertEqual(q['seen'],sum(study.raw.expected(t,d)[k] for k in ('ACCE','GYRO','PRES')))
                self.assertLessEqual(q['late'],q['sent'])

    def test_coverage(self):
        result = review.read(study.HERE/'report.json')
        self.assertTrue(result['reusedDevelopment'])
        self.assertFalse(result['fieldVerified'] or result['independentTest'] or result['deployed'])
        self.assertEqual(result['lock'],review.stamp(study.HERE/'lock.json'))
        for t, n, expected in [('AS4',182,18),('AS5',18,6)]:
            self.assertEqual(set(result['results'][t]),set(study.raw.DEVICES))
            for d, entry in result['results'][t].items():
                m = entry['markers']
                self.assertEqual(m['markers'],n)
                self.assertLessEqual(m['within1'],m['available'])
                self.assertEqual(entry['up']['total']+entry['down']['total'],expected)
                if d == 'OnePlus':
                    self.assertEqual(m['available']+m['directionTicks'],0)
                for key in ('up','down'):
                    v = entry[key]
                    for cue in ('direction','lift'):
                        self.assertEqual(sum(v[cue+k] for k in ('Right','Missing','Wrong')),v['total'])
                        self.assertGreaterEqual(v[cue+'OppositeEver'],v[cue+'Wrong'])
                    self.assertLessEqual(v['heightWithin1'],v['heightAvailable'])
                    self.assertLessEqual(v['heightAvailable'],v['total'])


if __name__ == '__main__':
    unittest.main()
