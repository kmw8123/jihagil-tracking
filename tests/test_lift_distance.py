from pathlib import Path
import unittest
import numpy as np
from lift_inertial import model,review
from lift_distance import segments,regress

HERE=Path(__file__).resolve().parents[1]/'lift_distance'

class InertialHeight(unittest.TestCase):
    def test_pressure_is_a_separate_proxy(self):
        t=np.arange(0.,6.,.125)
        a=np.c_[t,t,t,t]
        p=np.c_[t,1000*np.exp(-np.clip(t-1.,0.,3.)*3./8434.5)]
        key,value=segments.reference(a,p,1)
        self.assertEqual(key,'eligible')
        self.assertAlmostEqual(value,9.)
        self.assertEqual(segments.reference(a,p,-1)[0],'incompatible')
        self.assertEqual(segments.reference(a,p[:0],1)[0],'absent')
        q=p.copy()
        q[:,0]+=3
        self.assertEqual(segments.reference(a,q,1)[0],'unaligned')
        q=p.copy()
        q[0,1]+=1
        self.assertEqual(segments.reference(a,q,1)[0],'unstable')

    def test_first_window_is_final_and_causal(self):
        f=np.zeros((11,27))
        f[:,24]=3.
        index=np.r_[20:26,42:47]
        direction=np.r_[np.ones(6),-np.ones(5)].astype(int)
        scores=np.r_[[.8,.81,.91,.83,.86,.76],np.ones(5)]
        h=model.Hypotheses(index,direction,scores,f)
        received=np.arange(1,55)*.25
        pick=segments.first(h,scores,received,13.5)
        self.assertEqual(pick[:2],(1,22))
        self.assertIsNone(segments.first(h,scores,received,6.))
        x=np.zeros((54,4))
        x[:,0]=x[:,2]=9.80665
        x[9:12,[0,2]]+=.6
        x[20:23,[0,2]]-=.6
        before=segments.channels(x,pick)
        self.assertEqual(len(before),48)
        self.assertGreater(before[41],0.)
        x[pick[2]:]=np.nan
        np.testing.assert_array_equal(before,segments.channels(x,pick))
        x[20]=np.nan
        self.assertIsNone(segments.channels(x,pick))

    def test_nonresponses_and_wrong_sign_count_as_failures(self):
        truth=np.array([1,1,-1,0])
        data={'y':np.array([4.,4.,-4.,np.nan]),'reason':np.array(['eligible']*3+['other']),
              'sign':np.array([1,0,1,1])}
        p=np.tile([4.,np.nan,4.,4.],(3,1)).T
        scores=regress.score(data,truth,np.arange(4),p)
        self.assertEqual(scores['reference'],3)
        self.assertEqual(scores['otherAlarms'],1)
        for row in scores['tests'].values():
            self.assertEqual([row[k] for k in ('at90','opposite','held')],[1,1,1])

    def test_artifact_integrity(self):
        train=review.read(HERE/'frozen.json')
        dev=review.read(HERE/'development.json')
        self.assertEqual(dev['frozen'],review.stamp(HERE/'frozen.json'))
        self.assertEqual(train['inputs'],segments.stamp())
        self.assertEqual(train['source'],review.stamp(HERE/'regress.py'))
        self.assertFalse(dev['fieldVerified'] or dev['independent'] or dev['stationTracks'])
        self.assertEqual(train['trained']['dimensions'],48)
        self.assertEqual(len(set(f['weights'] for f in train['folds'])),3)
        for cohort,records,lifts in [(train['diagnostic'],1489,239),(dev['metrics'],943,125)]:
            self.assertEqual(cohort['records'],records)
            self.assertEqual(cohort['lifts'],lifts)
            self.assertEqual(sum(cohort['reasons'].values()),lifts)
            self.assertEqual(cohort['noFirst']+cohort['correctFirst']+cohort['wrongFirst'],lifts)
            for t in cohort['tests'].values():
                self.assertEqual(t['estimated']+t['held'],cohort['reference'])
                self.assertLessEqual(t['at90'],t['at150'])
                self.assertLessEqual(t['at150'],t['at300'])
                self.assertLessEqual(t['at300']+t['opposite'],t['estimated'])

    def test_first_alert_diagnostic(self):
        t=review.read(HERE/'timing.json')
        self.assertEqual(t['source'],review.stamp(HERE/'timing.py'))
        self.assertEqual(t['frozen'],review.stamp(HERE/'development.json'))
        self.assertTrue(t['analysisOnly'])
        self.assertFalse(t['fieldVerified'])
        scores=review.read(HERE/'development.json')['metrics']['tests']['extraTrees']
        self.assertEqual(t['counts']['no_candidate'],scores['held'])
        self.assertEqual(t['counts']['wrong_sign'],scores['opposite'])
        self.assertEqual(t['counts']['hit'],scores['at90'])
        for key in ['wrong_sign','hit','height_missed']:
            self.assertEqual(sum(q[key] for q in t['pressureByLastBin'].values()),t['counts'][key])

    def test_spacing_contains_no_station_coordinates(self):
        d=review.read(HERE/'doors.json')
        self.assertFalse(d['fieldVerified'])
        self.assertEqual(d['engine'],review.read(HERE.parent/'lift_context/plus-round.json')['engine'])
        self.assertEqual(d['source'],review.stamp(HERE/'doors.py'))
        self.assertEqual(d['totals']['ambiguous'],sum(sum(a.values()) for a in d['gaps'].values()))
        self.assertEqual(min(int(k) for a in d['gaps'].values() for k in a),5400)

if __name__=='__main__':
    unittest.main()
