"""All fixtures are synthetic and cover scoring, never model training."""
import unittest
import numpy as np
from . import measure as m


class TestExitStudy(unittest.TestCase):
    def test_land_and_reverse_use_survey_shape_only(self):
        xyz=np.array([[0.,0.,0.],[1.,0.,1.],[1.,1.,1.],[1.,2.,2.]])
        parts=[(0,1,'up'),(1,2,'landing'),(2,3,'up')]
        self.assertEqual(m.geometry(xyz,parts,0)['turn'],90.)
        self.assertEqual(m.geometry(xyz,parts,0)['next'],'landing')
        self.assertEqual(m.geometry(xyz,parts,2)['next'],'terminal')
        back=xyz[[0,1,0]]
        q=m.geometry(back,[(0,1,'up'),(1,2,'down')],0)
        self.assertEqual((q['next'],q['turn'],q['returns']),('reverse',180.,True))

    def test_first_tick_overlaps_and_turn_cancels_motion(self):
        raw=m.projection([(1,0,'moving'),(.5,0,'moving'),(-.5,0,'moving')])
        q=m.movement(raw,0,1,3,True)
        self.assertEqual((q['path'],q['net'],q['full']),(1.,0.,.5))
        self.assertEqual(m.movement(raw,0,1,3,False)['full'],1.)
        reverse=m.movement(raw,0,2,3,False)
        self.assertEqual(reverse['along'],-.5)

    def test_status_gaps_and_tail(self):
        raw=m.projection([(1,0,'moving'),(0,0,'missing')])
        bad=m.movement(raw,0,1,3,True)
        self.assertEqual(bad,dict(missing=2))
        self.assertEqual(m.exposure([bad])['valid'],0)
        with self.assertRaises(ValueError):
            m.projection([(1,0,'missing')])

    def test_relative_pressure_is_signed_and_causal(self):
        a=1000.*np.exp(-np.array([0.,1.,1.8,1.9,1.9,2.7])/8434.5)
        q=m.evidence(a,1,4,5,1,2)
        self.assertTrue(q['plateau'])
        self.assertAlmostEqual(q['residual'],.1)
        self.assertAlmostEqual(q['extra'],0)
        self.assertEqual(q,m.evidence(a[:5],1,4,5,1,2))
        self.assertFalse(m.evidence(a,1,4,5,-1,2)['compatible'])
        self.assertIsNone(m.evidence(a,0,4,5,1,2)['plateau'])
        self.assertFalse(m.evidence(a,1,4,6,1,2)['plateau'])

    def test_no_fabricated_marker_or_beyond_tail(self):
        xyz=np.array([[0.,0.,0.],[1.,0.,2.],[1.,2.,2.],[2.,2.,0.]])
        ms=np.array([0,1250,2750,4500])
        groups=[(0,1,'up'),(1,2,'landing'),(2,3,'down')]
        one=[(.2,0.,'moving')]*12
        pressure=np.full(12,np.nan)
        cases=m.diagnose(xyz,ms,groups,[one,one],pressure)
        self.assertNotIn('later_marker',cases[0]['shifts'][1000])
        self.assertEqual(cases[0]['shifts'][1500]['later_marker'],2.)
        self.assertEqual(len(cases[1]['shifts']),1)
        summary=m.summarize(cases)
        self.assertEqual(summary['n'],2)
        q=summary['post']['2000']
        self.assertEqual((q['in_survey'],q['out_of_survey']),(1,1))
        self.assertEqual(q['pressure']['height_missing'],1)
        self.assertEqual(summary['plateau']['no_reference'],2)
        self.assertAlmostEqual(q['baseline']['full_only_path']['median'],.6)

    def test_distinguishes_on_time_late_absent_and_incomplete(self):
        def case(traces):
            return {'shifts':{k:{'pressure':{'plateau':v},**{mode:dict(missing=0,
               moving=1,path=.2,net=.2,full=.2,along=.2) for mode in m.MODELS}}
               for k,v in zip(m.SHIFTS,traces)}}
        rows=[case([True]*5),case([False,False,True,False,True]),case([False]*5),
              case([None]*5),case([True])]
        q=m.signal(rows)
        self.assertEqual((q['no_reference'],q['incomplete'],q['no_plateau_in_window']),(1,1,1))
        self.assertEqual((q['first_in_window']['0'],q['first_in_window']['1000']),(1,1))
        self.assertEqual(q['delayed'],1)
