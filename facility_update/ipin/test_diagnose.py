"""Synthetic sparse-position checks and aggregate-only replay audit."""
import unittest
import json
import numpy as np
from .diagnose import components, context, outcome, separate, breakdown
from .continuity import gaps,totals
from .predict import read,HERE,sha


class Diagnosis(unittest.TestCase):
    def test_vector_partition(self):
        for a,b,parts in [(3+0j,1+0j,(2,2,0)),(2j,-2j,(4,0,4)),
                          (1j,0j,(1,1,0)),(3+0j,4j,(5,1,24**.5))]:
            c=components(np.complex128(a),np.complex128(b))
            np.testing.assert_allclose(c,parts)
            self.assertAlmostEqual(c[0]**2,c[1]**2+c[2]**2)
            self.assertTrue(all(type(v) is float for v in c))

    def test_soft_facility_evidence(self):
        centres={'one':0j,'two':9j,'three':18j}
        self.assertEqual(context(centres,0j,8j),'disjoint')
        self.assertEqual(context(centres,4.5j,10j),'overlap')
        self.assertEqual(context(centres,4.5j,28j),'display_away')
        self.assertEqual(context(centres,28j,4.5j),'no_nearby_truth')
        self.assertEqual(outcome(True,False,False),'wrong_floor')

    def test_sparse_groups_and_boundary(self):
        t=np.arange(.5,41,.5)
        target=np.array([[0,0,0,0],[2,0,0,1],[12,0,0,1],
                        [12.5,0,0,1],[39,0,0,2],[40,0,0,1]],float)
        baseline=np.zeros((len(t),3))
        baseline[t>=2,2]=1
        baseline[t>=20,2]=2
        raised=baseline.copy()
        raised[t>12,0]=8
        tracks={'learned_static':baseline,'stairs':raised}
        markers={0:{'centre':0j},1:{'centre':0j},2:{'centre':0j}}
        q,flags=separate(t,tracks,np.isin(t,[2,20]),target,markers,'stairs')
        self.assertEqual(flags,['overlap'])
        self.assertEqual([x['state'] for x in q],['lost','lost','wrong_floor'])
        self.assertEqual([r.get('reason') for r in q],['early_hit','no_early_mark',None])
        result=breakdown(q[:2])
        self.assertEqual(result['length_larger'],1)
        self.assertEqual(result['usable'],1)
        json.dumps(result,allow_nan=False)

    def test_aggregates(self):
        path=HERE/'attribution.json'
        if not path.exists():
            self.skipTest('Run the post-hoc replay first')
        findings=read(path)
        for k,v in findings['sha256'].items():
            self.assertEqual(sha(HERE/k),v)
        previous=read(HERE/'summary.json')['scores']
        for arm,q in findings['results'].items():
            self.assertEqual(sum(q['late'].values()),159)
            self.assertEqual(q['lost']['count'],previous[arm]['after_10s']['loss'])
            self.assertEqual(q['late']['wrong_floor'],17)
            self.assertEqual(q['correct_floor']['count'],142)
            self.assertEqual(q['lost']['count'],sum(q['lost']['early'].values()))
            self.assertEqual(sum(q['first_event_marks'].values())+q['events_without_early_mark'],27)

    def test_different_first_floor(self):
        t=np.arange(.5,24,.5)
        target=np.array([[0,0,0,0],[2,0,0,0],[12,0,0,1],[13,0,0,1],[15,0,0,1]],float)
        baseline=np.zeros((len(t),3))
        baseline[t>=2,2]=1
        raised=baseline.copy()
        raised[t>12,0]=8
        tracks={'learned_static':baseline,'stairs':raised}
        markers={0:{'centre':0j},1:{'centre':0j}}
        result=totals(list(gaps(t,tracks,t==2,target,markers,'stairs')))
        self.assertEqual(result['n'],2)
        self.assertEqual(result['first_reason'],{'still_on_previous':2})
        self.assertEqual(result['eligible_chords'],2)
        self.assertEqual(result['same_floor_anchor_within_10s'],2)
        self.assertEqual(result['first_same_floor_is_loss'],0)
        self.assertEqual(result['early_hits'],[2,2])
        json.dumps(result,allow_nan=False)

    def test_continuity_pins(self):
        path=HERE/'continuity.json'
        if not path.exists():
            self.skipTest('Run continuity first')
        doc=read(path)
        for k,v in doc['sha256'].items():
            self.assertEqual(sha(HERE/k),v)
        for k,d in doc['results'].items():
            self.assertEqual(d['n'],sum(d['first_reason'].values()))
            self.assertEqual(d['n'],sum(d['zone'].values()))
            self.assertEqual(d['n'],d['first_same_floor_is_loss']+d['eligible_chords'])


if __name__=='__main__':
    unittest.main()
