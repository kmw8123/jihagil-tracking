"""Synthetic overlap fixtures and immutable aggregate checks."""
import json
import unittest
from passage_audit.geometry import Tagged,diagnosis
from station_passages.graph import Passage


def line(n,a,b,kind='walk',both=True):
    return Passage(n,n+1,0,0,[a,b],kind,both)


def probe(full,keep=None,via=None,step=1.):
    return diagnosis(Tagged(full),Tagged(keep if keep is not None else full),
                     (0,0,0),(step,0),None if via is None else (1.,0),step*1.25,via)


class Overlap(unittest.TestCase):
    def setUp(self):
        self.a=line(1,(-4,0,0),(4,0,0))
        self.b=line(3,(4,0,0),(-4,0,0))
        self.c=line(5,(-3,0,0),(2,0,0))
        self.via=[(-1.,0.,0.),(0.,0.,0.)]

    def test_identical_reversed_and_partial(self):
        d=probe([self.a,self.b],via=self.via)
        self.assertEqual(d['full']['shape'],'same_extent')
        self.assertTrue(d['full']['repeat'])
        self.assertTrue(d['all_proven'])
        self.assertEqual(d['ingress'],'multiple')
        d=probe([self.a,self.c])
        self.assertTrue(d['all_proven'])
        self.assertEqual(d['walk']['shape'],'collinear')
        self.assertFalse(probe([self.a,self.c],step=2)['all_proven'])

    def test_unverified_or_forbidden_arc(self):
        d=probe([self.a,self.c],[self.a],self.via)
        self.assertEqual(d['overlap'],'full_only')
        self.assertTrue(d['all_agree'])
        self.assertFalse(d['all_proven'])
        backwards=line(3,(4,0,0),(-4,0,0),both=False)
        d=probe([self.a,self.b],[self.a,backwards],self.via)
        self.assertFalse(d['all_proven'])
        self.assertEqual(d['ingress'],'unique')
        self.assertEqual(d['walk']['matches'],'2')

    def test_crossing_and_height_are_not_duplicates(self):
        cross=line(3,(0,-2,0),(0,2,0))
        d=probe([self.a,cross],via=self.via)
        self.assertEqual(d['full']['shape'],'noncollinear')
        self.assertEqual(d['ingress'],'unique')
        self.assertFalse(d['all_proven'])
        upper=line(3,(-4,0,.2),(4,0,.2))
        d=probe([self.a,upper])
        self.assertEqual(d['full']['height'],'over_5cm')
        self.assertFalse(d['full']['repeat'])
        self.assertFalse(d['all_proven'])

    def test_gate_mouth_and_approach(self):
        gate=line(3,(0,0,0),(1,0,0),'gate')
        d=probe([self.a,gate],[self.a])
        self.assertEqual(d['full']['shape'],'nodes_and_edges')
        self.assertTrue(d['full']['nonwalk'])
        self.assertFalse(d['all_agree'])
        lane=Passage(('mouth',),7,0,0,[(-4,0,0),(4,0,0)],both=False)
        d=probe([self.a,lane])
        self.assertEqual(d['full']['source'],'approach+ordinary')
        self.assertTrue(d['all_proven'])

    def test_mismatched_observation(self):
        with self.assertRaises(ValueError):
            probe([self.a])

    def test_original_projection_artifact_classed_separately(self):
        def native(x):
            return ('vertex',0,(x,0,0))
        a=Passage(native(-4),native(4),0,0,[(-4,0,0),(4,0,0)])
        b=Passage(native(-3),native(2),0,0,[(-3,-3e-6,0),(2,2e-6,0)])
        d=probe([a,b])
        self.assertEqual(d['full']['shape'],'noncollinear')
        self.assertEqual(d['full']['native'],'collinear')
        self.assertFalse(d['all_proven'])
        self.assertTrue(d['native_1mm'])

    def test_fixed_sources_and_counts(self):
        from passage_audit import audit
        doc=json.loads(audit.FILE.read_text('utf8'))
        prior=json.loads((audit.HERE/'../arc_match/transfer.json').read_text('utf8'))
        self.assertEqual(doc['source'],audit.version())
        gangnam=doc['sites']['gangnam']
        self.assertEqual(gangnam['initial']['n'],355)
        self.assertEqual(gangnam['later']['ingress'],{'unique':243})
        self.assertEqual(gangnam['all']['overlap'],{'both':535,'full_only':63})
        self.assertEqual(gangnam['initial']['all_proven'],37)
        for site,n in [('gangnam',598),('ddp',0)]:
            result=doc['sites'][site]
            self.assertEqual(result['replay'],prior['sites'][site])
            self.assertEqual(result['all']['n'],n)
            self.assertEqual(result['initial']['n']+result['later']['n'],n)
            for group in ('initial','later','all'):
                row=result[group]
                self.assertEqual(sum(row['overlap'].values()),row['n'])
                self.assertEqual(sum(row['ingress'].values()),row['n'])
                self.assertLessEqual(row['all_proven'],row['all_agree'])
                self.assertLessEqual(row['all_agree'],row['walk_agrees'])
                self.assertEqual(sum(row['proof_by_shape'].values()),row['all_proven'])
                for side in ('full','walk'):
                    for counts in row[side].values():
                        self.assertEqual(sum(counts.values()),row['n'])


if __name__=='__main__':
    unittest.main()
