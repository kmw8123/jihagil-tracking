"""Synthetic geometry and published aggregates only."""
import json
import unittest
import numpy as np

from radio_alignment.audit import OUT, collisions, describe, report, verify
from radio_alignment.geometry import Raster, floor_guess, interior, rotation
from radio_alignment import contrast


class Geometry(unittest.TestCase):
    def test_code_is_not_a_ground_floor_remap(self):
        self.assertEqual(floor_guess('AB02'),-2)
        self.assertEqual(floor_guess('BF01'),1)
        for value in ('-1','A01','AB00','AF00','AB01?','AF03B','BB1'):
            with self.assertRaises(ValueError):
                floor_guess(value)

    def test_ring_hole_and_disjoint_components(self):
        outline = np.array([[0,0],[10,0],[10,10],[0,10]],float)
        hole = np.array([[3,3],[7,3],[7,7],[3,7]],float)
        shapes = [[outline,hole],[outline+20]]
        x = np.array([[1,1],[5,5],[15,15],[28,25]],float)
        np.testing.assert_array_equal(interior(shapes,x), [True,False,False,True])
        d = Raster(shapes).query(x)
        self.assertEqual(d[0],0.)
        self.assertAlmostEqual(d[1],2.,delta=.14)
        self.assertGreater(d[2],5.)
        self.assertEqual(d[3],0.)

    def test_precision_near_edges(self):
        tri = [[np.array([[0,0],[3,0],[0,3]],float)]]
        x = np.array([[1.,-.02]])
        self.assertEqual(Raster(tri).query(x)[0],0.)
        self.assertFalse(interior(tri,x)[0])

    def test_ambiguous_direction(self):
        p = np.array([[4.,0.],[-4.,0.]])
        forward = p@rotation(.24).T
        reverse = p@rotation(.24+np.pi).T
        np.testing.assert_allclose(forward,reverse[::-1])
        self.assertTrue((np.linalg.norm(forward-reverse,axis=1)>5.).all())

    def test_floor_overlap_with_missing_target(self):
        out = report(dict(floor=np.array([.3,0.,9.,np.inf]),path=np.array([9.,2.,3.,np.inf]),
                          outline=np.zeros(4),vector=np.array([False,True,False,False]),
                          other=np.array([6.,.5,2.,9.])),np.ones(4,bool))
        self.assertEqual(out['layer5'],dict(only=1,both=1,elsewhere=1,neither=1,far_path=1))
        self.assertEqual(out['surface']['missing'],1)
        self.assertEqual(describe(np.array([np.inf]))['p90'],None)
        with self.assertRaises(ValueError):
            describe(np.array([np.nan]))

    def test_high_similarity_can_collapse(self):
        m = np.array([[.8,.3],[.9,.4],[.2,.2],[.1,.55]])
        self.assertEqual(collisions(m),dict(points=4,above=3,distinct=2,mutual=2,largest_group=2))
        self.assertEqual(collisions(np.zeros((5,2)))['above'],0)


class Published(unittest.TestCase):
    def test_contrast_data(self):
        doc = json.loads(contrast.OUT.read_text('utf8'))
        contrast.verify(doc)
        self.assertEqual(doc['areas']['AB02']['other_group']['unique'], 0)
        self.assertEqual(doc['areas']['AB01']['other_group']['mutual'], 5)
        doc['areas']['AB01']['other_group']['unique'] = 0
        with self.assertRaises(ValueError):
            contrast.verify(doc)

    def test_aggregate_checks_and_blocked_output(self):
        doc = json.loads(OUT.read_text('utf8'))
        verify(doc)
        self.assertEqual(doc['stations']['ddp']['no_level'],31)
        self.assertEqual(doc['stations']['gangnam']['source']['surface']['le5'],1624)
        self.assertEqual(doc['stations']['ddp']['candidate']['surface']['le5'],983)
        doc['stations']['ddp']['binding_allowed']=True
        with self.assertRaises(ValueError):
            verify(doc)


class Contrast(unittest.TestCase):
    def test_minimum_shared_transmitters(self):
        q = np.full((1,8),-50.)
        ref = np.array([[-50.,-50.]+[-120.]*6,[-50.]*8])
        scores = contrast.score(q,ref)
        self.assertEqual(scores[0,0],0.)
        self.assertAlmostEqual(scores[0,1],1.,places=5)

    def test_remove_duplicate_rows_and_self(self):
        q = np.full((4,8),-50.)
        k = np.array(['AB02','AB02','BB02','BB01'])
        only = contrast.evaluate(q,k,np.array([-2,-2,-2,-1]),'AB02',
                                 {'source':np.zeros((4,2))})
        self.assertEqual(only['other_group']['references'],1)
        self.assertEqual(only['same_group']['above'],0)
        self.assertEqual(only['other_group']['above'],0)

    def test_mutual_ties_are_excluded(self):
        sim = np.array([[.8,.7,.1],[.8,.6,.4],[.3,.8,.8],[.1,.2,.9],[.1,.1,.1]])
        a,b,mutual = contrast.pairs(sim)
        np.testing.assert_array_equal(a,[0,1,3])
        np.testing.assert_array_equal(b,[0,0,2])
        np.testing.assert_array_equal(mutual,[False,False,True])
