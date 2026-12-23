"""Synthetic tests and public aggregate checks only."""
import unittest
import numpy as np
from radius_audit.diagnose import align,classify,summarize
from radius_audit.verify import verify,verify_group


class RadiusAuditTests(unittest.TestCase):
    def test_partitions_and_candidate_ranks(self):
        prior=np.zeros((7,3))
        prior[1:,0]=6.
        prior[5:,2]=1.
        prior[6,0]=0.
        z=np.full((7,8),9.+0j)
        z[1,0]=5j
        z[2,2]=4j
        z[3,7]=-5.
        z[4:]=0.
        q=np.ones(z.shape)
        q[4]=0.
        flags=classify(prior,z,q,np.zeros(7,complex),np.zeros(7))
        g=summarize(flags,np.ones(7,bool))
        verify_group(g)
        self.assertEqual((g['prior5'],g['floor_only'],g['both'],g['xy_only']),(1,1,1,4))
        self.assertEqual([g['top'+k+'_available'] for k in '138'],[1,2,3])
        self.assertEqual(g['top8_empty'],1)
        self.assertEqual(g['top8_lost_if_replaced'],1)
        with self.assertRaises(ValueError):
            verify_group(dict(g,top8_hit=2))

    def test_last_issued_tick(self):
        t=np.array([.5,1.,1.5])
        base=np.zeros((3,3))
        base[:,0]=t
        z=np.ones((3,8),complex)
        q=np.ones((3,8))
        got=align(t,base,z,q,np.array([.99,1.,1.49]))[0]
        np.testing.assert_array_equal(got[:,0],[.5,1.,1.])
        for bad in (.4,2.1):
            with self.assertRaises(ValueError):
                align(t,base,z,q,np.array([bad]))

    def test_missing_candidate(self):
        z=np.full((1,8),complex(np.nan,np.nan))
        q=np.zeros((1,8))
        base=np.array([[9.,0.,0.]])
        t=np.array([.5])
        a=align(t,base,z,q,t)
        result=classify(*a,np.array([0j]),np.array([0.]))
        self.assertTrue(result['top8_unavailable'][0])
        self.assertTrue(result['top8_empty'][0])
        with self.assertRaises(ValueError):
            align(t,base,z,np.ones_like(q),t)

    def test_suppressed_slot_keeps_its_rank(self):
        t=np.array([.5])
        base=np.array([[7.,0.,0.]])
        z=np.full((1,8),8.+0j)
        z[0,3]=0.
        q=np.array([[1.,.8,0.,.7,.6,.4,.2,.1]])
        result=classify(*align(t,base,z,q,t),np.array([0j]),np.array([0.]))
        self.assertFalse(result['top3_available'][0])
        self.assertTrue(result['top8_available'][0])
        self.assertTrue(result['gap_before_valid'][0])
        q[0,3]=.9
        with self.assertRaises(ValueError):
            align(t,base,z,q,t)

    def test_published_results(self):
        verify()
