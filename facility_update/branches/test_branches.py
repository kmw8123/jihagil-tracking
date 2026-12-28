import unittest,numpy as np
from .model import proposal_mass,redraw
from .run import HERE,p,HOME

class Checks(unittest.TestCase):
    def test_proposal(self):
        pos=np.array([.02+.12j,.44+.14j,-1j,0-2j,2000+4j])
        w=np.array([.7,.26,.01,.03,0.])
        q=proposal_mass(pos,w)
        self.assertAlmostEqual(q.sum(),1.)
        self.assertGreater(q[2],w[2])
        self.assertEqual(q[4],0.)
        self.assertAlmostEqual(q[2]/q[3],w[2]/w[3])
        self.assertAlmostEqual(q[1]/q[0],w[1]/w[0])
        np.testing.assert_allclose(q,proposal_mass(pos+5-10j,w))
        # Selection probability times unnormalised importance ratio.
        np.testing.assert_allclose(q[:-1]*(w[:-1]/q[:-1]),w[:-1])

    def test_single_and_sparse(self):
        rng=np.random.default_rng(2)
        w=np.r_[0.,1.,np.zeros(766)]
        ids,mass=redraw(np.arange(768)*1j,w,rng)
        self.assertTrue(np.all(ids==1))
        np.testing.assert_allclose(mass,1./768)
        w[:]=1./768
        z=np.ones(768,complex)
        np.testing.assert_allclose(proposal_mass(z,w),w)
        ids,mass=redraw(z,w,rng)
        np.testing.assert_array_equal(ids,np.arange(768))
        np.testing.assert_allclose(mass,w)

    def test_outputs(self):
        d=p.read(HERE/'comparison.json')
        self.assertEqual(d['control'],p.read(HOME/'joint.json')['prediction'])
        self.assertEqual(d['prefix'],9)
        self.assertFalse(d['field_verified'])
        for f,v in d['source'].items():self.assertEqual(p.sha(HERE/f),v)
        for k,g in d['scores'].items():
            a,b=g['control'],g['current']
            self.assertEqual(a['hit5']+g['gained']-g['lost'],b['hit5'])
            self.assertEqual(a['floor'],b['floor'])
            self.assertEqual(g['old_support']+g['gained_candidates']-g['lost_candidates'],g['new_support'])
            self.assertLessEqual(g['restored_support'],g['previously_absent'])
        for m,n in d['scores']['all'].items():
            if type(n) is int:self.assertEqual(sum(d['scores'][k][m] for k in p.src.EVAL),n)

if __name__=='__main__':unittest.main()
