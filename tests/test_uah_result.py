"""Publication checks and causal receiver-masking rules."""
import unittest
import numpy as np
from uah_trial import sensitivity as test_masks, verify


class Published(unittest.TestCase):
    def test_score_commitment(self):
        verify.main()

    def test_score_does_not_drop_a_difficult_route(self):
        lock = verify.verify_freeze()
        report = verify.read('result')
        report['groups']['route_5']['n'] -= 1
        with self.assertRaisesRegex(ValueError, 'Route pairing'):
            verify.totals(report,lock,True)

    def test_primary_vs_control(self):
        lock = verify.verify_freeze()
        report = verify.read('result')
        report['paired']['wifi']['5']['loss'] -= 1
        with self.assertRaisesRegex(ValueError, 'Inconsistent paired evidence'):
            verify.totals(report,lock,True)

    def test_gap_and_sparse_mask(self):
        t = np.arange(150)*.5
        obs = {3:'weak',22:'strong',62:'stronger',63:'weak',140:'far'}
        choose = test_masks.limited(t,obs,30.)
        self.assertEqual(list(choose),[3,63,140])
        age = test_masks.age(t,choose)
        self.assertTrue(np.isinf(age[:3]).all())
        self.assertEqual(age[3],0.)
        self.assertEqual(age[62],29.5)
        self.assertEqual(age[64],.5)
        for n in (1,3,4,60,63,64,125,141):
            part = {k:v for k,v in obs.items() if k<n}
            short = test_masks.limited(t[:n],part,30.)
            np.testing.assert_array_equal(test_masks.age(t[:n],short),age[:n])


if __name__=='__main__':
    unittest.main()
