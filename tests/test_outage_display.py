import unittest

import numpy as np
from outage import coast, guard, verify, handover
from uah_trial.compare import profile


class Screen(unittest.TestCase):
    def test_agree_on_uniform_motion(self):
        old = np.c_[.5*np.arange(180),np.zeros((180,2))]
        got = coast.render(old,old,np.full(len(old),.5+0j),{})
        np.testing.assert_allclose(got,old)

    def test_before_first_and_after_last(self):
        old = np.zeros((100,3))
        new = old.copy()
        new[:,1] = 4.
        view = guard.render(old,new,{10:True})
        np.testing.assert_allclose(view[:10],0.)
        np.testing.assert_allclose(view[15:20,1],4.)
        np.testing.assert_allclose(view[50:],0.)
        profile(view)
        np.testing.assert_array_equal(guard.render(old,new,{}),old)

    def test_interrupted_cycle(self):
        t = 1000.+.5*np.arange(1,481)
        events = dict.fromkeys(range(480),1)
        for offset in (0,40,80):
            dropped = guard.cycle(t,events,offset)
            self.assertEqual(len(dropped),240)
            self.assertEqual(guard.cycle(t[:341],dict.fromkeys(range(341),1),offset),
                             {k:v for k,v in dropped.items() if k<341})
        with self.assertRaises(ValueError):
            guard.cycle(t,events,12)

    def test_unknown_and_floor(self):
        old = np.zeros((12,3))
        old[3] = np.nan
        new = old.copy()
        got = coast.render(old,new,np.zeros(12),{})
        self.assertTrue(np.isnan(got[3]).all())
        new[4,2] = 2
        with self.assertRaises(ValueError):
            guard.render(old,new,{})
        with self.assertRaises(ValueError):
            coast.render(old,new,np.zeros(12),{})

    def test_unreliable_signal(self):
        a = np.array([0.,0.,0.])
        pending = coast.Coast()
        pending.update(a,a,.2j,(np.array([20j]),np.zeros(1),np.full(1,.001),np.ones(1),0))
        self.assertIsNone(pending.anchor)
        pending.update(a,a,.2j,(np.array([5j]),np.zeros(1),np.ones(1),np.ones(1),0))
        self.assertIsNotNone(pending.anchor)
        next_floor = np.array([0.,0.,1.])
        pending.update(next_floor,next_floor,0j,None)
        self.assertIsNone(pending.anchor)

    def test_partial_reception_cannot_rewrite_earlier_motion(self):
        a = np.zeros((351,3))
        b = a.copy()
        b[:,0] = 24.
        age = np.r_[np.full(30,np.inf),.5*np.arange(321)]
        result = handover.render(a,b,age)
        self.assertEqual(result[29,0],0.)
        self.assertGreater(result[30,0],0.)
        self.assertLessEqual(result[30,0],1.5)
        self.assertLess(abs(result[-1,0]),.1)
        profile(result)
        np.testing.assert_array_equal(result[:56],handover.render(a[:56],b[:56],age[:56]))
        np.testing.assert_array_equal(a,handover.render(a,b,np.full(len(a),np.inf)))

    def test_published_integrity(self):
        verify.verify()


if __name__=='__main__':
    unittest.main()
