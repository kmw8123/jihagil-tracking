import unittest
import numpy as np
from route_transfer import online,online_check,consensus,evaluate,bounded,motion
from .test_route_policy import track


class StreamChecks(unittest.TestCase):
    def test_one_vote_per_second(self):
        c=tuple((3j,.99) for _ in range(8))
        self.assertIsNone(online.fit([c,c]))
        point,score=online.fit([c,c,c])
        self.assertAlmostEqual(point,3j,places=12)
        self.assertEqual(score,.99)

    def test_far_alternatives_veto(self):
        c=((-15j,.93),(12.,.94))
        self.assertIsNone(online.fit([c]*13))
        weak=((-15j,.43),(12.,.94))
        self.assertAlmostEqual(online.fit([weak]*13)[0].real,12.)

    def test_drop_first_and_reset(self):
        d=online.Tracker('phone')
        self.assertIsNone(d.update(None,None,0.))
        self.assertEqual(d.update(7j,1,.2),7j)
        self.assertFalse(d.used)
        d.reset()
        self.assertEqual(d.update(8j,1,.2),8j)
        self.assertEqual(d.time,0)
        self.assertFalse(d.used)

    def test_missing_and_level(self):
        d=online.Tracker('research')
        for i in range(60):
            f=0 if i<30 else -1
            c=((7j,.93),) if i%2==0 else ()
            d.update(0j,f,0j,c)
            self.assertEqual(d.used,i%2==0 and i%30>=4)
            self.assertLessEqual(len(d.moves),7)
            self.assertLessEqual(len(d.grid),13)
        self.assertIsNone(d.update(None,None,0j))
        self.assertFalse(d.grid)
        self.assertEqual(d.previous,0j)

    def test_wrong_inputs(self):
        for mode in online.CONFIG:
            d=online.Tracker(mode)
            for args in [(0,1,0,[(0j,1.1)]),(1,None,0),(None,0,0),(np.inf,1,0),
                         (0,-1,np.nan),(0,1,1j,[(0j,.6)]*9)]:
                with self.assertRaises(ValueError):
                    d.update(*args)
            self.assertEqual(d.time,-1)
            d.update(0j,0,0j)
            with self.assertRaises(ValueError):
                d.update(0j,0,0j,[(0j,.6)])
            self.assertEqual(d.time,0)
        with self.assertRaises(ValueError):
            online.Tracker('future')

    def test_prefix_does_not_move_history(self):
        for mode in online.CONFIG:
            s,v,r=track(37)
            s[9:18,2]=1
            s[24:26]=np.nan
            for impl in (bounded.choose,motion.choose):
                fn=lambda a,b,c:impl(a,b,c,mode)
                out,active=fn(s,v,r)
                for n in (1,2,7,14,17,24,25,26,31,33):
                    evaluate.check_cut(fn,s,v,r,out,active,n)

    def test_batch_agreement(self):
        s,v,r=track(233)
        s[0]=np.nan
        s[60:80,2]=-1
        s[140:142]=np.nan
        v[76:90]*=-1.
        s[110:122,0]=np.arange(12)*.24
        r['score'][50:60]=.03
        for mode,variant in online.POLICY.items():
            self.assertEqual(online.CONFIG[mode],bounded.PARAMS[mode])
            display,used=motion.choose(s,v,r,mode)
            screen,mask=online_check.replay(mode,s,v,r)
            np.testing.assert_allclose(screen,display[variant],atol=1.e-7,rtol=0.)
            np.testing.assert_array_equal(mask,used[variant])
            evaluate.motion(s,screen)

    def test_turn_not_blocked(self):
        s,v,r=track(30)
        s[15:,1]=s[13::-1,1].tolist()+[-.45]
        v[15:]*=-1
        c=consensus.centers(s,v,r)
        axis,_=motion.course(s,v,c)
        self.assertEqual(axis[15],0j)
        np.testing.assert_allclose(motion.forward(s,v,c,axis),s,atol=1.e-7)
