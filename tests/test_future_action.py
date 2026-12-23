"""Run action rollout on short deterministic walks, including a mid-hold floor switch."""
import unittest
import numpy as np
from tests.test_future_risk import example
from future_risk import action,features as ft


class Blending(unittest.TestCase):
    def test_rollout_matches_train(self):
        for change in (False,True):
            a,view=example()
            old=view.copy()
            # A later observation changes the incumbent smoothly.
            old[10:,1]=np.minimum(7.,np.arange(len(old)-10)+1.)
            if change:
                for p in (a['s'],view,old):
                    p[11:,2]=2.
            label=np.array([8.+0j])
            y=np.array([[8.,0,0,old[16,2]]])
            (x,gain,w),stats=action.train(a,view,old,y,label,True)
            self.assertEqual(stats['rows'],1)
            self.assertAlmostEqual(w.sum(),1.)
            self.assertEqual(x[0,191],0.)
            choice=np.zeros(len(old))
            choice[7:9]=1.
            _,_,good,start,*_=action.options(a,view,old,True,np.arange(len(old)))
            for idx,strength in enumerate((.5,1.)):
                cmd=(choice.astype(bool),choice,view[:,0]+0j,choice*strength)
                p,stats=action.play(a['v'],old,good,start,cmd)
                lost=abs(old[16,1])
                utility=ft.utility(np.array([abs(p[16,1]),lost]))
                self.assertAlmostEqual(gain[0,idx],utility[0]-utility[1])
                self.assertEqual(stats['cancel'],int(change))
                self.assertEqual(stats['active'],3 if change else 9)
                np.testing.assert_array_equal(p[:,2],old[:,2])
                self.assertLessEqual(np.max(np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)),1.50001)

    def test_future_is_label_only(self):
        a,v=example()
        old=v.copy()
        mark=np.array([[8.,0,0,1.]])
        def features():
            return action.train(a,v,old,mark,np.array([8.+0j]),True)[0]
        x,g,w=features()
        a['v'][9:]+=1j
        old[12:,1]=2.
        u,t,b=features()
        np.testing.assert_array_equal(x,u)
        np.testing.assert_array_equal(w,b)
        self.assertFalse(np.array_equal(g,t))

    def test_counterfactual_limits(self):
        from future_risk.diagnose import what_if
        v=np.zeros(13,complex)
        p=np.zeros_like(v)
        cand=np.array([12.+0j,25.+0j,0j])
        np.testing.assert_array_equal(what_if(cand,p,v,2,10,12.+0j),[True,True,False])
        self.assertFalse(what_if(cand,p,v,2,10,25.+0j).any())

    def test_all_outputs(self):
        from future_risk import verify
        verify.main()


if __name__=='__main__':
    unittest.main()
