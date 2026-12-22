"""Boundary and no-lookahead checks for the automatic switch."""
import unittest
import numpy as np
from track_pool import gaps,passages,score,follow
from tests.test_track_pool import fake,run


class Reception(unittest.TestCase):
    def test_unresolved_radio_arrival_resets_clock(self):
        raw=np.full((70,4),np.nan)
        raw[25,3]=0.
        raw[60]=[1.,0.,1.,.6]
        self.assertEqual(np.flatnonzero(gaps.gaps(raw)).tolist(),[24,*range(50,60)])

    def test_no_signal_does_not_immediately_enter_long_gap(self):
        c=gaps.Switch()
        for j in range(32):
            row=c.step((.5*j,0.,2.),.5,True,False,(False,0j,0j),(True,10.+.5*j,0j))
            self.assertEqual(c.last,j>=24)
            self.assertEqual(row[2],j>=26)
        z,_,on=c.step((16.,0.,2.),.5,True,True,(False,0j,0j),(True,40.,0j))
        self.assertFalse(on)
        self.assertLessEqual(abs(z[0]-row[0][0]),1.500001)

    def test_subsample_matches_all_callbacks(self):
        w,m=fake(85)
        w['fix'][:]=np.nan
        w['fix'][39]=[0.,1.,2.,0.]
        dense=dict(z=m['z'],w=np.full_like(m['route'],1./16))
        d=gaps.observations(w)
        idx=np.flatnonzero(gaps.gaps(w['fix']))
        a=gaps.candidates(d,dense,idx)
        b=gaps.candidates(d,dense,np.arange(len(w['screen'])))
        for k in a:
            np.testing.assert_allclose(a[k],b[k][idx],atol=1.e-6)
        p=run(w,m)
        full=gaps.routed(w,p,idx,a)[0]
        for n in [10,24,25,33,41,76]:
            old={k:v[:n] for k,v in w.items()}
            ix=idx[idx<n]
            c=gaps.candidates(gaps.observations(old),{k:v[:n] for k,v in dense.items()},ix)
            result=gaps.routed(old,{k:v[:n] for k,v in p.items()},ix,c)[0]
            np.testing.assert_allclose(result,full[:n],atol=1.e-6)

    def test_same_as_existing_passage_distribution(self):
        w,m=fake()
        ref=dict(z=m['z'],w=np.full_like(m['route'],1./16))
        p=run(w,m)
        d=score.initialize(w,m,m)
        from tests.test_track_pool import models
        old=passages.add(d,ref,(w['screen'][:,0]+1j*w['screen'][:,1])[:,None],p,models())
        a=follow.decision(passages.choose(p,old,0,'passages'),'pool')
        new=gaps.candidates(gaps.observations(w),ref,np.arange(len(w['screen'])))
        b=follow.decision(new,'pool')
        np.testing.assert_array_equal(a['select'],b['select'])
        np.testing.assert_allclose(a['z'][a['select']],b['z'][b['select']])
