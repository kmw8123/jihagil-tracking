"""No external data required for the magnetic distance model checks."""
import unittest
import numpy as np
from stride_field.signature import profile,pick,query,HORIZON,TOP
from stride_field.merge import display,align,proposal
from stride_field.predict import estimate
from stride_field.stream import Live
from stride_field.gaps import radio_age
from stride_field.records import path


def sample(n=100):
    rng=np.random.default_rng(503)
    v=rng.uniform(.45,.9,n)*np.exp(1j*rng.normal(size=n)*.2)
    f=np.zeros(n)
    m=rng.normal(size=(n,3))*5.+[43.,-8.,32.]
    ok=np.ones(n,bool)
    return v,f,m,ok


def atlas(n=90):
    data=profile(*sample(n))
    return dict(data,z=np.arange(n)*.6+1j,mirror=np.zeros(n),weight=np.ones(n))


class Scorer:
    def predict(self,x):
        # For this synthetic same-trace fixture pick the exact field match.
        return np.exp(-x[:,-4])


class DistanceChecks(unittest.TestCase):
    def test_same_field_along_a_path_at_two_speeds(self):
        rows=[]
        for step,n in ((.5,40),(1.,20)):
            dist=step*np.arange(1,n+1)
            mag=dist[:,None]*[1.,.5,-1.]+[40.,5.,30.]
            q=profile(np.full(n,step+0j),np.zeros(n),mag,np.ones(n,bool))
            rows.append(q['emb'][-1])
        np.testing.assert_allclose(*rows,atol=1.e-6)

    def test_past_only(self):
        v,f,m,ok=sample()
        f[18:31]=1
        v[50:64]=0.
        ok[75]=False
        all_rows=profile(v,f,m,ok)
        for n in (1,16,25,32,64,65,80,85,100):
            cut=slice(max(n-HORIZON,0),n)
            prefix=profile(v[cut],f[cut],m[cut],ok[cut])
            for key,x in all_rows.items():
                np.testing.assert_allclose(x[n-1],prefix[key][-1],rtol=0.,atol=1.e-6)

    def test_stationary_and_empty_measurements(self):
        v,f,m,ok=sample()
        self.assertFalse(profile(v*0,f,m,ok)['ready'].any())
        ok[:]=False
        m[:]=np.nan
        q=profile(v,f,m,ok)
        _,use,features=query(q,atlas())
        self.assertFalse(use.any())
        self.assertTrue(np.isfinite(features).all())

    def test_level_reset_and_unknown_floor(self):
        v,f,m,ok=sample()
        f[30:]=1
        q=profile(v,f,m,ok)
        self.assertFalse(q['ready'][30:35].any())
        _,use,_=query(q,atlas())
        self.assertFalse(use[30:].any())
        self.assertTrue(use[:30].any())

    def test_short_reference_mask(self):
        q=profile(*sample())
        _,use,x=query(q,pick(atlas(),slice(-3,None)))
        self.assertLessEqual(use.sum(1).max(),3)
        self.assertLessEqual(x[:,:,5].max(),3)

    def test_no_fix_after_change_or_during_sensor_loss(self):
        n=52
        z=np.full((n,TOP),4.+2j)
        scores=np.ones(z.shape)
        f=np.zeros(n)
        f[20:]=1.
        scores[28:]=0.
        e=align(dict(z=z,level=f,route=scores,session=scores,v=np.zeros(n,complex)),'combined')
        self.assertTrue(e['ok'][17])
        self.assertFalse(e['ok'][20:24].any())
        self.assertFalse(e['ok'][32:].any())
        w=dict(screen=np.zeros((n,3)),level=f,goal=z[:,0],take=np.zeros(n,bool))
        self.assertFalse(proposal(w,e)[20:].any())

    def test_holds_last_scan_until_next_callback(self):
        fix=np.full((81,4),np.nan)
        fix[2,3]=0.
        fix[71,3]=.5
        np.testing.assert_array_equal(radio_age(fix)[[1,2,12,13,32,33,62,63,71]],[0,1,1,2,2,3,3,4,1])

    def test_no_test_data(self):
        with self.assertRaises(ValueError):
            path(('2020','test',0))

    def test_online_action(self):
        v,f,m,ok=sample()
        bank=atlas(len(v))
        models={'route':Scorer(),'session':Scorer()}
        raw=estimate(profile(v,f,m,ok),bank,models)
        e=align(dict(**raw,v=v,level=f),'combined')
        s=np.c_[np.arange(len(v))*.6,np.full(len(v),-3.),f]
        w=dict(screen=s,level=f,goal=s[:,0]+1j*s[:,1],take=np.zeros(len(v),bool),active=v)
        full=display(w,e)
        self.assertTrue(np.max(abs(full[:,1]-s[:,1]))>.5)
        live=Live(bank,models)
        by_step=np.array([live.step(*a) for a in zip(v,f,m,ok,s,v,f,w['take'],w['goal'])])
        np.testing.assert_allclose(full,by_step,atol=1.e-5)
        self.assertEqual(len(live.hist),HORIZON)

    def test_cached_floor_matches_batch_with_different_maps(self):
        v,f,m,ok=sample()
        f[16:50]=1.
        f[70:]=2.
        q=profile(v,f,m,ok)
        bank=atlas(110)
        bank['floor'][14:19]=1.
        models={'route':Scorer(),'session':Scorer()}
        live=Live(bank,models,'combined')
        batch=estimate(q,bank,models)
        for i in range(len(f)):
            actual=live.current(pick(q,slice(i,i+1)))
            for key in ('route','session'):
                np.testing.assert_allclose(actual[key][0],batch[key][i],atol=1.e-7)
            if actual['route'].any():
                np.testing.assert_allclose(actual['z'][0],batch['z'][i])

    def test_only_short_history_never_forces_a_correction(self):
        w=dict(screen=np.array([[1.,2.,0.]]),goal=np.array([1.+2j]),
               level=np.array([0.]),active=np.array([.1j]),take=np.array([False]))
        scores=np.ones((1,TOP))
        data=dict(route=scores,session=scores,z=scores*6j,level=w['level'],v=w['active'])
        for arm in ('combined','route','session'):
            estimate_one=align(data,arm)
            self.assertFalse(estimate_one['ok'].any())
            np.testing.assert_array_equal(display(w,estimate_one),w['screen'])


if __name__=='__main__':
    unittest.main()
