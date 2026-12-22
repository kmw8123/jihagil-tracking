"""No external signal or map data required."""
import unittest
import numpy as np
from track_pool import pool,live,follow,score,passages
from track_pool.crossfit import path
from track_pool.train import scenarios


def fake(n=64):
    f=np.zeros(n)
    v=np.full(n,.55+.10j)
    origin=np.cumsum(v)+4j
    s=np.c_[origin.real,origin.imag-7.,f]
    raw=np.full((n,4),np.nan)
    raw[::4]=np.c_[f[::4],origin[::4].real,origin[::4].imag,np.full(len(f[::4]),.90)]
    w=dict(active=v,screen=s,level=f.copy(),take=np.zeros(n,bool),fix=raw)
    z=np.tile(origin[:,None],(1,16))
    m=dict(level=f.copy(),z=z,route=np.full(z.shape,.83))
    return w,m


class Constant:
    def predict(self,x):
        # live test deliberately produces a decisive advantage over the old screen
        return np.where(x[:,4]>0.3,.90,0.)


def models():
    return {k+'_'+h:Constant() for k in ('route','session') for h in ('short','long')}


def run(w,m,short=False):
    d=score.initialize(w,m,m)
    anchors=w['screen'][:,0]+1j*w['screen'][:,1]
    return score.select(score.score(d,anchors[:,None],models(),short),0)


class Evidence(unittest.TestCase):
    def test_folds_and_arms_are_guarded(self):
        with self.assertRaises(ValueError):
            path('2025',-1,'route')
        with self.assertRaises(ValueError):
            path('2022',5,'test')
        with self.assertRaises(ValueError):
            score.file(('2022','test',0),'fast',False)

    def test_two_retrievers_cannot_multiply_one_observation(self):
        w,a=fake()
        empty=dict(a,route=a['route']*0.)
        d=score.initialize(w,a,a)
        r=score.initialize(w,a,empty)
        np.testing.assert_array_equal(d['weight'],r['weight'])
        self.assertTrue((d['weight'][:,1:]==0.).all())
        self.assertTrue((d['weight'][:,0]==.83).all())

    def test_checks_radio_callback_and_zero_masks(self):
        w,m=fake(31)
        w['fix'][29]=[0.,100.,4.,0.]
        w['fix'][27]=[1.,0.,0.,1.]
        d=score.initialize(w,m,m)
        self.assertEqual(d['q'][29],0.)
        self.assertEqual(d['q'][27],0.)
        h=pool.history(d,np.array([30]))
        self.assertEqual(np.count_nonzero(h['w'][0,:,pool.MAG:]),6)

    def test_seed_does_not_depend_on_later_confirmation(self):
        w,m=fake(40)
        def compute():
            h=pool.history(score.initialize(w,m,m),np.array([39]))
            z,g,k=pool.early(h)
            return z,g,k,pool.evidence(h,z,g)
        z,g,k,x=compute()
        m['z'][-8:]+=35.
        w['fix'][-8:]=np.nan
        z2,g2,k2,y=compute()
        for a,b in zip((z,g,k),(z2,g2,k2)):
            np.testing.assert_allclose(a,b)
        self.assertGreater(x[2][0,0],0)
        self.assertEqual(y[2][0,0],0)

    def test_outside_window_and_future_are_ignored(self):
        w,m=fake()
        p=run(w,m)
        m['z'][:14]+=27j
        m['z'][39:]+=33j
        w['fix'][:14]=np.nan
        w['fix'][39:]=np.nan
        q=run(w,m)
        for k in p:
            np.testing.assert_allclose(p[k][38],q[k][38],atol=1.e-6)

    def test_no_history_across_floor_or_invalid_state(self):
        for cause in ('take','floor','screen','level'):
            w,m=fake()
            if cause=='take':
                w['take'][28]=True
            elif cause=='floor':
                w['screen'][28,2]=w['level'][28]=m['level'][28]=2.
            elif cause=='screen':
                w['screen'][28,0]=np.nan
            else:
                w['level'][28]=np.nan
            result=run(w,m)
            self.assertTrue(result['ok'][27,0])
            self.assertFalse(result['ok'][29:37].any())
            self.assertTrue(result['ok'][42,0])

    def test_only_the_chosen_hypothesis_has_support(self):
        w,m=fake()
        w['fix'][:]=np.nan
        m['z'][:,9:]+=22.
        m['route'][:,9:]=.62
        m['z'][-8:,:9]+=6j
        p=run(w,m)
        self.assertFalse(p['ok'][-1,0])
        self.assertTrue(p['ok'][-1,1])

    def test_additive_shift_does_not_change_the_decision(self):
        w,m=fake()
        p=run(w,m)
        delta=412.+21j
        m['z']+=delta
        w['screen'][:,:2]+=[delta.real,delta.imag]
        w['fix'][:,1:3]+=[delta.real,delta.imag]
        q=run(w,m)
        np.testing.assert_allclose(p['z'][p['ok']]+delta,q['z'][q['ok']],atol=1.e-6)
        for k in ['old','recent','route','session','ok','usable']:
            # Only real candidates and the anchor may be read by the policy.
            mask=np.c_[p['ok'],np.ones(len(p['ok']),bool)] if k not in ('ok','usable') else slice(None)
            np.testing.assert_array_equal(p[k][mask],q[k][mask])

    def test_failed_measurements_are_not_origin_evidence(self):
        w,m=fake()
        w['fix'][:]=np.nan
        m['route'][:]=0.
        m['z'][:]=np.nan
        p=run(w,m)
        self.assertFalse(p['ok'].any())
        self.assertFalse(p['route'].any())

    def test_missing_training_ticks_rejected(self):
        w,m=fake()
        ticks=np.delete(np.arange(64),50)
        a=dict(m,ticks=ticks,z=m['z'][ticks],route=m['route'][ticks])
        d=dict(t=np.arange(64)*.5,prior=w['screen'],active=w['active'],origin=np.zeros(2))
        with self.assertRaises(ValueError):
            list(scenarios(d,a,a,w['fix'],np.array([60]),np.array([True]),np.zeros((2,4)),
                           np.random.default_rng(22)))

    def test_scale_and_rotational_fit_moves_in_correct_direction(self):
        w,m=fake()
        w['fix'][:]=np.nan
        truth=np.cumsum(w['active']*(1.16+.18j))
        m['z'][:]=truth[:,None]
        z,g,k=pool.early(pool.history(score.initialize(w,m,m),np.array([63])))
        self.assertTrue(k[0,pool.K])
        self.assertGreater(g[0,pool.K].imag,0.)
        self.assertLess(abs(z[0,pool.K]-truth[-1]),abs(z[0,0]-truth[-1]))

    def test_recent_only_no_older_votes(self):
        w,m=fake()
        p=run(w,m,True)
        self.assertLessEqual(p['old'].max(),2)
        self.assertLessEqual(p['recent'].max(),2)


class Decisions(unittest.TestCase):
    def test_online_and_batch_with_buffer_reuse(self):
        w,m=fake()
        expected,d=follow.render(w,run(w,m),'pool')
        tracker=live.Live(models())
        out=[]
        for i in range(len(expected)):
            a=live.row(m,i,live.MATCH)
            s,hit,chase,_=tracker.step(live.row(w,i,live.KEYS),a,a)
            out.append(s)
            a['route'][:]=0.
            self.assertEqual(d['active'][i],chase)
        self.assertTrue(d['active'].any())
        np.testing.assert_allclose(out,expected,atol=1.e-6)
        self.assertEqual(len(tracker.cache),25)

    def test_hard_floor_boundary_and_speed(self):
        ctl=follow.Follow()
        v=[]
        for i in range(15):
            point,_,on=ctl.step((0.,0.,float(i>=7)),.50,True,True,50.+.5*i,0j)
            v.append(point)
            if i in [0,1,2,7,8,9]:
                self.assertFalse(on)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(np.asarray(v)[:,:2],axis=0),axis=1)),1.500001)

    def test_reject_one_hit_expiry_and_blocked_state(self):
        ctl=follow.Follow()
        for i in range(10):
            _,_,on=ctl.step((1.,0.,0.),.45,i!=7,i in (1,4,5,6),13.+.45*i,0j)
            if i<4 or i>=7:
                self.assertFalse(on)

    def test_conflicting_proposals_cannot_start_a_track(self):
        ctl=follow.Follow()
        for i in range(30):
            _,_,on=ctl.step((0.,0.,0.),.5,True,True,19.*(-1.)**i,0j)
            self.assertFalse(on)


class Passage(unittest.TestCase):
    def test_repeated_location_keeps_mass_in_one_mode(self):
        z=np.full((25,24),100.+20j)
        _,weight=passages.peaks(z,np.full(z.shape,1./24))
        np.testing.assert_allclose(weight[:,0],1.)
        np.testing.assert_array_equal(weight[:,1:],0.)
        with self.assertRaises(ValueError):
            passages.peaks(z,np.ones(z.shape))

    def test_disjoint_seed_and_confirmation(self):
        w,a=fake(42)
        d=score.initialize(w,a,a)
        ref=dict(z=a['z'],w=np.full_like(a['route'],1./16))
        p=run(w,a)
        def process():
            return passages.add(d,ref,(w['screen'][:,0]+1j*w['screen'][:,1])[:,None],p,models())
        u=process()
        ref['z'][-8:]+=40.
        alt=process()
        np.testing.assert_allclose(u['z'][-1],alt['z'][-1])
        self.assertTrue(u['confirmed'][-1,0])
        self.assertFalse(alt['confirmed'][-1,0])
        for mode in ('passages','check','extend'):
            selected=passages.choose(p,alt,0,mode)
            self.assertFalse(selected['ok'][-1].any())

    def test_no_passage_without_evidence_or_across_levels(self):
        w,a=fake(42)
        w['take'][34]=True
        d=score.initialize(w,a,a)
        ref=dict(z=a['z'],w=np.full_like(a['route'],1./16))
        p=run(w,a)
        u=passages.add(d,ref,(w['screen'][:,0]+1j*w['screen'][:,1])[:,None],p,models())
        self.assertFalse(u['confirmed'][-1].any())
        self.assertTrue(u['confirmed'][33].any())


if __name__=='__main__':
    unittest.main()
