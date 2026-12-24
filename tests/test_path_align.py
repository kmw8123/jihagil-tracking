"""Streaming checks for magnetic alignment and correction selection."""
import unittest
import numpy as np
from path_align import aligned as a,model as m,coverage
from magnetic_path.fit import motion


def walk(n=57):
    t=np.arange(n)*.5
    z=.5*np.arange(n)+.1j
    base=np.column_stack((z.real,z.imag,t*0))
    mag=np.column_stack((42.+6.*np.sin(t/2.),-36.+3.*np.cos(t/2.),21.+np.sin(t)))
    return dict(t=t,v=np.full(n,.5+0j),base=base,mag=mag,valid=np.ones(n,bool),
                z=np.array([z[0]-.5,z[-1]]),mark=np.array([[-.5,-.5,.1,0],[t[-1],t[-1],.1,0]]),
                f=np.zeros(n))


def replay(atlas,w):
    return a.replay(atlas,*(w[k] for k in ('t','v','base','mag','valid')))


def prepare(w,p,info):
    n=len(p)
    g=np.full(((n+1)//2,8),np.nan+0j)
    grid_q=np.zeros(g.shape)
    g[:,0]=m.coord(w['base'][::2])+5j
    grid_q[:,0]=.9
    return [w['t'],w['v'],w['base'],p,info,np.zeros((n,2),bool),w['base'].copy(),g,grid_q]


class Release(unittest.TestCase):
    def test_stopped_rejection(self):
        from path_align.release import release
        v=np.r_[0j,np.ones(5,dtype=complex),np.zeros(5,dtype=complex)]
        z=v.cumsum()
        base=np.column_stack((z.real,z.imag,z.imag))
        d=dict(z=z,base=base,begin=np.zeros(len(z),int))
        hold=np.arange(len(z))<6
        results={k:release(d,v,z+8j,hold,k) for k in ('reset','fixed','half')}
        for path in results.values():
            motion(base,path)
            self.assertGreater(path[5,1],1.5)
        self.assertAlmostEqual(results['reset'][6,1],.25)
        self.assertAlmostEqual(results['reset'][7,1],0.)
        self.assertAlmostEqual(results['fixed'][6,1],1.4)
        self.assertAlmostEqual(results['fixed'][-1,1],0.)
        self.assertAlmostEqual(results['half'][-1,1],1.75)

    def test_outcome_reasons(self):
        from path_align.decision import classify
        p=np.array([9.,7.,1.,1.,1.,8.,7.])
        z=np.array([8.,8.,8.,8.,8.,8.,4.7])
        base=np.column_stack((z,z*0,z*0))
        d=dict(screen=np.array([6.,6.,6.,6.,6.,2.,6.]),z=z,base=base,
               points=np.c_[p,[11.,3.,6.,8.,8.,9.,5.]],pick=p,
               allowed=np.array([1,1,0,1,1,1,0],bool),use=np.array([1,1,0,0,1,1,0],bool),
               instant=np.array([9.,7.,8.,8.,1.,8.,4.7]))
        info=classify(d,np.arange(7),z*0,z*0)
        for k in ('absent','wrong_selection','score_rejected','not_confirmed','limited','recovered',
                  'lost','lost_on_release','near_boundary'):
            self.assertEqual(info[k],1,k)


class Clocks(unittest.TestCase):
    def test_duplicate_row_cannot_fill_a_slot(self):
        t=np.array([.5,1.])
        exact=np.r_[0.,np.arange(1,18)*.02,.34,np.arange(1,19)*.02+.5]
        streams={k:exact[:,None] for k in ('ACCE','GYRO')}
        c=coverage.count(t,streams)
        self.assertEqual((c['under_rate'],c['rows_pass_only'],c['duplicate_acc']),(1,1,1))

    def test_right_edge_counted_once(self):
        t=np.array([.5,1.])
        x=np.linspace(0.,1.,37)[:,None]
        c=coverage.count(t,dict(ACCE=x,GYRO=x))
        self.assertEqual((c['ticks'],c['under_rate'],c['duplicate_gyro']),(2,0,0))

    def test_nonmonotonic_sensor_clock(self):
        t=np.array([.5])
        x=np.array([[.4],[.1]])
        with self.assertRaises(ValueError):
            coverage.count(t,dict(ACCE=x,GYRO=x))


class Alignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas=a.Atlas(a.routes(walk()))

    def test_no_reverse_or_gap_teleport(self):
        w=walk()
        w['valid'][24:27]=False
        chains=a.routes(w)
        self.assertEqual(len(chains),4)
        for r in chains:
            self.assertTrue((r['z'].real<12.).all() or (r['z'].real>13.).all())
            self.assertTrue(np.all(np.diff(r['remaining'])==-1))
            self.assertEqual(r['remaining'][-1],0)
            diff=np.diff(r['z'].real)
            self.assertTrue(np.all(diff<0) if r['backward'][0] else np.all(diff>0))

    def test_persistent_matches(self):
        w=walk()
        p,info=replay(self.atlas,w)
        self.assertGreater(info[:,1,2].max(),10.)
        self.assertTrue(np.isfinite(p).all())
        self.assertLess(np.median(abs(p[:,1]-m.coord(w['base']))),1.5)
        self.assertTrue((info[:,0,2]==0.).all())

    def test_missing_resets(self):
        w=walk()
        w['valid'][23]=False
        w['base'][40:43]=np.nan
        w['t'][48:]+=5.
        p,info=replay(self.atlas,w)
        self.assertFalse(np.isfinite(p[[23,40,41,42]]).any())
        self.assertTrue((info[[24,43,48],1,2]==0.).all())

    def test_no_matching_floor(self):
        w=walk()
        w['base'][:,2]=-2
        p,info=replay(self.atlas,w)
        self.assertFalse(np.isfinite(p).any())
        self.assertEqual(info.sum(),0.)

    def test_suffix_independence(self):
        w=walk()
        p,info=replay(self.atlas,w)
        w['v'][29:]*=-1.
        w['mag'][29:]*=10.
        w['valid'][35:]=False
        q,j=replay(self.atlas,w)
        np.testing.assert_array_equal(p[:29],q[:29])
        np.testing.assert_array_equal(info[:29],j[:29])

    def test_grid_rejected_across_floor_change(self):
        w=walk()
        w['base'][23:,2]=1.
        args=prepare(w,*replay(self.atlas,w))
        args[6][36,2]=0.
        d=m.features(*args)
        self.assertFalse(np.isfinite(d['points'][[23,36,37],3:]).any())
        self.assertTrue(np.isfinite(d['points'][[22,24,38],3]).all())

    def test_features_robust_when_magnetic_match_is_missing(self):
        w=walk()
        w['valid'][21:26]=False
        args=prepare(w,*replay(self.atlas,w))
        d=m.features(*args)
        self.assertTrue(np.isfinite(d['x']).all())
        self.assertTrue((d['row']==21).any())
        self.assertFalse(np.isfinite(d['points'][21,:3]).any())

    def test_instant_control_uses_no_beam(self):
        w=walk()
        w['base'][:,1]+=3.
        args=prepare(w,*replay(self.atlas,w))
        d=m.features(*args)
        args[3][:,1:]+=9j
        args[4][:,1:]+=1.
        other=m.features(*args)
        def seed(data):
            return data['x'][data['col']==0]
        self.assertGreater(len(seed(d)),0)
        np.testing.assert_array_equal(seed(d),seed(other))

    def test_speed_and_confirmation(self):
        w=walk()
        args=prepare(w,*replay(self.atlas,w))
        d=m.features(*args)
        n=len(w['v'])
        pos=m.coord(d['base'])+10j
        choice=(pos,np.ones(n),np.ones(n))
        out,count=m.display(d,w['v'],choice,.05)
        self.assertEqual(count,n-1)
        np.testing.assert_array_equal(out[0],w['base'][0])
        motion(w['base'],out)
        hold,count=m.display(d,w['v'],choice,m.HOLD)
        np.testing.assert_array_equal(hold,w['base'])
        self.assertEqual(count,0)
        pos[::2]+=10j
        out,count=m.display(d,w['v'],choice,.05)
        self.assertEqual(count,0)

    def test_label_alignment(self):
        w=walk()
        args=prepare(w,*replay(self.atlas,w))
        d=m.features(*args)
        y=w['mark'][1:].copy()
        (x,g,weights),n=m.labels(d,w['t'],y,w['z'][1:])
        self.assertEqual(n,1)
        self.assertTrue((g<0).any())
        self.assertAlmostEqual(weights.sum(),2.35)
        self.assertEqual(x.shape[1],m.WIDTH)
        y[:,3]=2.
        (_,g,_),n=m.labels(d,w['t'],y,w['z'][1:])
        self.assertEqual((n,len(g)),(0,0))
