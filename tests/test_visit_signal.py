import unittest
import numpy as np
from visit_signal import display,pool,predict
from magnetic_visits import locate,motion,smooth


def trial(n=60):
    ix=np.arange(n)
    v=np.full(n,.55+.15j)
    u=v.cumsum()
    t=ix*.5+.5
    s=np.c_[u.real,u.imag,np.zeros(n)]
    pkt=dict(t=t,mag=np.c_[40+np.sin(ix),-10.+ix*.01,30.-ix*.02],valid=np.ones(n,bool),
          time=np.arange(1,n//2),kind=np.zeros(n//2-1,int),source=np.zeros(n//2-1,int),
          db=np.full(n//2-1,-56.),age=np.zeros(n//2-1))
    j=np.arange(10,n,12)
    y=np.c_[np.r_[0,t[j]],np.zeros((len(j)+1,3))]
    return dict(pkt,v=v,f=s[:,2],z=np.r_[0j,u[j]],mark=y),s


class Fixed:
    def predict(self,x):
        return np.full(len(x),.9)


def models():
    return {k:dict(single=Fixed(),multi=Fixed()) for k in ('motion','joint')}


class Visits(unittest.TestCase):
    def test_groups(self):
        row,s=trial()
        keys,banks=pool.survey([row,row],[0,1])
        b,z,start,n,ix=banks[0.]
        self.assertTrue((n==2).all())
        x=pool.marker(row,keys)
        loc,values,width=pool.columns(x,banks[0.],True)
        self.assertEqual(width,47)
        self.assertEqual(values.shape[-1],206)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(all(len(set(r))==len(z) for r in loc))

    def test_remove_wireless(self):
        row,s=trial()
        keys,banks=pool.survey([row,row],[0,1])
        def evaluate(m):
            return predict.run(row,row['v'],s[:,2],m,keys,banks,models())
        self.assertTrue(evaluate('full')['radio'].any())
        before=evaluate('none')
        self.assertFalse(before['radio'].any())
        row['db'][:]=-3.
        for k,v in evaluate('none').items():
            np.testing.assert_array_equal(v,before[k])

    def test_motion_only(self):
        row,s=trial()
        atlas=locate.survey([row])
        self.assertFalse(any(len(k) for k in atlas[0]))
        def run():
            return locate.positions(row,row['v'],row['f'],atlas,models())
        w=run()
        self.assertGreater(w['valid'].sum(),0)
        row['valid'][:]=False
        self.assertFalse(run()['valid'].any())

    def test_replay_unknown_floor(self):
        row,s=trial()
        atlas=locate.survey([row])
        w=locate.positions(row,row['v'],row['f']+1,atlas,models())
        self.assertFalse(w['valid'].any())

    def test_no_future(self):
        row,s=trial()
        keys,banks=pool.survey([row,row],[0,1])
        def evaluate():
            return predict.run(row,row['v'],s[:,2],'full',keys,banks,models())
        full=evaluate()
        row['db'][row['time']>row['t'][20]]=-100.
        row['mag'][21:]=0.
        row['v'][21:]=-.6j
        for k,v in evaluate().items():
            np.testing.assert_array_equal(v[:21],full[k][:21])

    def test_consensus(self):
        a=dict(z=np.array([[0j],[5j],[1j]]),score=np.ones((3,1)),valid=np.ones((3,1),bool))
        b=dict(a,z=np.zeros((3,1),complex),score=np.array([[1.],[1.],[0.]]))
        x=display.agree(a,b,3)
        np.testing.assert_array_equal(x['valid'][:,0],[True,False,False])

    def test_missing_and_out_of_order(self):
        row,s=trial()
        result=locate.signal(row['t'],np.empty((0,4)),np.empty((0,5)))
        self.assertFalse(result['valid'].any())
        with self.assertRaises(ValueError):
            locate.signal(row['t'],np.empty((0,4)),np.empty((0,4)))
        with self.assertRaises(ValueError):
            locate.signal(row['t'],np.array([[1,0,0,0],[0,0,0,0]]),np.empty((0,5)))


class Follow(unittest.TestCase):
    def test_static_and_step(self):
        row,s=trial()
        v=row['v']
        z=v.cumsum()+6j
        a=dict(z=z[:,None],valid=np.ones((len(v),1),bool),single=np.ones((len(v),1)),multi=np.ones((len(v),1)))
        for fn in (locate.compare,smooth.compare):
            y=fn(s,v,a)
            self.assertGreater(abs(y[next(k for k in y if k!='baseline')]-s).max(),1.)
            n=22
            short=fn(s[:n],v[:n],{k:x[:n] for k,x in a.items()})
            for k,x in y.items():
                np.testing.assert_array_equal(x[:n],short[k])
                self.assertLessEqual(np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1).max(),1.50001)
        a['valid'][:]=False
        for fn in (locate.compare,smooth.compare):
            for x in fn(s,v,a).values():
                np.testing.assert_allclose(x,s,atol=1.e-7)

    def test_floor_change(self):
        row,s=trial()
        v=row['v']
        s[10:,2]=1
        a=dict(z=(v.cumsum()+2j)[:,None],valid=np.ones((len(v),1),bool),score=np.ones((len(v),1)))
        _,_,hits=locate.support(s,v,a)
        np.testing.assert_array_equal(hits[9:13],[5,1,1,2])

    def test_motion_clock(self):
        row,s=trial()
        s[20:,2]=2
        x=motion.filter_view(s,row['v'],.4)
        np.testing.assert_allclose(x,s,atol=1.e-7)

    def test_restrict_added_correction(self):
        row,s=trial()
        adj=s.copy()
        alt=s.copy()
        alt[19:34,0]+=9.
        np.testing.assert_allclose(motion.offset(s,adj),s)
        whole=motion.offset(s,alt)
        np.testing.assert_array_equal(whole[:24],motion.offset(s[:24],alt[:24]))
        self.assertGreater(abs(whole-s).max(),1.)
        self.assertLessEqual(np.linalg.norm(np.diff(whole[:,:2],axis=0),axis=1).max(),1.50001)

    def test_cross_packet_drop_at_level(self):
        row,s=trial()
        keys,banks=pool.survey([row,row],[0,1])
        # A scan on the former level must not carry into the next one.
        row['time']=np.full(len(row['time']),.6)
        row['f'][3:]=1
        a=pool.encode(row,row['v'],row['f'],np.arange(len(s)),keys,'full')
        self.assertTrue(a['wifi'][1].any())
        self.assertFalse(a['wifi'][3:].any())

    def test_gnss_cutoff(self):
        from magnetic_visits.strata import recent
        stamp=np.array([1.,2.,7.,7.01,8.,9.,10.])
        gps=np.array([[2.,0.,0.,50.],[3.,0.,0.,51.],[7.,0.,0.,0.],[10.,0.,0.,5.]])
        np.testing.assert_array_equal(recent(stamp,gps,5.),[False,True,True,False,False,False,True])
        self.assertFalse(recent(stamp,gps[:0],5.).any())

    def test_aggregates(self):
        import contextlib,io
        from magnetic_visits import verify
        with contextlib.redirect_stdout(io.StringIO()):
            verify.main()

    def test_reject_test(self):
        with self.assertRaises(ValueError):
            predict.path(('2018','test',0),'full')


if __name__=='__main__':
    unittest.main()
