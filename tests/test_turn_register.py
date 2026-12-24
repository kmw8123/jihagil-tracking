import unittest
import numpy as np
from turn_register import estimate as est,model,verify


class Turns(unittest.TestCase):
    def test_summary(self):
        self.assertEqual(verify.verify()['delay']['previous'],(382,493))

    def test_pieces(self):
        z=np.array([1,1,2,30,31,4,40],complex)
        f=np.array([0,0,0,1,1,2,0])
        segments=list(model.pieces(z,f))
        self.assertEqual(len(segments),2)
        np.testing.assert_array_equal(segments[0][1],[1,2])
        np.testing.assert_array_equal(segments[1][1],[30,31])

    def test_absolute_rotation(self):
        v=np.r_[np.full(25,.55),np.full(25,.65j)]
        def apply(v,z,shift):
            b=np.c_[z.real,z.imag,np.zeros(len(v))]
            maps={0:model.Map([z,z[::-1]])}
            delta=shift*(2+3j)
            b[:,0]+=delta.real
            b[:,1]+=delta.imag
            p=model.replay(dict(v=v,base=b,gyro=True),np.r_[1.,np.zeros(7)],maps)
            return p['shape'][:,0]+1j*p['shape'][:,1]
        z=v.cumsum()
        t=14+28j
        y=apply(v,z,1.)
        np.testing.assert_allclose(apply(v*1j,z*1j+t,1j),y*1j+t,rtol=0,atol=1e-6)
        self.assertLess(abs(y[-1]-z[-1]),2.)

    def test_reset(self):
        v=np.ones(50,complex)
        b=np.c_[v.cumsum().real,np.zeros((50,2))]
        b[14:,2]=1
        b[30]=np.nan
        ok,_,_=model.history(v,b,abs(v))
        self.assertTrue(ok[13,0])
        self.assertFalse(ok[14].any() or ok[15].any() or ok[30].any() or ok[31].any())
        self.assertTrue(ok[16,0] and ok[33,0])

    def test_window_is_causal(self):
        v=np.r_[np.full(10,.5),np.full(4,.1j)]
        x,a=est.window(v,True,np.array([2,9]),np.array([10,10]))
        v[0]=300j
        v[10:]=200
        new,r=est.window(v,True,np.array([2,9]),np.array([10,10]))
        np.testing.assert_allclose(x,new,atol=1e-8)
        np.testing.assert_allclose(r,a)

    def test_input_guard(self):
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            model.replay(dict(v=[],base=[],gyro=True,mark=[]),np.ones(8),{})

    def test_closure_and_prefix(self):
        from turn_register import chain
        m=chain.Lattice([np.array([0,18,18+18j]),np.array([35j,40j])])
        cuts=np.flatnonzero(np.diff(m.part))+1
        self.assertFalse(m.valid[cuts,1:].any())
        self.assertTrue(m.valid[cuts,0].all())
        v=np.r_[np.full(36,.5),np.full(36,.5j)]
        h=v.cumsum()+1j
        a,y=chain.align(m,h,v,True)
        self.assertEqual(np.max(abs(a[:10])),0.)
        self.assertGreater(max(y),0.)
        first,c=chain.align(m,h[:46],v[:46],True)
        np.testing.assert_allclose(a[:46],first)
        np.testing.assert_allclose(y[:46],c)

    def test_visibility_and_motion(self):
        from turn_register import transfer
        v=np.full(80,.5+0j)
        z=v.cumsum()
        b=np.c_[z.real,z.imag,np.zeros(len(z))]
        b[38:,2]=1.
        atlas={0.:model.Map([z])}
        w=transfer.reliability(v,b,atlas)
        self.assertTrue(w[30]==1. and not w[38:].any())
        for fit in (True,False):
            offset=transfer.registration(v,b,False,fit)
            np.testing.assert_allclose(offset,0.,atol=1e-8)
            offset2=transfer.registration(v,b[:len(b)].copy(),True,fit)
            np.testing.assert_allclose(offset,offset2,atol=1e-8)

    def test_radio_floor_and_gaps(self):
        from turn_register import joint
        b=np.zeros((35,3))
        b[18]=np.nan
        q=b.copy()
        q[12:16,2]=1.
        shape=b.copy()
        shape[2:,0]+=14.
        paths=joint.run(b,shape,shape,q)
        for a in paths.values():
            np.testing.assert_array_equal(a[:,2],q[:,2])
            np.testing.assert_array_equal(np.isfinite(a),np.isfinite(b))
            self.assertTrue(np.nanmax(abs(np.diff(a[:,0])))<=1.50001)
        self.assertTrue(np.all(paths['residual'][12:16,0]>=0.))

    def test_extrapolation_no_future_and_no_vertical_leak(self):
        from turn_register import pace,delay
        v=np.full(110,.52+0j)
        z=v.cumsum()
        b=np.c_[z.real,z.imag,np.zeros(len(z))]
        b[65:,2]=1.
        b[90]=np.nan
        for fn in (delay.run,pace.run):
            paths=fn(b,v)
            for k,r in fn(b[:40],v[:40]).items():
                np.testing.assert_allclose(paths[k][:40],r,atol=1e-8)
                np.testing.assert_array_equal(paths[k][:,2],b[:,2])
                self.assertTrue(np.isnan(paths[k][90]).all())
        shifts=pace.offsets(b,v)
        self.assertGreater(shifts['paced'][60].real,.5)
        self.assertTrue((abs(shifts['paced'][65:77])==0.).all())
        self.assertTrue((abs(shifts['paced'][91:103])==0.).all())
        with self.assertRaises((AssertionError,RuntimeError,ValueError)):
            pace.run(b,v[1:])

    def test_stationary_and_conflicting_evidence(self):
        from turn_register import pace
        b=np.zeros((30,3))
        v=np.ones(30,complex)
        self.assertEqual(np.max(abs(pace.offsets(b,v)['paced'])),0.)
        b[:,0]=np.arange(30)*.5
        self.assertEqual(np.max(abs(pace.offsets(b,v*0.)['paced'])),0.)
        self.assertEqual(np.max(abs(pace.offsets(b,(-1.)**np.arange(30)*v)['paced'])),0.)

    def test_chord_diagnostics(self):
        from turn_register import attribution
        from tracking.filter import xy
        t=np.arange(.5,15.1,.5)
        ref=np.array([[0.,0.,0.,1.],[5.,0.,.0001,1.],[10.,0.,.0002,1.]])
        x,y=xy(ref,np.zeros(2))[1]
        b=np.zeros((len(t),3))
        b[:,2]=1.
        b[10:15,:2]=[x,y]
        b[19,:2]=[3*x,3*y]
        d=attribution.partitions(t,b,ref,np.zeros(2),True)['all']
        self.assertEqual((d['along_ahead'],d['along_behind'],d['xy']),(1,1,2))
        self.assertEqual(d['visited_after'],1)

    def test_clock(self):
        from turn_register import clock
        t=np.arange(160)
        v=np.exp(.12j*t)*(.5+.22*np.sin(t*.73))
        z=np.r_[np.zeros(4,complex),v[:-4]].cumsum()
        b=np.c_[z.real,z.imag,np.zeros(len(t))]
        w=clock.coefficients(v,b)
        self.assertGreater(w[-1],.3)
        np.testing.assert_allclose(clock.coefficients(v[:88],b[:88]),w[:88],atol=1e-7)
        real=v.cumsum()
        b[:,0]=real.real
        b[:,1]=real.imag
        self.assertLess(clock.coefficients(v,b)[-1],.01)
        b[130:,2]=1.
        self.assertEqual(np.max(clock.coefficients(v,b)[130:150]),0.)

    def test_no_atlas_or_stationary(self):
        b=np.zeros((16,3))
        b[8]=np.nan
        p=dict(v=np.zeros(16,complex),gyro=False,base=b)
        maps={0:model.Map([np.arange(12,dtype=complex)])}
        for atlas in (maps,{}):
            for out in model.replay(p,np.zeros(8),atlas).values():
                np.testing.assert_array_equal(out,b)


if __name__=='__main__':
    unittest.main()
