"""Synthetic invariants and read-only frozen aggregate checks."""
import unittest,json
import numpy as np
from .model import correct

class History(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(0.,30.,.5)
        self.path=np.c_[self.t,self.t*0,np.zeros(len(self.t))]
        self.votes=(np.array([1.,3.,5.,6.5]),np.eye(4),np.array([
            [7.,0.,0.],[9.,0.,0.],[11.,0.,0.],[-4.,0.,1.]]))

    def test_no_lookahead(self):
        all_rows=correct(self.path,self.t,self.votes)
        for n in (1,2,6,11,12,15,20):
            np.testing.assert_allclose(all_rows[:n],correct(self.path[:n],self.t[:n],self.votes))
        np.testing.assert_array_equal(self.path[:2],all_rows[:2])
        self.assertGreater(all_rows[12,0],self.path[12,0]+4)
        self.assertLessEqual(abs(np.diff(all_rows[:,0]-self.t)).max(),1.00001)

    def test_no_signal_and_floors(self):
        x=self.path.copy()
        x[:,2]=-2
        np.testing.assert_array_equal(correct(x,self.t,self.votes),x)
        t,p,c=self.votes
        np.testing.assert_array_equal(correct(self.path,self.t,(t[:0],p[:0],c)),self.path)
        x[9:,2]=1
        y=correct(x,self.t,self.votes)
        np.testing.assert_array_equal(y[:,2],x[:,2])
        np.testing.assert_array_equal(y[:13],x[:13])

    def test_reset_on_missing_or_jump(self):
        for delta in (np.nan,20.):
            x=self.path.copy()
            x[14,0]+=delta
            y=correct(x,self.t,self.votes)
            np.testing.assert_equal(x[14:],y[14:])

    def test_time_order_and_duplicate(self):
        t,p,c=self.votes
        with self.assertRaises(ValueError):correct(self.path,self.t,(t*0,p,c))
        with self.assertRaises(ValueError):correct(self.path,self.t[::-1],self.votes)
        with self.assertRaises(ValueError):correct(self.path,self.t,(t,p[:-1],c))

    def test_freeze_and_counts(self):
        from .run import HERE,freeze
        self.assertEqual(json.loads((HERE/'lock.json').read_text()),freeze())
        report=json.loads((HERE/'validation.json').read_text())
        m=report['methods']
        self.assertEqual(sum(report['route_sizes'].values()),24)
        for k,v in m.items():
            self.assertEqual(v['all']['references'],288)
            for fld in ('pass5','pass3','floor_count','references','missing'):
                self.assertEqual(v['all'][fld],sum(s[fld] for f,s in v.items() if f.startswith('route_')))
            if k!='sensor':self.assertEqual(v['all']['floor_count'],m['previous']['all']['floor_count'])
        self.assertEqual(m['history']['all']['pass5']-m['previous']['all']['pass5'],
                         report['delta']['joint_gain']-report['delta']['joint_loss'])

    def test_continuity_bound_and_release(self):
        from .continuity import limited
        p=self.path.copy()
        p[15:,0]+=19
        p[20:,2]=1
        for ref in (None,self.path):
            actual=limited(self.t,p,reference=ref)
            np.testing.assert_array_equal(actual[:,2],p[:,2])
            self.assertLessEqual(np.linalg.norm(np.diff(actual[:,:2],axis=0),axis=1).max(),1.500001)
            self.assertAlmostEqual(actual[-1,0],p[-1,0])
            prefix=limited(self.t[:17],p[:17],reference=None if ref is None else ref[:17])
            np.testing.assert_array_equal(prefix,actual[:17])
        p[14,0]=np.nan
        np.testing.assert_equal(limited(self.t,p),p)
        p[14,0]=self.path[14,0]
        t=self.t.copy()
        t[15:]+=5.
        np.testing.assert_equal(limited(t,p),p)
        with self.assertRaises(ValueError):limited(t[::-1],p)

    def test_missing_reference_does_not_produce_invalid_output(self):
        from .continuity import limited
        x=self.path.copy()
        x[7:10,:]=np.nan
        np.testing.assert_allclose(limited(self.t,self.path,reference=x),self.path)

    def test_relocate_only_two_consistent_votes(self):
        from .relocate import relocate
        t=np.arange(0,28,.5)
        src=np.tile([60.,0.,0.],(len(t),1))
        g=dict(xyz=np.array([[0.,0.,0.],[60.,0.,4.]]),levels=np.arange(2),height=4.)
        c=np.array([[2.,0.,0.],[13.,0.,0.],[3.,0.,1.]])
        times=np.array([3.,6.])
        for evidence,expected in [([0,0],1),([0,1],0),([2,2],0)]:
            support=times,np.eye(3)[evidence],c
            path,n=relocate(t,src,src,g,support)
            self.assertEqual(n,expected)
            np.testing.assert_array_equal(path[:12],src[:12])
            np.testing.assert_array_equal(path[-2:],src[-2:])
            np.testing.assert_array_equal(path[:,2],src[:,2])
            if expected:self.assertEqual(path[12,0],2.)
            np.testing.assert_array_equal(path[:15],relocate(t[:15],src[:15],src[:15],g,support)[0])

    def test_relocate_keeps_map_supported_positions(self):
        from .relocate import relocate
        g=dict(xyz=np.array([[0.,0.,0.]]),levels=np.arange(1),height=4.)
        src=self.path*0.
        p,n=relocate(self.t,src,src,g,self.votes)
        self.assertEqual(n,0)
        np.testing.assert_array_equal(p,src)

    def test_followup_frozen(self):
        from .run import HERE,ROOT,checksum
        for name in ('loss','continuity','combined'):
            index=json.loads((HERE/('lock_'+name+'.json')).read_text())
            for f,digest in index.items():self.assertEqual(checksum(ROOT/f),digest)
        for name in ('continuity','recovery','combined'):
            m=json.loads((HERE/(name+'.json')).read_text())
            for key,r in m.items():
                self.assertEqual(r['all']['floor_count'],m['previous']['all']['floor_count'])
                self.assertEqual(r['all']['references'],288)
                if key=='previous':continue
                self.assertEqual(r['all']['pass5']-m['previous']['all']['pass5'],
                                 r['delta']['joint_gain']-r['delta']['joint_loss'])
