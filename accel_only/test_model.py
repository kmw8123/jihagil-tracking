"""NumPy-only tests. No recordings, network or training packages needed."""
import hashlib,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from accel_only import model
import numpy as np


class TestSpeed(unittest.TestCase):
    @staticmethod
    def signal():
        t=np.arange(801)/100.
        a=np.column_stack([np.sin(7*t), .3*np.cos(3*t), model.G+2*np.sin(13*t)])
        return np.column_stack([t,a])

    def test_missing_and_stationary(self):
        q=np.array([.5,1.,1.5,2.,2.5,3.,4.,5.])
        y,v=model.speed(np.empty((0,4)),q)
        self.assertEqual(v.dtype,np.bool_)
        self.assertFalse(v.any())
        self.assertTrue((y==0).all())
        a=self.signal()
        a[:,1:]=[0.,0.,model.G]
        y,v=model.speed(a,q)
        self.assertTrue((y==0).all())
        np.testing.assert_array_equal(v,q>=1.)
        a=a[(a[:,0]<2.2)|(a[:,0]>2.5)]
        y,v=model.speed(a,q)
        np.testing.assert_array_equal(v,[False,True,True,True,False,False,False,True])

    def test_past_only_and_streaming(self):
        acc=self.signal()
        query=np.arange(.5,7.,.5)
        p,v=model.speed(acc,query)
        for k,t in enumerate(query):
            clip=acc[(acc[:,0]>=t-2.1)&(acc[:,0]<=t)]
            x,valid=model.speed(clip,[t])
            self.assertEqual(v[k],valid[0])
            self.assertAlmostEqual(p[k],x[0],places=8)
        noisy=acc.copy()
        noisy[noisy[:,0]>4.,1:]=np.nan
        t=query[query<=4.]
        np.testing.assert_allclose(model.speed(noisy,t)[0],p[:len(t)],atol=1e-9)
        self.assertFalse(model.speed(noisy,[5.])[1][0])

    def test_rotation_and_bounds(self):
        a=self.signal()
        q=np.array([3.5,1.,2.,4.])
        p,v=model.speed(a,q)
        t=a[:,0]
        x,y=a[:,1].copy(),a[:,2].copy()
        a[:,1]=x*np.cos(t)-y*np.sin(t)
        a[:,2]=x*np.sin(t)+y*np.cos(t)
        np.testing.assert_allclose(p,model.speed(a,q)[0],atol=1e-9)
        self.assertTrue(v.all() and np.all((p>=0)&(p<=4)))

    def test_wrong_units(self):
        a=self.signal()
        for g in (0.,1.,100.):
            a[:,1:]=[0.,0.,g]
            y,v=model.speed(a,[1.,2.])
            self.assertFalse(v.any())
            self.assertTrue((y==0).all())

    def test_times(self):
        a=self.signal()
        with self.assertRaises(ValueError):model.speed(a[::-1],[2.])
        with self.assertRaises(ValueError):model.speed(a[:,1:],[2.])
        self.assertEqual(model.speed(a,[])[0].size,0)
        self.assertFalse(model.speed(a,[np.nan])[1][0])
        self.assertFalse(model.speed(a,[8.2])[1][0])
        d=np.repeat(a,2,axis=0)
        d[::2,1:]=0.
        q=np.linspace(1.,8.,40)
        np.testing.assert_allclose(model.speed(a,q)[0],model.speed(d,q)[0],atol=1e-9)

    def test_block_boundaries(self):
        a=self.signal()
        q=np.linspace(1.,8.,2200)
        p,v=model.speed(a,q)
        indices=[0,1023,1024,2047,2048,-1]
        np.testing.assert_allclose(p[indices],model.speed(a,q[indices])[0],atol=1e-9)
        self.assertTrue(v.all())

    def test_lock_and_counts(self):
        for name,expected in json.loads((model.HERE/'lock.json').read_text()).items():
            value=hashlib.sha256((model.HERE/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
            self.assertEqual(value,expected)
        r=json.loads((model.HERE/'validation.json').read_text())
        self.assertEqual(r['train']['people'],8)
        self.assertEqual(r['validation_people'],2)
        self.assertEqual(r['validation']['all']['windows'],3726)
        self.assertEqual(r['shared_people']+r['shared_aligned_800_sample_blocks'],0)


if __name__=='__main__':unittest.main()
