"""Public offline checks on synthetic geometry and report consistency."""
import json
import unittest
import numpy as np
from . import fit,prepare,validate
from .prepare import HERE,cache,load,checksum
from .policy import Gate
from .attention import batch,evidence,predict,HISTORY


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def sample():
    r=np.random.default_rng(783)
    v=r.uniform(-.5,.5,60)+1j*r.uniform(-.5,.5,60)
    level=np.repeat([1.,0.,2.],20)
    signal=evidence(np.array([[0.,3.,0.],[2.,3.,1.],[2.,-1.,2.]]),r.uniform(0.,.2,(60,3)),level)
    z=np.cumsum(v)+r.normal(size=60)*2+1j*r.normal(size=60)*2
    return z,v,level,signal


class Checks(unittest.TestCase):
    def test_no_crossing(self):
        z,v,level,s=sample()
        y,m,x=batch(z,v,level,s)
        self.assertTrue((m[[0,20,40]].sum(1)==1).all())
        self.assertEqual(x.shape,(60,12,16))
        np.testing.assert_allclose(y[:,0],z)

    def test_stationary_error(self):
        _,v,f,s=sample()
        z=10.-5j+np.cumsum(v)
        net=load(HERE/'model.npz')
        np.testing.assert_allclose(predict(z,v,f,s,net),z,atol=1.e-6)

    def test_rotation_translation(self):
        z,v,f,s=sample()
        net=load(HERE/'model.npz')
        a=predict(z,v,f,s,net)
        b=predict(z*1j+301.,v*1j,f,s,net)
        np.testing.assert_allclose(a*1j+301.,b,rtol=0.,atol=.0001)
        self.assertLessEqual(abs(a-z).max(),6.0001)

    def test_missing_and_prefix(self):
        z,v,f,s=sample()
        f[13]=np.nan
        net=load(HERE/'model.npz')
        y=predict(z,v,f,s,net)
        self.assertTrue(np.isnan(y[13]))
        self.assertAlmostEqual(z[14],y[14])
        for i in range(len(z)):
            a=slice(max(0,i-HISTORY+1),i+1)
            now=predict(z[a],v[a],f[a],s[a],net)
            np.testing.assert_allclose(now[-1],y[i],atol=1.e-5)

    def test_nonfinite(self):
        z,v,f,s=sample()
        v[1]=np.nan
        with self.assertRaises(ValueError):batch(z,v,f,s)
        with self.assertRaises(ValueError):cache(('2017','test',0),'full')
        with self.assertRaises(ValueError):cache(prepare.jobs()[0],'unknown')

    def test_teleport(self):
        g=Gate(0.,0j,True,'patience')
        with self.assertRaises(ValueError):g.step(1.,1.,0j,2j,False)
        g.step(.5,1.,0j,0j,False)
        y=g.step(1.,1.,0j,50j,False)
        self.assertLess(abs(y[1]),.15)
        path=np.stack([g.step(1.5+i*.5,1.,0j,50j,False) for i in range(60)])
        self.assertLessEqual(np.max(abs(np.diff(path[:,1]))),1.50001)
        self.assertGreater(path[-1,1],45.)

    def test_locks(self):
        for m,key in [(fit,'fit'),(prepare,'base'),(validate,'validation')]:
            self.assertEqual(read(key+'_lock'),m.lock())
        self.assertEqual(read('training')['marks'],3958)
        self.assertEqual(read('training')['hash'],checksum(HERE/'model.npz'))

    def test_comparable(self):
        for mode,r in read('validation').items():
            data=r['scores']['all']
            self.assertEqual(data['prior']['pass5'],dict(full=618,sparse=550,none=532)[mode])
            for k,row in data.items():
                self.assertEqual(row['references'],691)
                self.assertEqual(row['floor_count'],data['prior']['floor_count'])
                self.assertEqual(row['jumps_over_3m'],0)
                self.assertEqual(row['pass5'],data['prior']['pass5']+row['gain']-row['loss'])
                self.assertEqual(691,row['pass5']+row['wrong_floor_only']+row['wrong_xy_only']+
                                 row['wrong_both']+row['missing'])
