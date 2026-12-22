"""Input protection, sensor clock, tilt, and dropout checks without public archives."""
import unittest
import json
import numpy as np
from .sensors import parse,observations,posterior
from .run import HERE,signature
from .oscillation import reliable,simulated

class TestSignal(unittest.TestCase):
    def test_skip_identifiers(self):
        def get(k):
            return parse(b'MAGN;1;808;10;25;12;3\nWIFI;2;100;'+k+b';abc;-65;\nWIFI;2;102;z;other;-82;\n')
        m,s=get(b'fake')
        self.assertEqual(m.shape,(1,4))
        self.assertEqual(s[0,1],2.)
        np.testing.assert_array_equal(s,get(b'changed')[1])

    def test_basis_and_future(self):
        ts=np.arange(0.,20.,.02)
        a=np.c_[ts,ts*0,ts*0,ts*0+9.81]
        m=np.c_[ts,ts*0,ts*0+25,ts*0-40]
        m[ts>5.,1:3]=[-25.,0.]
        t=np.arange(.5,20.,.5)
        scans=np.empty((0,9))
        z=observations(a,m,scans,t)
        np.testing.assert_allclose(z[0][:10],1j,atol=1e-6)
        self.assertGreater(z[0][-1].real,.99)
        sub=observations(a[ts<=5],m[ts<=5],scans,t[:10])
        for x,y in zip(z,sub):np.testing.assert_allclose(x[:10],y,atol=1e-6)
        self.assertFalse(observations(a,m[:70],scans,t)[-1][-1])

    def test_transition_prefix(self):
        p=np.tile(np.array([.02,.96,.02]),(100,1))
        y=posterior(p,np.arange(3),0.)
        np.testing.assert_array_equal(y[:15],posterior(p[:15],np.arange(3),0.))
        self.assertEqual(y[-1],1.)
        with self.assertRaises(ValueError):posterior(p,np.arange(3),3.)

    def test_line_motion_and_dropout(self):
        for cfg in ((2,3),(4,4),(6,7),(3,5,1.27,.06),(3,5,.48,.5)):
            acc,t=simulated(*cfg)
            v,ok=reliable(acc,t)
            self.assertFalse(ok.any())
        a,t=simulated(2,0)
        v,ok=reliable(a,t)
        self.assertTrue(ok.all())
        self.assertTrue(np.allclose(v,0.))
        sub=a[(a[:,0]<4.)|(a[:,0]>7.)]
        self.assertFalse(reliable(sub,t)[1][(t>=4.5)&(t<=7.)].any())

    def test_denominators(self):
        self.assertEqual(json.loads((HERE/'lock.json').read_text()),signature())
        v=json.loads((HERE/'validation.json').read_text())
        for name,all_d in v['all_devices'].items():
            missing=v['missing_gyro']['all'][name]
            self.assertEqual(all_d['references'],607)
            self.assertEqual(all_d['pass5']-missing['pass5'],154)
            self.assertEqual(all_d['references'],sum(all_d[k] for k in ('pass5','wrong_xy_only',
                             'wrong_floor_only','wrong_both','missing')))

    def test_exported_weights(self):
        from .export import load,infer,checksum
        registry=json.loads((HERE/'export.json').read_text())
        for name,n in [('field',25),('field_rss',42)]:
            w=load(name)
            self.assertEqual(checksum(HERE/(name+'.npz')),registry[name]['sha'])
            self.assertLess(registry[name]['max_error'],1.e-10)
            self.assertLess(w['feature'].max(),n)
            probs=infer(np.zeros((3,n)),w)
            self.assertEqual(probs.shape,(3,6))
            np.testing.assert_allclose(probs.sum(1),1.)
