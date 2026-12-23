import shutil
import struct
import subprocess
import unittest
import numpy as np
from walk_graph import HERE,portable,bundle,browser_check,quality,radio,retrain


class Mobile(unittest.TestCase):
    def test_exported_numeric_arrays(self):
        for mode in ('phone','research'):
            a=portable.load(mode)
            payload=bundle.pack(mode)
            self.assertEqual(struct.unpack('<4sIII',payload[:16]),(b'JHG1',112,120,len(a.k)))
            self.assertEqual(len(payload),16+4*112+36*len(a.k))
            y=a.predict(np.zeros((1,120)))
            self.assertTrue(0<=y[0,0]<=y[0,1]<=1)
            with self.assertRaises(ValueError):
                a.predict(np.full((1,120),np.nan))

    def test_invalid_link_and_field_are_rejected(self):
        with np.load(portable.path('phone'),allow_pickle=False) as f:
            a=dict(f)
        with self.assertRaises(ValueError):
            portable.Forest(a|dict(extra=np.zeros(1)))
        a['right'][0]=-1
        with self.assertRaises(ValueError):
            portable.Forest(a)

    @unittest.skipUnless(shutil.which('node'),'Node required for JS compatibility')
    def test_browser(self):
        n=74
        b=np.c_[np.arange(n)*.6,np.arange(n)*.1,np.zeros(n)]
        b[20]=np.nan
        a=dict(t=np.arange(n)*.5,base=b,raw_graph=b+[7,0,0],raw_near=b+[6,0,0],
               v=np.full(n,.6+.1j),x_graph=np.full((n,6),.6),x_near=np.full((n,6),.4),
               fresh=np.zeros(n,bool))
        x=quality.features(a,{})['drawing']
        payload=browser_check.pack_frame(a,x[:,90:96])
        result=browser_check.execute(bundle.pack('phone'),[payload,payload])
        self.assertEqual(result.shape,(2*n,6))
        np.testing.assert_array_equal(result[:n,:5],result[n:,:5])
        p=portable.load('phone').predict(x)
        np.testing.assert_allclose(result[:n,:3],quality.display(a,p),rtol=0.,atol=1.e-8)
        use=np.isfinite(b).all(1)
        np.testing.assert_allclose(result[:n,3:5][use],p[use],rtol=0.,atol=1.e-10)
        subprocess.run(['node','--test',str(HERE/'mobile.test.mjs')],check=True,stdout=subprocess.PIPE)


class Comparisons(unittest.TestCase):
    def test_no_position_gap_or_base_map_in_isolation(self):
        a=np.zeros((5,120))
        a[:,[2,5,8,11,14]]=77
        for j in range(4):
            a[:,18+j*18+np.array([4,6,7,10,14])]=77
        for j in range(5):
            a[:,93+j*6:96+j*6]=77
        raw=retrain.isolated(a)
        self.assertEqual(raw.shape,(5,80))
        self.assertFalse(raw.any())

    def test_no_duplicate_gain_on_disagreement(self):
        n=20
        z=np.full(n,30j)
        a=dict(v=np.zeros(n,complex))
        orig=np.zeros((n,3))
        np.testing.assert_array_equal(radio.merge(a,z,-z,z,np.ones(n),orig),orig)
        active=radio.merge(a,z,z,z,np.ones(n),orig)
        self.assertGreater(active[-1,1],0.)
        self.assertTrue((abs(np.diff(active[:,1]))<=1.50001).all())
        self.assertFalse(orig.any())
