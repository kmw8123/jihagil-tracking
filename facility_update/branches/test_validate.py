import unittest,numpy as np
from .validate import grid,sm,HERE,p

class Checks(unittest.TestCase):
    def test_centres(self):
        # Arbitrary rotation, handedness, offset and a slightly non-square map.
        test=np.array([1+2j,-3+2.4j,-5+4j])
        for phi in (0,.7,-1.3,2.6):
            a,b=np.cos(phi),np.sin(phi)
            f=np.array([[23*a,-23*b],[-22.8*b,-22.8*a],[156,98]])
            (o,rot,w,h),mat=grid(f,(192,343))
            self.assertAlmostEqual(abs(rot),1.)
            self.assertAlmostEqual(abs(rot-np.exp(1j*phi)),0.)
            v=(test-o)*rot/sm.CELL
            uv=np.c_[v.real+w*.5-.5,-v.imag+h*.5-.5,np.ones(len(v))]@mat.T
            np.testing.assert_allclose(uv,np.c_[test.real,test.imag,np.ones(len(v))]@f,atol=1e-10)

    def test_lock(self):
        seal=p.read(HERE/'val_seal.json')
        result=p.read(HERE/'validation.json')
        for doc in (seal,result):
            for k,v in doc['source'].items():self.assertEqual(p.sha(HERE/k),v)
        self.assertFalse(result['field_verified'])
        self.assertTrue(result['validation'])
        self.assertEqual(seal['dev_split'],{'2019':9})
        self.assertLess(max(seal['calibration_max_m']),.1)
        self.assertEqual(seal['prefixes'],18)
        self.assertEqual(set(result['scores']),set(map(str,range(9147,9152))))
        self.assertEqual(result['no_plan']['hit5'],17)
        for row in result['scores'].values():
            a,b=row['control'],row['current']
            self.assertEqual((a['points'],b['points'],a['walks'],b['walks']),(83,83,9,9))
            self.assertEqual(a['hit5']+row['gained']-row['lost'],b['hit5'])
            self.assertEqual(a['floor'],b['floor'])

if __name__=='__main__':unittest.main()
