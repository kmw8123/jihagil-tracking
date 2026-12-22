"""Synthetic checks for elapsed-time handling and rotation algebra."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics import check_imu as d
import numpy as np
from scipy.spatial.transform import Rotation

class DiagnosticsTest(unittest.TestCase):
    def test_prefix_rotation(self):
        u=np.random.default_rng(831).normal(size=(251,3))*.5
        got=d.integrate(u)
        product=np.eye(3)
        for w,out in zip(u,got):
            product=product@Rotation.from_rotvec(w/d.HZ).as_matrix()
            np.testing.assert_allclose(product,out,atol=1e-12)

    def test_constant_yaw(self):
        n=10*d.HZ
        a=np.tile([0.,0.,9.81],(n,1))
        g=np.tile([0.,0.,.25],(n,1))
        turns,s=d.angular(g,a,np.ones(n,bool))
        for q in turns.values():np.testing.assert_allclose(q,.25*d.DT,atol=1e-10)
        self.assertEqual(s['rate_clipped'],0)

    def test_hold_integral(self):
        g=np.array([[0.,0.,0.,1.],[.01,0.,0.,3.],[.02,0.,0.,20.]])
        u=d.integrated_rate(g,np.array([.02,.04,.3]))
        np.testing.assert_allclose(u[:,2],[2.,20.,0.])
        # Future values never change the preceding interval.
        np.testing.assert_allclose(u[:1],d.integrated_rate(g[:2],np.array([.02])))

    def test_alignment_after_first_mark(self):
        o={'t':np.arange(.5,10.1,.5),'valid':np.ones(20,bool),
           'y':np.array([[0.,5.,7.],[2.,5.,9.],[3.,5.,10.],[10.,5.,17.]])}
        e=d.evaluate_turns(o,np.zeros(20),np.ones(20))
        np.testing.assert_allclose(e[:,0],[7.])
        np.testing.assert_allclose(e[:,1],[0.],atol=1e-10)

if __name__=='__main__':unittest.main()
