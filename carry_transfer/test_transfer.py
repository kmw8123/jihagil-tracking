"""Regression checks require model weights only. No camera or location access."""
import unittest
import numpy as np
try:
    from . import transfer as tr
except ImportError:
    import transfer as tr

class TestTransfer(unittest.TestCase):
    def test_whitelist(self):
        for key in ['gps','kit','core','bar','fix','camera']:
            with self.assertRaises(ValueError):tr.read(1,[key])

    def test_future(self):
        t=np.arange(0,8.001,.01)
        a=np.c_[t,np.sin(t),9.8+np.cos(13*t),np.cos(t)]
        g=np.c_[t,np.sin(t),np.cos(t),t*.01]
        model=tr.CarryDistance().model
        y=tr.inputs(a,g,model,np.arange(1,9))
        a[t>3,1:]=999
        g[t>3,1:]=-999
        p=tr.inputs(a,g,model,np.arange(1,4))
        for k in p:np.testing.assert_allclose(y[k][:3],p[k],atol=1e-5)

    def test_reference_axes(self):
        t=np.arange(0,5.001,.01)
        q=np.c_[t,t,3*t,-t]
        y,h,_=tr.reference(q,np.arange(1,5),0)
        np.testing.assert_allclose(y,np.sqrt(2))
        np.testing.assert_allclose(h,3)

    def test_calibration(self):
        samples={k:dict(y=np.array([1.,2.]),pred=dict(carry=np.array([.3,.8]))) for k in tr.CAL}
        params=tr.calibrate(samples)
        pred=dict(carry=np.array([.3,.8]))
        tr.apply(pred,params)
        np.testing.assert_allclose(pred['carry_affine'],[1,2])

if __name__=='__main__':unittest.main()
