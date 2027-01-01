import unittest
import numpy as np

from .heading import estimate
from .stride import walk


def stream():
    u=np.arange(0,10.1,.01)
    acc=np.zeros((len(u),5))
    acc[:,0]=np.round(u*1.e9)
    acc[:,1]=acc[:,0]+1.e6
    gyro=acc.copy()
    acc[:,3]=9.81
    return u,acc,gyro,np.arange(21)*.5


class HeadingTest(unittest.TestCase):
    def test_upright_and_left(self):
        u,a,g,t=stream()
        g[(u>=3)&(u<4),3]=np.pi/2
        for method in [estimate,walk]:
            y=method(a,g,t,2.)
            np.testing.assert_allclose(y[t<=3],1j,atol=1.e-6)
            np.testing.assert_allclose(y[t>=5],-1,atol=1.e-6)

    def test_receipt_order_and_prefixes(self):
        u,a,g,t=stream()
        g[:,3]=.06*np.sin(12*u)
        g[(u>=4.)&(u<4.2),1]=4.4e9
        a[:,3]+=1.6*np.sin(4*np.pi*u)
        a[:,4]+=.85*np.cos(4*np.pi*u)
        a[:,2]+=.38*np.cos(4*np.pi*u)
        for method in [estimate,walk]:
            y=method(a,g,t,2.5)
            np.testing.assert_allclose(abs(y),1.)
            # Maintain measurement order and withhold packets after a late row.
            for k in [5,8,11,12,17,20]:
                def prefix(x):
                    return x[np.maximum.accumulate(x[:,1])<=t[k]*1e9]
                z=method(prefix(a),prefix(g),t[:k+1],2.5)
                np.testing.assert_allclose(z,y[:k+1],atol=1.e-10)

    def test_late_start(self):
        _,a,g,t=stream()
        a[:,1]+=3e9
        with self.assertRaises(ValueError):estimate(a,g,t,2.)
