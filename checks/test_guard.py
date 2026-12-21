import unittest
import numpy as np
from recovery.guard import guarded
from recovery.service import infer
from tracking.motion import encode
from tracking.source import ROOT
from .test_tracking import synthetic

class GuardRegression(unittest.TestCase):
    def test_drift_staircase_and_dropouts(self):
        levels=np.arange(-2,2,dtype=float)
        geo=dict(levels=levels,heights=np.array([-8.,-4.,0.,2.]),height=4.)
        time=np.arange(0.,541,.5)
        # 4.3m of slow drift, two distinct flights, a short gap during flat travel.
        z=-.008*time-4*np.clip((time-200)/16,0,1)+4*np.clip((time-340)/13,0,1)
        p=1005*np.exp(-z/8434.5)
        p[550:570]=np.nan
        q=guarded(dict(p=p),geo,0)
        np.testing.assert_array_equal(q[0:390,1],0)
        np.testing.assert_array_equal(q[440:678,1],-1)
        np.testing.assert_array_equal(q[720:,1],0)
        np.testing.assert_array_equal(guarded(dict(p=p[:500]),geo,0),q[:499])
    def test_delayed_barometer_cannot_change_initial_mode(self):
        geo=dict(origin=np.zeros(2),height=3.3,levels=np.array([-1.,0.]),
                 xyz=np.array([[x,0,0] for x in range(-20,21)]))
        model=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
        def path(t):
            raw=synthetic(t)
            raw['PRES']=raw['PRES'][raw['PRES'][:,0]>10]
            obs=encode(raw,0.)
            return infer(raw,obs,np.zeros(4),geo,model)
        a,b=path(6),path(14)
        np.testing.assert_allclose(a,b[:len(a)],atol=1e-10)
if __name__=='__main__':unittest.main()
