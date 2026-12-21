"""Fast synthetic regressions without external data."""
import unittest
import numpy as np
try:
    from . import motion
    from .runtime import CarryDistance
except ImportError:
    import motion
    from runtime import CarryDistance

class RuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net=CarryDistance()
        cls.t=np.arange(0,1201)/200
        t=cls.t
        cls.x=np.column_stack([np.sin(t),np.cos(t),9.8+np.sin(11*t),t,t*.1,np.sin(9*t)])

    def test_rolling(self):
        t,x=self.t,self.x
        ends=np.arange(1,7)
        batch,ok=motion.bins(t,x,ends)
        self.assertTrue(ok.all())
        want=motion.predict(motion.signals(batch),self.net.model)
        for i,end in enumerate(ends):
            keep=(t>=end-2)&(t<=end)
            got=self.net.estimate(t[keep],x[keep,:3],x[keep,3:],end)
            self.assertAlmostEqual(got,want[i],places=5)

    def test_gap(self):
        for keep in [self.t<.9,(self.t<1.5)|(self.t>=1.53+.01)]:
            self.assertIsNone(self.net.estimate(self.t[keep],self.x[keep,:3],self.x[keep,3:],2))

    def test_missing_and_reversed(self):
        t,x=self.t,self.x.copy()
        x[160,4]=np.nan
        self.assertIsNone(self.net.estimate(t,x[:,:3],x[:,3:],1))
        self.assertIsNone(self.net.estimate(t[::-1],self.x[:,:3],self.x[:,3:],1))

    def test_no_future(self):
        x=self.x.copy()
        baseline=self.net.estimate(self.t,x[:,:3],x[:,3:],3)
        x[self.t>3]=np.nan
        self.assertEqual(baseline,self.net.estimate(self.t,x[:,:3],x[:,3:],3))

if __name__=='__main__':unittest.main()
