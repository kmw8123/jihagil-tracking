"""Regression cases for GPS time grouping, age and selection, including prefix invariance."""
import unittest
import numpy as np
from recovery.refresh import spaced,advance,deduplicate,refreshed
from tracking.motion import encode
from tracking.source import ROOT
from .test_tracking import synthetic

class GPS(unittest.TestCase):
    def test_bucket_quality_and_newest(self):
        times=np.arange(1,9)*.5
        g=np.array([[.03,12,0,9],[.15,13,0,2],[.23,14,0,6],[.51,15,0,4],[.8,16,0,4],[5,17,0,1]])
        np.testing.assert_equal(deduplicate(g,times,0),g[[1,4]])
        self.assertEqual(len(deduplicate(g[:0],times,0)),0)
    def test_separated_fixes(self):
        ids=np.array([1,12,19,26,27])
        np.testing.assert_equal(spaced(np.arange(40)*.5,ids),[27,19,12,1])
    def test_age(self):
        path=np.arange(10)+0j
        np.testing.assert_allclose(advance(1+3j,1j,path,9,6),1+6j)
    def test_no_future(self):
        model=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
        geo=dict(origin=np.zeros(2),levels=np.array([0.,1.]),height=3.,
                 xyz=np.array([[i,0,0] for i in range(-30,31)]))
        def estimate(end):
            raw=synthetic(end)
            u=np.arange(.04,end,.4)
            raw['GNSS']=np.c_[u,u*0,u*1e-5,u%2+10]
            return refreshed(raw,encode(raw,0),np.zeros(4),geo,model)[0]
        x=estimate(12)
        y=estimate(20)
        for k in x:np.testing.assert_allclose(x[k],y[k][:len(x[k])],atol=1.e-8)
if __name__=='__main__':unittest.main()
