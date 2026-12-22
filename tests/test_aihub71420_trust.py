"""Repeatable causal tests of the temporal radio scorer, without restricted data."""
import unittest
import numpy as np
from aihub71420.recent_scans import features
from aihub71420.trust_display import replay
from aihub71420.survey_calibration import registered
from aihub71420.trust_stream import OnlineEvidence


def raw(point,floor=1):
    a=np.zeros((len(point),4,7))
    a[:,0,0]=floor
    a[:,0,1]=point
    a[:,0,3:]=[.95,.86,.9,20.]
    return a


class RadioHistory(unittest.TestCase):
    def test_one_at_a_time_after_silence(self):
        times=np.array([2,9,21,22,31,36,40,44,55,150,215,1530])
        events=raw(.5*times)
        v=np.full(1538,.5+0j)
        table=features(events,times,v)
        clock=OnlineEvidence()
        by_tick=dict(zip(times,events))
        rows=[clock.step(d,by_tick.get(i)) for i,d in enumerate(v)]
        self.assertEqual(len(clock.buf),6)
        for ref,stream in zip(table,zip(*rows)):
            np.testing.assert_allclose(ref,np.array(stream),atol=1.e-8,equal_nan=True)

    def test_malformed_stream(self):
        buf=OnlineEvidence()
        with self.assertRaises(ValueError):buf.step(np.inf,None)
        with self.assertRaises(ValueError):buf.step(0j,np.zeros((4,6)))
        self.assertEqual((buf.tick,len(buf.buf)),(-1,0))

    def test_registration_requires_floor_and_local_proximity(self):
        catalogue=np.array([[0,2,3],[1,5,6]],float)
        y=np.array([2+3j,2+3j,5+6.05j,5.25+6j])
        level=np.array([1,0,1,1])
        np.testing.assert_equal(registered(y,level,catalogue),[False,True,True,False])

    def test_exact_projection(self):
        ticks=np.array([1,6,12,20])
        data=raw(ticks*.25)
        z,f,x,good=features(data,ticks,np.full(32,.25+0j))
        np.testing.assert_allclose(z[good],np.arange(1,31)*.25)
        self.assertFalse(good[0])
        self.assertFalse(good[31])
        self.assertTrue(np.isnan(f[0]))
        self.assertEqual(x.shape,(32,25))
        self.assertEqual(x[20,3],4)
        self.assertEqual(x[27,3],4)

    def test_future_and_buffer(self):
        ticks=np.array([2,10,16,40,46,48,51,56,68,71])
        data=raw(ticks*.3)
        v=np.full(77,.3+0j)
        z,f,x,g=features(data,ticks,v)
        for n in (2,7,10,11,35,40,53,75):
            mask=ticks<n
            small=features(data[mask] if mask.any() else None,ticks[mask],v[:n])
            for a,b in zip((z,f,x,g),small):
                np.testing.assert_allclose(a[:n],b,atol=1.e-9,equal_nan=True)
        self.assertEqual(x[40,3],3)
        self.assertEqual(x[71,3],6)

    def test_no_cross_level_average(self):
        ticks=np.array([0,2,4])
        data=raw(np.array([1,1,2]))
        data[-1,0,0]=2.
        z,f,_,_=features(data,ticks,np.zeros(6,complex))
        self.assertAlmostEqual(f[4],1.)
        self.assertAlmostEqual(z[4].real,1.)

    def test_sparse_and_empty(self):
        ticks=np.array([1,61])
        data=raw(np.array([1,2]))
        v=np.zeros(70,complex)
        _,_,x,ok=features(data,ticks,v)
        self.assertEqual(x[61,3],1)
        self.assertFalse(ok[12:61].any())
        self.assertFalse(features(None,np.array([],int),v)[3].any())
        with self.assertRaises(ValueError):features(data,np.array([2,2]),v)

    def test_no_radio_no_move(self):
        n=32
        view=np.c_[np.arange(1,n+1)*.4,np.zeros(n),np.ones(n)]
        v=np.full(n,.4+0j)
        blocked=np.zeros(n,bool)
        proposal=(v*10.,np.ones(n)*2.,np.ones(n),~blocked)
        np.testing.assert_equal(replay(view,v,blocked,proposal,0j),view)
        missing=features(None,np.array([],int),v)
        q=(missing[0],missing[1],np.zeros(n),missing[-1])
        np.testing.assert_equal(replay(view,v,blocked,q,0j),view)

    def test_speed_and_confidence(self):
        n=32
        view=np.c_[np.arange(1,n+1)*.4,np.zeros(n),np.ones(n)]
        v=np.full(n,.4+0j)
        blocked=np.zeros(n,bool)
        proposal=(view[:,0].astype(complex)+25.,np.ones(n),np.ones(n),~blocked)
        low=(*proposal[:2],np.full(n,.2),~blocked)
        np.testing.assert_equal(replay(view,v,blocked,low,0j),view)
        moved=replay(view,v,blocked,proposal,0j)
        self.assertLessEqual(np.max(abs(np.diff(moved[:,0]))),1.500001)
        self.assertGreater(moved[-1,0],view[-1,0])
        np.testing.assert_equal(moved[:,2],view[:,2])
