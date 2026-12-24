"""Synthetic and aggregate-only regression checks."""
import json
import unittest
import numpy as np
from altitude_transfer import pressure as p,study as s


def example():
    t = np.arange(1,61)/2
    clock = np.arange(301)/10.
    height = 4.*((clock>8.)&(clock<22.))
    pres = np.c_[clock,1000.*np.exp(-height/8434.5)]
    return t,np.zeros((len(t),3)),pres,(np.array([0,1]),np.array([0.,4.]),1)


class TransferTests(unittest.TestCase):
    def test_causal_height_and_missing(self):
        t,base,pres,model = example()
        base[23,:] = np.nan
        for mode in p.MODES:
            out = p.correct(t,base,pres,0,model,mode)
            short = p.correct(t[:28],base[:28],pres[pres[:,0]<=14.],0,model,mode)
            np.testing.assert_array_equal(out[:28],short)
            np.testing.assert_array_equal(out[:,:2],base[:,:2])
            np.testing.assert_array_equal(out[[1,30,-1],2],[0.,1.,0.])
            self.assertTrue(np.isnan(out[23]).all())
            for absent in (pres[:0],pres[50:]):
                np.testing.assert_array_equal(p.correct(t,base,absent,0,model,mode),base)

    def test_fallback_across_gap(self):
        t,base,pres,model = example()
        for mode in p.MODES:
            out = p.correct(t,base,pres[pres[:,0]<13],0,model,mode)
            self.assertEqual(out[35,2],0.)

    def test_local_gap_and_bad_direction(self):
        y = np.zeros((3,4))
        y[:,0] = [0,10,20]
        y[:,3] = [0,1,2]
        t = np.arange(201)/10.
        h = (t>5.)*3.+(t>15.)*5.
        rows = [(y,np.c_[t,1000*np.exp(sign*h/8434.5)]) for sign in [-1,1]]
        _,z,n = p.survey(rows)
        self.assertEqual(n,1)
        np.testing.assert_allclose(z,[0.,3.5,8.],atol=1.e-8)
        self.assertIsNone(p.survey(rows[1:]))

    def test_transition_stats_and_observation_cutoff(self):
        t,base,_,_ = example()
        y = np.zeros((4,4))
        y[:,0] = [0,5,12,20]
        y[:,3] = [0,1,0,0]
        q = np.ones(len(t))
        q[t<12] = 0
        q[t>17] = 0
        result = s.latency(t,q,y,[0,0,1])
        self.assertEqual((result['censored'],result['by5'],result['by10']),(1,0,1))
        self.assertEqual(p.switches(np.array([0,1,0,np.nan,1]))['returns10'],1)

    def test_equal_score_breaks_by_returns(self):
        rows = {k:dict(change=1,same=2,change_hit=1,same_hit=1,returns10=1) for k in p.MODES}
        self.assertEqual(p.select(rows),'regular')
        rows['careful']['returns10'] = 0
        self.assertEqual(p.select(rows),'careful')

    def test_unchanged_horizontal(self):
        a = np.array([[1.,1,0],[4.,0,1]])
        b = np.array([[1.,0,0],[4.,1,1]])
        v = s.compare(a,b)
        self.assertEqual(v['joint5'],dict(old=1,new=1,gain=1,loss=1))
        self.assertEqual(v['joint3']['new'],0)
        b[0,0] += .001
        with self.assertRaises(AssertionError):
            s.compare(a,b)

    def test_saved_aggregates(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        s.verify(doc)
        doc['groups']['absent']['floor']['loss'] += 1
        with self.assertRaises(ValueError):
            s.verify(doc)

    def test_pressure_and_turnover_controls(self):
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        g = doc['groups']
        self.assertEqual(doc['coverage']['pressure'],5)
        self.assertEqual((g['eligible']['n'],g['absent']['n']),(221,312))
        self.assertEqual(g['all']['floor'],dict(old=535,new=543,gain=9,loss=1))
        self.assertEqual(g['change']['floor'],dict(old=17,new=21,gain=4,loss=0))
        self.assertEqual(g['all']['joint5'],dict(old=357,new=365,gain=9,loss=1))
        self.assertEqual((doc['transitions']['old']['returns10'],doc['transitions']['new']['returns10']),
                         (18,22))
        doc = json.loads(s.OUTPUT.read_text('utf8'))
        doc['source']['pressure.py'] = ''
        with self.assertRaises(ValueError):
            s.verify(doc)
