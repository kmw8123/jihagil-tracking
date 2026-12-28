"""Synthetic transport, release timing, source isolation and aggregate regression."""
import unittest
from .run import HERE,pins,m
from .stream import Second,Pair,consistent,one,predict,np


def observation(t,z=None,level=0,radio=None,step=1.+0j):
    return t,step,level,{0,1},.216,None if z is None else (z,6.),radio,None,True


def prepared():
    b=Pair(0,True)
    b.full=Second(0)
    one(b,observation(1.,radio=(0j,0,3.)),None)
    _,state=one(b,observation(1.5,12j),1.5)
    assert state=='first'
    return b


class Release(unittest.TestCase):
    def test_clock_bounds(self):
        pending=(1.,1j,4.,0.)
        self.assertTrue(consistent(pending,4.,(1j,5.),.216))
        self.assertTrue(consistent(pending,13.,(1j,5.),.216))
        self.assertFalse(consistent(pending,3.999,(1j,5.),.216))
        self.assertFalse(consistent(pending,13.001,(1j,5.),.216))

    def test_transport_before_agreement(self):
        b=prepared()
        one(b,observation(2.,step=10.),None)
        _,state=one(b,observation(4.5,11+12j),4.5)
        self.assertEqual(state,'released')
        self.assertIsNone(b.full.pending)
        self.assertNotIn('gps',b.free.last)
        self.assertEqual(b.full.last['gps'],4.5)

    def test_disagreement(self):
        b=prepared()
        _,state=one(b,observation(4.5,-12j),4.5)
        self.assertEqual(state,'different')
        self.assertEqual(b.full.pending[0],4.5)
        self.assertNotIn('gps',b.full.last)

    def test_sample_time_not_tick_time(self):
        b=prepared()
        _,state=one(b,observation(4.5,1+12j),4.25)
        self.assertEqual(state,'early')
        self.assertEqual(b.full.pending[0],1.5)
        with self.assertRaises(ValueError):one(b,observation(5.,1+12j),5.1)

    def test_floor_or_missing_reset(self):
        for level in (1,np.nan):
            b=prepared()
            one(b,observation(2.,level=level),None)
            self.assertIsNone(b.full.pending)

    def test_normal_acceptance_clears_memory(self):
        b=prepared()
        _,state=one(b,observation(2.,1+0j),2.)
        self.assertEqual(state,'none')
        self.assertIsNone(b.full.pending)

    def test_no_effect_before_second_fix(self):
        frames=[observation(1.,radio=(0j,0,3.)),observation(1.5,12j),observation(4.5,1+12j)]
        msg=((np.array([1,2]),np.array([1.5,4.5])),None)
        series,tags,trials=predict(0,frames,msg)
        np.testing.assert_array_equal(predict(0,frames[:2],((np.array([1]),np.array([1.5])),None))[0],
                                      series[:2])
        self.assertEqual(tags,['none','first','released'])
        self.assertEqual(len(trials),1)


class Locked(unittest.TestCase):
    def test_release_diagnostics(self):
        result=m.p.read(HERE/'release.json')
        for key,val in result['source'].items():self.assertEqual(m.p.sha(HERE/key),val)
        rows=result['observables']
        n=sum(rows[k]['n'] for k in m.src.EVAL)
        self.assertEqual(n,rows['all']['n'])
        self.assertEqual(n,m.p.read(HERE/'development.json')['overall']['attempts']['released'])
        self.assertLessEqual(max(rows['all']['ratio']),1.)
        self.assertGreaterEqual(min(rows['all']['interval_s']),3.)

    def test_counters(self):
        for split,count,hits in [('validation',83,21),('development',607,245)]:
            path=HERE/(split+'_lock.json')
            result=m.p.read(HERE/(split+'.json'))
            self.assertEqual(m.p.read(path)['source'],pins())
            self.assertEqual(result['seal'],m.p.sha(path))
            row=result['overall']
            self.assertEqual(row['guard']['metrics']['hit5'],hits)
            self.assertEqual(row['repeat']['metrics']['points'],count)
            self.assertEqual(row['repeat']['metrics']['floor'],row['guard']['metrics']['floor'])
            self.assertEqual(row['repeat']['metrics']['hit5'],hits+row['paired']['m5']['gain']-row['paired']['m5']['loss'])
            trial=row['single_release']
            self.assertEqual(row['attempts'].get('released',0),trial.get('eligible',0)+trial.get('no_checkpoint',0))
