import unittest
from .run import HOME,sha,read,np
from .state import latch


def toy(shifts,votes):
    pressure=1000*np.exp(-np.r_[0.,shifts]/8434.5)
    fixed=np.zeros((len(votes),3))
    fixed[:,2]=1
    guard=fixed.copy()
    guard[:,2]+=votes
    return latch(fixed,guard,pressure,4.,{0,1,2})[:,2]


class Check(unittest.TestCase):
    def test_short_dropout(self):
        x=toy([1.8]*7,[1,1,0,1,0,0,1])
        np.testing.assert_array_equal(x,[1,1,1,2,2,2,2])

    def test_cancel(self):
        x=toy([-1.8]*3+[0.]*3,[-1,-1,-1,0,0,0])
        np.testing.assert_array_equal(x,[1,1,0,0,0,1])

    def test_gap(self):
        x=toy([1.8]*3+[np.nan]*3,[1,1,1,0,0,0])
        np.testing.assert_array_equal(x,[1,1,2,2,2,1])

    def test_initial_threshold(self):
        x=toy([1.]*5,[1]*5)
        np.testing.assert_array_equal(x,np.ones(5))

    def test_prefix(self):
        y=[1.8]*5+[0.]*5
        v=[1]*5+[0]*5
        np.testing.assert_array_equal(toy(y,v)[:6],toy(y[:6],v[:6]))

    def test_baselines(self):
        for name,n,correct in [('validation',83,17),('development',607,239)]:
            report=read(HOME/(name+'.json'))
            lock=HOME/(name+'_lock.json')
            self.assertEqual(report['seal'],sha(lock))
            self.assertEqual(read(lock)['prefixes'],27)
            checks=report['scores']
            self.assertEqual(checks['base']['metrics']['hit5'],correct)
            self.assertEqual(checks['stable']['metrics']['points'],n)
            self.assertEqual(checks['stable']['different_xy_ticks'],0)
            self.assertFalse(report['deploy'])
