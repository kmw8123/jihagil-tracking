"""Synthetic causality tests and aggregate-only regression checks."""
import unittest
from collections import Counter
from .run import HOME,m,pins,early_repeat
from .stream import np,Pair,inconsistent,play
from .grade import first_mark,count_one


def observation(t,gps=None,radio=None,fl=0,stair=None,step=1.+0j):
    return (t,step,fl,{0,1},.216,gps,radio,stair,True)


class Audit(unittest.TestCase):
    def test_strength(self):
        self.assertFalse(inconsistent(None,5.,1.,.216,22j))
        self.assertFalse(inconsistent((0j,5.),4.,0.,.216,22j))
        self.assertFalse(inconsistent((0j,3.),4.,0.,.216,5j))
        self.assertTrue(inconsistent((0j,3.),4.,0.,.216,5.1j))
        self.assertFalse(inconsistent((0j,3.),4.,20.,.216,5.1j))

    def test_inertial_transport(self):
        s=Pair(0,True)
        s.advance(observation(1.,radio=(1j,0,3.)))
        _,used,blocked=s.advance(observation(1.5,gps=(7+1j,5.),step=7.+0j))
        self.assertEqual((used,blocked),(('gps',),()))

    def test_conflict(self):
        s=Pair(0,True)
        s.advance(observation(1.,radio=(0j,0,3.)))
        _,used,blocked=s.advance(observation(1.5,gps=(12j,5.)))
        self.assertEqual((used,blocked),((),('gps',)))

    def test_same_kind_in_both_branches(self):
        f=[observation(1.,radio=(0j,0,3.)),observation(1.5),observation(2.)]
        _,_,trials=play(0,f)
        self.assertEqual(len(trials),1)
        np.testing.assert_array_equal(trials[0][2],play(0,[observation(1.)]+f[1:])[0])

    def test_recompute_instead_of_freeze(self):
        f=[observation(1.,radio=(0j,0,3.),gps=(4j,4.)),
           observation(1.5,radio=(2j,0,3.)),observation(2.)]
        _,_,trials=play(0,f)
        alt=play(0,[observation(1.,gps=(4j,4.))]+f[1:])[0]
        np.testing.assert_array_equal(alt,trials[0][2])

    def test_floor_recovery_not_omitted(self):
        stairs={0:{'unit':1j},1:{'unit':4j}}
        _,_,trials=play(0,[observation(1.,fl=1,stair=stairs)])
        self.assertEqual(trials[0][1],'stairs')
        self.assertEqual(trials[0][2][0,2],1.)

    def test_future_changes_cannot_modify_prefix(self):
        f=[observation(i*.5,gps=(i+2j,3.)) for i in range(50)]
        for guard in (False,True):
            early_repeat(play(0,f,guard),play(0,f[:17],guard))

    def test_time_and_harm(self):
        stamps=np.array([1.,2.,20.])
        self.assertEqual(first_mark(stamps,1.),0)
        self.assertEqual(first_mark(stamps,10.),2)
        self.assertIsNone(first_mark(stamps,9.999))
        c=Counter()
        count_one(c,(6.,1.),(3.,1.),False)
        self.assertEqual(c['same_5_hurt'],1)
        count_one(c,(4.,0.),(np.inf,0.),True)
        self.assertEqual(c['either_missing'],1)
        self.assertEqual(c['horizontal_5_helped'],1)
        self.assertEqual(c['same_5_helped'],0)


class Regression(unittest.TestCase):
    def test_one_guard_release(self):
        from .posthoc import relax_once
        f=[observation(1.,radio=(0j,0,3.)),observation(1.5,gps=(12j,5.)),observation(2.)]
        path,log,_=play(0,f,True)
        trials=relax_once(0,f,path,log)
        self.assertEqual(len(trials),1)
        self.assertEqual(trials[0][0:2],(1,'gps'))
        np.testing.assert_array_equal(trials[0][2],play(0,f,False)[0][1:])

    def test_posthoc_seal(self):
        a=m.p.read(HOME/'posthoc.json')
        self.assertEqual(a['seal'],m.p.sha(HOME/'posthoc_lock.json'))
        self.assertEqual(m.p.read(HOME/'posthoc_lock.json')['original'],m.p.read(HOME/'development_lock.json')['predictions'])
        for key in ('points','base','guard','worse_1m','better_1m'):
            self.assertEqual(a['buildings']['all'][key],sum(a['buildings'][site][key] for site in m.src.EVAL))
        for group in a['guard_effect'].values():
            self.assertEqual(sum(q['total'] for q in group.values()),a['buildings']['all']['blocked_ticks'])

    def test_control(self):
        for name,n,score in [('validation',83,21),('development',607,239)]:
            result=m.p.read(HOME/(name+'.json'))
            lock=HOME/(name+'_lock.json')
            self.assertEqual(result['seal'],m.p.sha(lock))
            self.assertEqual(m.p.read(lock)['source'],pins())
            self.assertEqual(m.p.read(lock)['prefixes'],18)
            self.assertEqual(result['base']['metrics']['hit5'],score)
            self.assertEqual(result['guard']['metrics']['points'],n)
            for key in ('base','guard'):
                for kind,c in result[key]['one_event'].items():
                    self.assertEqual(c.get('eligible',0)+c.get('no_checkpoint',0),c.get('accepted_ticks',0))
                    if name=='validation' and kind!='gps':self.assertEqual(c.get('accepted_ticks',0),0)
