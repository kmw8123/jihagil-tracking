import unittest
import numpy as np
from niloc_radio import scans, fusion, radio, split, evaluate, METHODS


def event(t):
    return scans.Scan(t,{'sample':-45.},frozenset())


class RadioClockTests(unittest.TestCase):
    def test_sequential_and_delay(self):
        seq=[event(t) for t in (0.,4.3,8.6,17.2,30.,39.)]
        self.assertEqual(list(scans.delivered(seq,'delay',33)),[(1,0),(6,1),(10,2),(19,3),(31,4)])
        self.assertEqual(list(scans.delivered(seq,'later',33)),[(5,0),(9,1),(18,2),(30,3)])
        self.assertEqual(list(scans.delivered(seq,'sparse',100)),[(1,0),(31,4)])

    def test_reject_old_repeated_and_nonmonotone_scans(self):
        b=np.array([[1,1],[2,3],[3,1],[4,1],[5,1],[6,1],[7,-1]])
        v=np.array([[1,-1,-55],[2,1,-42],[2,4,-50],[2,4,-35],[3,3,-20],
                    [4,4,-60],[5,12,-65],[6,24,-20]],float)
        v[:,1]+=40.
        z=scans.groups(40.,20.,b,np.pad(v,((0,0),(0,4))),list('abcddcae'))
        self.assertEqual([r.tick for r in z],[4.,12.])
        self.assertEqual(z[0].values,{'c':-50.,'d':-35.})
        with self.assertRaises(ValueError):
            scans.groups(40.,20.,b,v,list('abcddcae'))

    def test_future_observation_rejected(self):
        s=fusion.Tracker(0j,'weighted')
        with self.assertRaises(ValueError):
            s.tick(0j,(.2,np.array([2j]),np.array([.8])))

    def test_past_observation_propagated(self):
        state=fusion.Tracker(0j,'nearest')
        state.tick(1j)
        state.tick(1j)
        fix=state.tick(1j,(.5,np.array([.5j]),np.array([.9])))
        self.assertAlmostEqual(fix,3j)

    def test_no_reset_no_fix(self):
        for name in METHODS:
            step=np.full(45,.5+.25j)
            self.assertTrue(np.allclose(fusion.predict(2j,step,{},name),2j+step.cumsum()))

    def test_prefix(self):
        step=np.full(50,.8j)
        events={k:(k-1.2,np.array([1j*k,30j,-2j]),np.array([.78,.01,.01])) for k in range(4,45,4)}
        for name in METHODS:
            a=fusion.predict(0j,step,events,name)
            b=fusion.predict(0j,step[:25],{k:v for k,v in events.items() if k<=25},name)
            np.testing.assert_array_equal(a[:25],b)


class AuditTests(unittest.TestCase):
    def test_replay_public_totals(self):
        from niloc_radio import verify
        verify.verify()

    def test_missing_seconds_and_fake_fix(self):
        from niloc_radio import verify
        for group, key in (('universityB','seconds'), ('silent_walks','scans')):
            table=verify.read('internal')['clocks']['delay']
            table[group][key]+=1
            with self.assertRaises(ValueError):
                verify.verify_clock(table,3978)

    def test_missing_failures(self):
        from niloc_radio import verify
        row=verify.read('internal')['clocks']['delay']['universityB']
        d=verify.read('diagnostic')['tables']['internal']['universityB']
        d['stale']['over20']-=1
        with self.assertRaises(ValueError):
            verify.verify_diagnostics(d,row,'corrected')


class SplitTests(unittest.TestCase):
    def test_exclude_same_parent_or_interval(self):
        prior=[('selection','A',{42}),('fit','B',{2})]
        self.assertEqual(split.decide('A',{1},'fit',prior),'exclude')
        self.assertEqual(split.decide('C',{42},'fit',prior),'exclude')
        self.assertEqual(split.decide('C',{1},'fit',prior),'keep')

    def test_shared_physical_times(self):
        clock=np.arange(600)/200.
        accel=np.column_stack((clock,np.sin(clock),np.cos(clock)))
        n,d=split.overlap(clock,accel,clock[250:],accel[250:])
        self.assertEqual(n,350)
        self.assertAlmostEqual(d,1.745)
        self.assertEqual(split.overlap(clock,accel,clock+10,accel),(0,0.))

    def test_no_self_search(self):
        x=np.array([[10,20,45],[0,0,0],[10,20,42]],dtype='f')
        ids,_,good=radio.search(x[:1],x,np.array([1,0,0],bool))
        self.assertEqual(ids[good].tolist(),[2])
        self.assertEqual(radio.search(np.zeros((0,3),'f'),x)[0].shape,(0,3))

    def test_location_inclusive_cutoffs(self):
        with self.assertRaises(ValueError):
            fusion.centre(np.zeros(0),np.zeros(0))
        err=evaluate.summary(np.array([1.,3.,5.,9.]),np.array([.1,5.1,7.,.8]))
        self.assertEqual(err['5']['pass_count'],3)
        self.assertEqual(err['5']['gain'],2)
        self.assertEqual(err['5']['loss'],1)
        with self.assertRaises(ValueError):
            evaluate.summary(np.array([1.,np.inf]),np.array([.1,3.1]))
