"""Inertial lift experiment. No private cache, real device IDs or held-out labels."""
import json
import unittest
from unittest import mock

import numpy as np

from lift_inertial import signals, model, run, review, cross


def ride(sign=1, n=80):
    x=np.zeros((n,4))
    x[:,0]=x[:,2]=model.G
    x[7:13,::2]+=sign*.65
    x[40:46,::2]-=sign*.65
    return x


class Magnitudes(unittest.TestCase):
    def test_rigid_rotation_even_if_axes_keep_changing(self):
        raw=np.array([[0.,3.,4.,0.],[.1,0.,-3.,4.],[.2,0.,4.,3.],[.25,6.,0.,8.],
                      [.51,0.,5.,0.],[.75,0.,0.,4.]])
        fixed=raw.copy()
        fixed[:,1:]=0.
        fixed[:,2]=np.linalg.norm(raw[:,1:],axis=1)
        np.testing.assert_allclose(signals.bins(raw),signals.bins(fixed))
        np.testing.assert_allclose(signals.bins(raw)[:,0],[5.,10.,5.])

    def test_missing_and_incomplete_ticks_do_not_supply_measurements(self):
        x=np.array([[123.,0.,0.,10.],[123.5,0.,0.,11.],[123.75,0.,0.,18.]])
        summary=signals.bins(x)
        self.assertEqual(summary.shape,(3,4))
        self.assertTrue(np.isnan(summary[1]).all())
        x[-1,3]=32.
        np.testing.assert_allclose(summary,signals.bins(x),equal_nan=True)
        with self.assertRaises(ValueError):
            signals.bins(x[::-1])
        with self.assertRaises(ValueError):
            signals.bins(np.c_[x,[1000.,999.,998.]])

    def test_unused_split_rejected_before_access(self):
        with mock.patch.object(signals.prior,'assignment',side_effect=AssertionError):
            for name in ('test','final','unlisted'):
                with self.assertRaises(ValueError):
                    signals.order(name)


class Pairs(unittest.TestCase):
    def test_neither_quiet_nor_disconnected_pulses_are_rides(self):
        x=ride(0)
        self.assertFalse(len(model.pairs(x).index))
        x=ride(0,13)
        x[:2,::2]+=.65
        x[-2:,::2]-=.65
        self.assertTrue(len(model.pairs(x).index))
        x[6]=np.nan
        self.assertFalse(len(model.pairs(x).index))

    def test_reverse_sign_and_train_weights(self):
        for sign in (1,-1):
            p=model.pairs(ride(sign))
            self.assertEqual(p.sign[p.score.argmax()],sign)
            bag=list(model.samples(p,sign))
            self.assertAlmostEqual(sum(w for x,y,w in bag if y),1.)
            self.assertFalse(any(y for x,y,w in model.samples(p,0)))
            self.assertEqual(p.features.shape,(len(p.index),model.DIMS))

    def test_prefixes_even_at_chunk_edges(self):
        x=np.tile(ride(),(7,1))
        p=model.pairs(x)
        for i in (8,41,42,45,388,392,393,455):
            q=model.pairs(x[:i])
            early=p.index<i
            np.testing.assert_array_equal(q.index,p.index[early])
            np.testing.assert_array_equal(q.sign,p.sign[early])
            np.testing.assert_allclose(q.features,p.features[early],rtol=0,atol=1e-10)

    def test_subject_independent_rules_for_live_and_oracle_end(self):
        p=model.Hypotheses(np.array([20,21,23,24,25,26]),np.array([-1,1,1,1,-1,-1]),
                           np.empty(6),np.empty((6,model.DIMS)))
        pred=np.array([.8,.8,.75,.85,1.,.75])
        np.testing.assert_array_equal(model.decide(p,pred),[[24,1],[26,-1]])
        self.assertEqual(model.offline(p,pred),-1)
        np.testing.assert_equal(model.decide(p,pred*.49).shape,(0,2))
        self.assertEqual(model.offline(p,pred*.49),0)
        self.assertEqual(model.offline(model.empty(),np.empty(0)),0)


class Accounting(unittest.TestCase):
    def test_both_directions_is_an_error(self):
        target=np.array([1,-1,-1,-1,0,0])
        predicted=np.array([[1,0],[1,1],[1,0],[0,0],[0,1],[0,0]],bool)
        result=run.score(target,np.arange(6),np.array(['u','d','d','d','a','b']),predicted)
        self.assertEqual(result['totals'],dict(elevator=4,other=2,false_alarm=1,
            correct_direction_only=1,opposite_at_least_once=2,omitted=1))
        self.assertEqual(result['both'],1)
        self.assertEqual(result['other']['a'],[1,1])

    def test_immutable_outputs(self):
        x=np.array([[11,1]])
        with self.assertRaises(ValueError):
            run.signature([(x,1)])
        x.setflags(write=False)
        self.assertNotEqual(run.signature([(x,1)]),run.signature([(x,-1)]))

    def test_report_reproduces_provenance_and_totals(self):
        doc=json.loads(run.REPORT.read_text('utf8'))
        run.verify(doc)
        doc['groups']['insufficient_pressure']['stream']['totals']['false_alarm']+=1
        with self.assertRaises(ValueError):
            run.verify(doc)


class Diagnostics(unittest.TestCase):
    def test_first_alarm_is_descriptive_only(self):
        first=np.array([[9,1],[15,-1]])
        second=np.array([[9,-1],[15,1]])
        rows=[(first,0),(second,0),(np.empty((0,2),int),0),(second,0)]
        info=review.first_alarm(rows,np.array([1,1,-1,0]),np.ones(4,bool))
        self.assertEqual(info['all'],dict(n=3,right_first=1,wrong_first=1,no_alarm=1))
        self.assertEqual(info['both'],dict(n=2,right_first=1,wrong_first=1,no_alarm=0))

    def test_hindsight_is_not_a_live_result(self):
        doc=review.read(review.PATH)
        review.verify(doc)
        doc['live_gate']=True
        with self.assertRaises(ValueError):
            review.verify(doc)

    def test_participant_folds_stable_under_permutation(self):
        subjects=np.repeat(np.arange(15),3)
        truth=np.where((subjects<8)&(np.arange(len(subjects))%3==0),1,0)
        fold=cross.groups(subjects,truth)
        reverse=cross.groups(subjects[::-1],truth[::-1])[::-1]
        np.testing.assert_array_equal(fold,reverse)
        for k in range(3):
            self.assertFalse(set(subjects[fold==k])&set(subjects[fold!=k]))
            self.assertTrue(np.any(truth[fold==k]))

    def test_training_only_diagnostic(self):
        doc=review.read(cross.PATH)
        cross.verify(doc)
        doc['independent_test']=True
        with self.assertRaises(ValueError):
            cross.verify(doc)


if __name__=='__main__':
    unittest.main()
