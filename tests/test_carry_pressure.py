"""AICOS development protocol, anonymous summaries and participant-level pairing."""
from pathlib import Path
import json
import unittest
from unittest.mock import patch

import numpy as np

from carry_pressure import experiment as a


class PressureMethods(unittest.TestCase):
    def test_only_development(self):
        with patch.object(Path,'read_bytes',side_effect=AssertionError('Opened a file')):
            for split in ('test','final','../train','other','training.npz'):
                with self.assertRaises(ValueError):
                    a.original(split)
                with self.assertRaises(ValueError):
                    a.rows(split,{})

    def test_changed_cache(self):
        with patch.object(Path,'read_bytes',return_value=b'not the prescribed input'):
            with self.assertRaises(ValueError):
                a.original('validation')

    def test_mask_is_local_and_idempotent(self):
        x = np.arange(5*36).reshape(5,36)
        z = x.copy()
        m = a.mask(x)
        np.testing.assert_array_equal(x,z)
        np.testing.assert_array_equal(m[:,:24],z[:,:24])
        np.testing.assert_array_equal(a.mask(m),m)
        self.assertFalse(np.any(m[:,24:]))
        with self.assertRaises(ValueError):
            a.mask(m[:,:35])

    def test_same_draws_only_pressure_changes(self):
        x = np.arange(5*36).reshape(5,36)
        y = np.arange(5)
        x[1,24:] = 0
        c,labels = a.training('twins',x,y)
        m,z = a.training('augmented',x,y)
        np.testing.assert_array_equal(labels,z)
        np.testing.assert_array_equal(labels,np.tile(y,2))
        np.testing.assert_array_equal(c[:,:24],m[:,:24])
        np.testing.assert_array_equal(c[:5],m[:5])
        np.testing.assert_array_equal(c[6],m[6])
        np.testing.assert_array_equal(a.training('inertial',x,y)[0],x[:,:24])
        self.assertFalse(m[5:,24:].any())

    def test_subjects_are_resampled_in_clusters(self):
        x = np.array([True,True,False])
        r = a.delta(x,~x,np.array([1,1,1]))
        self.assertEqual(r,dict(n=3,gain=1,lost=2,people=1,delta_pp=-33.3333,
                                interval_pp=[-33.3333,-33.3333]))
        d = a.delta(x,~x,np.array([1,1,2]))
        self.assertEqual(d['people'],2)
        self.assertEqual(d['interval_pp'],[-100.,100.])

    def test_unknown_remains_in_denominator(self):
        y = np.array([1,1,2,0,0])
        p = np.array([1,5,0,2,5])
        v = a.tally(y,p,np.array(['Upstairs','Upstairs','Downstairs','Walking','Running']))
        self.assertEqual(v['correct'],[1,3])
        self.assertEqual(v['false_alarm'],[1,2])
        self.assertEqual(v['other']['Walking'],[1,1])

    def test_identical_inputs_require_identical_outputs(self):
        x = np.zeros((5,36))
        y = np.arange(5)
        pred = {k:dict(full=y,masked=y) for k in a.ARMS}
        pred['augmented']['masked'] = y[::-1]
        with self.assertRaises(ValueError):
            a.evaluate(x,y,np.arange(5),np.array(a.LABELS),pred)


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((a.HERE/'report.json').read_text('utf8'))
        cls.groups = cls.doc['groups']

    def test_fingerprints_and_counts(self):
        self.assertEqual(self.doc['source'],a.version())
        self.assertEqual(self.doc['inputs'],a.INPUTS)
        self.assertEqual(self.doc['labels'],list(a.LABELS))
        self.assertEqual(set(self.doc['models']),set(a.ARMS))
        for arm,z in self.doc['models'].items():
            self.assertEqual(z['rows'],2978 if arm in ('twins','augmented') else 1489)
            self.assertEqual(z['features'],24 if arm=='inertial' else 36)
            self.assertEqual(z['trees'],128)
            self.assertEqual(len(z['weights_sha256']),64)
        self.assertEqual(self.groups['all']['people'],21)
        self.assertEqual({k:v['n'] for k,v in self.groups.items()},
                         dict(all=943,available=443,absent=500))

    def test_confusion_and_coverage(self):
        for arm in a.ARMS:
            for mode in a.METHODS:
                mats = []
                for key in ('all','available','absent'):
                    g = self.groups[key]
                    scores = g['scores'][arm]
                    q = scores[mode]
                    m = np.asarray(q['confusion'])
                    self.assertEqual(m.shape,(5,6))
                    self.assertTrue((m>=0).all())
                    self.assertEqual(m.sum(),g['n'])
                    self.assertEqual(q['correct'],[m[1:,1:5].trace(),m[1:].sum()])
                    self.assertEqual(q['false_alarm'],[m[0,1:5].sum(),m[0].sum()])
                    self.assertEqual(q['false_alarm'],np.array(list(q['other'].values())).sum(0).tolist())
                    if key=='absent' or arm=='inertial':
                        self.assertEqual(scores['full'],scores['masked'])
                    mats.append(m)
                np.testing.assert_array_equal(mats[0],mats[1]+mats[2])
                self.assertEqual(mats[0].sum(1).tolist(),a.COUNTS['validation'][1])

    def test_paired_changes(self):
        for g in self.groups.values():
            def check_pair(pre,post,stats):
                for m in ('correct','false_alarm'):
                    n = pre[m][1]
                    q = stats[m]
                    self.assertEqual(n,post[m][1])
                    self.assertEqual(n,q['n'])
                    self.assertEqual(post[m][0]-pre[m][0],q['gain']-q['lost'])
                    self.assertTrue(0<=q['gain']<=n-pre[m][0] and 0<=q['lost']<=pre[m][0])
                    self.assertTrue(0<q['people']<=g['people'])
                    self.assertAlmostEqual(q['delta_pp'],100*(post[m][0]-pre[m][0])/n,places=4)
                    lo,hi=q['interval_pp']
                    self.assertTrue(-100<=lo<=hi<=100)
            for arm,block in g['full_to_masked'].items():
                q=g['scores'][arm]
                check_pair(q['full'],q['masked'],block)
            for arms,block in g['comparisons'].items():
                old,new=arms.split('_')
                for k in a.METHODS:
                    check_pair(g['scores'][old][k],g['scores'][new][k],block[k])
