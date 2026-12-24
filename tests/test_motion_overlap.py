"""No private measurements required."""
import unittest
from pathlib import Path
import numpy as np
from motion_overlap import read
from motion_overlap.audit import run
from motion_overlap.challenge import EXPECTED,classify,fixture
from motion_overlap.control import clip
from motion_overlap.scope import path
from motion_overlap.search import CHANNELS,TOL,checked,index,lookup
from motion_overlap.verify import validate
from motion_overlap.windows import Match,active


class MotionOverlap(unittest.TestCase):
    def test_hidden_shift_and_controls(self):
        for kind,expected in EXPECTED.items():
            for seed in (0,1):
                with self.subTest(kind=kind,seed=seed):
                    self.assertEqual(classify(*fixture(kind,seed)),expected)

    def test_boundary_offsets(self):
        first=Match(-1.,-1.,True)
        self.assertEqual(first.compatible(Match(-1.,-1.,True)),2)
        self.assertEqual(first.compatible(Match(-1.004,-1.004,True)),1)
        self.assertEqual(first.compatible(Match(-.995,-.995,True)),0)
        self.assertEqual(first.compatible(Match(-1.,-1.,False)),1)

    def test_grid_does_not_miss_tolerance_edges(self):
        rng=np.random.default_rng(28533)
        for key in CHANNELS:
            tol=TOL[key]
            samples=rng.integers(-6,7,(80,12))*tol*12
            samples[0]=0
            samples[1]=samples[0]
            probes=samples+tol*rng.choice([-1,1],samples.shape)
            i,j=lookup(index(samples,key),probes,key)
            diff=abs(probes[:,None]-samples).max(axis=-1)
            expected=set(zip(*np.nonzero(diff<=tol+1e-11),strict=True))
            self.assertTrue(expected<=set(zip(i,j,strict=True)))

    def test_activity_and_timestamp_density(self):
        record,_=fixture('shifted_interior',0)
        a=record['ACCE'][:400].copy()
        cuts=np.arange(0,401,50)
        self.assertTrue(active(a,cuts,'ACCE'))
        tied=a.copy()
        tied[:,0]=np.floor(a[:,0]*12)/12
        self.assertFalse(active(tied,cuts,'ACCE'))
        a[:150,1:]=0.
        self.assertFalse(active(a,cuts,'ACCE'))

    def test_same_split_and_cross_split_counts(self):
        a,b=fixture('shifted_interior',6)
        c,d=fixture('noisy_interior',8)
        groups={'train':[a.__getitem__,b.__getitem__],
                'validation':[c.__getitem__,d.__getitem__,a.__getitem__]}
        report=run(groups)
        counts=report['results']
        self.assertEqual(counts['train_train']['exact'],1)
        self.assertEqual(counts['validation_validation']['approximate'],1)
        self.assertEqual(counts['train_validation']['exact'],2)
        self.assertEqual(report['review'],4)

    def test_reject_bad_sources(self):
        for site,role,i in [('2019','test',0),('2022','validation',24),('2018','train',-1),
                            ('2024','train',0),('2020','train',True)]:
            with self.assertRaisesRegex(ValueError,'authorized'):
                path(Path(),site,role,i)
        with self.assertRaises(ValueError):
            run({'train':[],'test':[]})
        x=np.zeros((2,4))
        get=checked([lambda key:x])
        get(0,'ACCE')
        x[:,1]=4
        with self.assertRaisesRegex(ValueError,'changed'):
            get(0,'ACCE')
        for value in (np.ones((5,3)),np.empty((0,4)),np.array([[0,0,0,0],[-1,0,0,0]]),
                      np.array([[1,np.nan,0,0]])):
            with self.assertRaisesRegex(ValueError,'ordered'):
                checked([lambda key:value])(0,'ACCE')

    def test_control_requires_active_support(self):
        a,_=fixture('shifted_interior',7)
        for shift in (-921.456,523.537):
            self.assertEqual(classify(*clip(a,shift)),'exact')
        for v in a.values():
            v[:,1:]=0.
        self.assertIsNone(clip(a,-932.389))

    def test_public_report_only(self):
        report,synthetic=read('results'),read('synthetic')
        control=read('control')
        self.assertEqual(validate(report,synthetic,control)['pairs'],69751)
        report['results']['train_validation']['candidates']+=1
        with self.assertRaises(ValueError):
            validate(report,synthetic,control)


if __name__=='__main__':
    unittest.main()
