"""Aggregate contracts and metering regressions, no sensor files required."""
import json
import unittest
from subprocess import run

import numpy as np

from .raw_stream import HERE,read,play
from .seal import METHODS,packet,version
from .score import events,runs,changing
from ..lift_imu_evidence.detector import Bin


class Meter(unittest.TestCase):
    def test_events(self):
        group=[dict(truth=-1,v=np.array([[1,2,3,0,0]],dtype=int)),
               dict(truth=1,v=np.array([[1,1,0,0,1]],dtype=int))]
        a=events(group,lambda r:r['v'],True)
        self.assertEqual(a['correctOnly'],[1,2,0,0,1])
        self.assertEqual(a['silent'],[0,0,1,2,1])
        self.assertEqual(a['opposite'],[1,0,1,0,0])

    def test_gaps(self):
        mask=np.array([[1,1],[0,1],[1,1],[1,0],[0,1]],dtype=bool)
        self.assertEqual(runs(mask).tolist(),[2,3])
        self.assertEqual(runs(mask[:0]).tolist(),[0,0])

    def test_pressure_gap(self):
        p=np.array([1000.,np.nan,999.,999.,998.])
        v=np.ones((len(p),len(METHODS)),dtype=complex)
        v[-1,-1]=0.
        result=changing([dict(p=p,v=v)])
        self.assertEqual(result['activeTicks'],1)
        self.assertEqual(result['allZero'],[0,0,0,0,1])

    def test_serialised_input(self):
        sample=Bin(9.81,.08,.04,np.nan)
        frame=[.5,'moving',.2,0.,True,0,'omitted']
        a=packet([frame],[sample,sample])
        self.assertIsNone(a[0][-1][-1][-1])
        self.assertNotIn('omitted',json.dumps(a,allow_nan=False))


class Fixed(unittest.TestCase):
    def test_model_transport(self):
        run(['node','--v8-pool-size=1',str(HERE/'phone_smoke.mjs'),str(play.PACE)],check=True)

    def test_locks(self):
        source=read(HERE/'source.json')
        seal=read(HERE/'lock.json')
        summary=read(HERE/'results.json')
        self.assertEqual(seal['files'],version())
        for k,v in source['files'].items():
            self.assertEqual(play.digest(HERE/k),v)
        self.assertEqual(source['streams'],24)
        self.assertEqual(seal['prefixChecks'],24)
        self.assertEqual(sum(s['count'] for s in seal['geometry']),36)
        self.assertEqual(summary['scoring'],play.digest(HERE/'score.py'))
        self.assertTrue(summary['developmentOnly'])
        self.assertFalse(summary['independentTrial'] or summary['fieldValidation'] or summary['deployed'])

    def test_controls(self):
        q=read(HERE/'results.json')['measured']
        prior=read(HERE.parent/'brake_branch'/'report.json')['result']
        for key in ('lift','adjacent','stairs'):
            self.assertEqual(q[key]['intervals'],prior[key]['intervals'])
            self.assertEqual(q[key]['ticks'],prior[key]['frames'])
            self.assertEqual(q[key]['meanChordError'][0],prior[key]['meanDistanceErrorMetres'][0])
        self.assertEqual(q['nonLift']['intervals'],4124)
        self.assertEqual(q['withPressure']['intervals'],18)
        self.assertEqual(q['lift']['intervals'],24)
        self.assertEqual(q['nonLift']['ticks'],sum(q[k]['ticks'] for k in
            ('stairs','adjacent','cart','walkAndOther')))

    def test_denominators(self):
        q=read(HERE/'results.json')['measured']
        for row in q.values():
            self.assertEqual(row['removedMetres'][0],0)
            self.assertEqual(row['changedIntervals'][0],0)
            self.assertTrue(all(x>=0 for x in row['removedMetres']))
            self.assertTrue(all(x<=row['validPressureTicks'] for x in row['suppressedTicks']))
            self.assertTrue(all(x<=row['pressureIntervals'] for x in row['stable']['triggered']))
            for stage in ('sweep','stable','eitherMap'):
                for a,b in zip(row[stage]['silent'],row[stage]['triggered'],strict=True):
                    self.assertEqual(a+b,row['intervals'])

    def test_hardware_regression(self):
        q=read(HERE/'results.json')
        lift=q['measured']['lift']
        self.assertEqual(lift['changing']['activeTicks'],156)
        self.assertEqual(lift['changing']['movingTicks'],[128,81,57,25,53])
        self.assertEqual(lift['stable']['correctOnly'],[0,2,1,18,11])
        self.assertEqual(lift['eitherMap']['correctOnly'],[0,0,0,3,1])
        self.assertEqual(q['measured']['nonLift']['stable']['triggered'],[0,0,5,0,0])
        self.assertEqual(q['syntheticPressureNonLift']['up']['stable']['triggered'],[9,19,10,38,10])
        self.assertEqual(q['syntheticPressureNonLift']['down']['stable']['triggered'],[10,23,71,40,24])
        bounds=read(HERE/'bounds.json')
        self.assertEqual(bounds['script'],play.digest(HERE/'bounds.py'))
        self.assertEqual(bounds['source'],play.digest(HERE/'results.json'))

    def test_portable_counts(self):
        def visit(x):
            if isinstance(x,list):
                self.assertLessEqual(len(x),100)
                for v in x:
                    visit(v)
            if isinstance(x,dict):
                for v in x.values():
                    visit(v)
        files=list(HERE.glob('*.json'))
        self.assertLess(sum(f.stat().st_size for f in files),500000)
        for f in files:
            visit(read(f))


if __name__=='__main__':
    unittest.main()
