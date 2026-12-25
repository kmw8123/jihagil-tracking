import shutil
import subprocess
import unittest
from lift_inertial import review
from lift_map import run, timing, trace


class TestMapLift(unittest.TestCase):
    def test_catalog_and_subject_accounting(self):
        doc=review.read(run.REPORT)
        run.verify(doc)
        doc['all']['up']['combined']['arrived']+=1
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_not_a_measured_walk(self):
        doc=review.read(run.REPORT)
        doc['field_walks']=943
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_synthetic_positions_are_never_credited(self):
        doc=review.read(run.REPORT)
        doc['synthetic_positions']=False
        with self.assertRaises(ValueError):
            run.verify(doc)

    def test_no_stale_direction_reuse(self):
        data=review.read(timing.REPORT)
        timing.verify(data)
        for key in ('leave','opposite','missing','wait5','wait8','wait30'):
            self.assertEqual(data['carry'][key]['opens'],0)
        self.assertEqual(data['carry']['short2']['opens'],114)

    def test_measurement_clock_and_hypothetical_end_remain_separate(self):
        doc=review.read(trace.REPORT)
        trace.verify(doc)
        doc['field_walks']=125
        with self.assertRaises(ValueError):
            trace.verify(doc)

    def test_single_landing_is_sufficient_to_reproduce_hold_count(self):
        report=review.read(run.REPORT)
        doc=review.read(timing.REPORT)
        timing.verify(doc)
        totals=report['all']
        self.assertEqual(doc['ideal']['arrived'],sum(totals[k]['combined']['arrived'] for k in ('up','down')))
        self.assertEqual(doc['repeated']['arrived'],report['total']['mixedArrived'])
        self.assertEqual(doc['offset']['-0.5']['sourceObserved'],0)

    @unittest.skipUnless(shutil.which('node'),'Node not installed')
    def test_script(self):
        p=subprocess.run(['node','--test',str(run.HERE/'adapter.test.mjs')],stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT,timeout=60)
        self.assertEqual(p.returncode,0,p.stdout.decode('utf8','replace'))
