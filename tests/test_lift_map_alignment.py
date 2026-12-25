import shutil
import subprocess
import unittest
from lift_inertial import review
from lift_map import align


class TestAligned(unittest.TestCase):
    def test_unchanged_comparison(self):
        doc=review.read(align.REPORT)
        align.verify(doc)
        doc['outcomes']['baseline']['ideal']['arrived']+=1
        with self.assertRaises(ValueError):
            align.verify(doc)

    def test_reversed_stale_or_contradictory_evidence(self):
        v=review.read(align.REPORT)['outcomes']['guarded']
        for n,r in v['carry'].items():
            self.assertEqual(r['opens'],0,n)
        for name in ('wrongXY','wrongFloor','stale'):
            self.assertEqual(v['falseEarly'][name]['opens'],0)
        self.assertGreater(v['falseEarly']['bothWrong']['opens'],0)

    def test_interface_results_are_not_field_measures(self):
        doc=review.read(align.REPORT)
        doc['synthetic_positions']=False
        with self.assertRaises(ValueError):
            align.verify(doc)

    @unittest.skipUnless(shutil.which('node'),'Node not present')
    def test_regression_suite(self):
        p=subprocess.run(['node','--test',str(align.HERE/'aligned.test.mjs')],
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        self.assertEqual(p.returncode,0,p.stdout.decode('utf8','replace'))
