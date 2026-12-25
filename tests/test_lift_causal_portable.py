"""JS replay integrity without recording access or weight files."""
import unittest
import shutil
import subprocess
from lift_causal import compare,package
from lift_inertial import review


class Portable(unittest.TestCase):
    def test_decision_digest_and_counts(self):
        doc=review.read(compare.REPORT)
        compare.verify(doc)
        doc['summaries']['digest']='not the baseline'
        with self.assertRaises(ValueError):
            compare.verify(doc)

    def test_no_device_equivalence_claim(self):
        doc=review.read(compare.REPORT)
        doc['device_test']=True
        with self.assertRaises(ValueError):
            compare.verify(doc)

    def test_export_provenance(self):
        doc=review.read(package.META)
        here=package.HERE
        self.assertEqual(doc['plan'],review.stamp(here/'PORT_PLAN.md'))
        self.assertEqual(doc['source'],review.stamp(here/'package.py'))
        self.assertEqual(doc['pressure']['sha256'],package.PORTABLE['package']['sha256'])
        self.assertEqual(doc['original'],review.read(here/'freeze.json')['accelerometer'])
        code=(here/'portable.mjs').read_text('utf8')
        for name in ('inertial','pressure'):
            self.assertIn(doc[name]['sha256'],code)

    @unittest.skipUnless(shutil.which('node'),'Node not installed')
    def test_js_public_regression(self):
        proc=subprocess.run(['node','--test',str(package.HERE/'portable.test.mjs')],
                            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        self.assertEqual(proc.returncode,0,proc.stdout.decode('utf-8','replace'))
