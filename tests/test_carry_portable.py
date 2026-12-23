"""No real recordings needed. Exercise the compact tree interpreter on synthetic data."""
import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from carry_pressure import export as e


class NumericOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(74001)
        cls.x = rng.random((60,36))
        cls.x[:,[0,12,24]] = 1
        cls.y = np.arange(60)%5
        cls.forest,_ = e.a.fit('augmented',cls.x,cls.y)
        cls.b,cls.info = e.package(cls.forest)

    def test_fixed_layout(self):
        magic,ver,k,n,l,q,cols,c = struct.unpack_from('<8I',self.b)
        self.assertEqual((magic,ver,k,cols,c),(0x3150474a,1,128,36,5))
        self.assertEqual(2*l-k,n)
        self.assertEqual(len(self.b),32+k*4+n*12+q*40)
        self.assertEqual(self.info['sha256'],hashlib.sha256(self.b).hexdigest())

    def test_destination_is_private_and_new(self):
        with self.assertRaises(ValueError):
            e.write_weights(e.HERE/'blocked.bin',self.b)
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'demo.bin'
            e.write_weights(f,self.b)
            self.assertEqual(f.read_bytes(),self.b)
            with self.assertRaises(ValueError):
                e.write_weights(f,self.b)

    @unittest.skipUnless(shutil.which('node'), 'Node is not installed')
    def test_portable(self):
        with e.node(self.b,self.info) as call:
            rows = call(frame=e.encode(self.x))
        for j,x in enumerate([self.x,e.a.mask(self.x)],1):
            probs = np.asarray([v[j] for v in rows])
            np.testing.assert_allclose(probs[:,1:],self.forest.predict_proba(x),rtol=0.,atol=1.e-12)
            np.testing.assert_array_equal(probs[:,0],self.forest.predict(x))

    @unittest.skipUnless(shutil.which('node'), 'Node is not installed')
    def test_device_api(self):
        subprocess.run(['node','--test',str(e.HERE/'mobile.test.mjs')],check=True,
                       stdout=subprocess.PIPE,stderr=subprocess.PIPE)


class Published(unittest.TestCase):
    def test_parity(self):
        report = json.loads(e.REPORT.read_text('utf8'))
        ref = json.loads((e.HERE/'report.json').read_text('utf8'))
        self.assertEqual(report['source'],e.source())
        self.assertEqual(report['forest'],ref['models']['augmented'])
        self.assertEqual(report['participants'],21)
        pack = report['package']
        self.assertEqual(pack['nodes'],2*pack['leaves']-128)
        self.assertEqual(pack['bytes'],544+12*pack['nodes']+40*pack['unique_outputs'])
        self.assertEqual(len(pack['sha256']),64)
        for key in ('features','sensors'):
            block = report[key]
            self.assertEqual(block['records'],943)
            self.assertTrue(0.<=block['max_feature_delta']<1.e-10)
            self.assertEqual(block['changed_float32_rows'],0)
            self.assertEqual(set(block['results']),{'full','masked'})
            for mode,row in block['results'].items():
                self.assertLessEqual(row['max_model_delta'],1.e-12)
                self.assertEqual(row['disagreements'],0)
                self.assertLessEqual(row['max_delta'],1.e-12)
                self.assertEqual(row['counts'],ref['groups']['all']['scores']['augmented'][mode])
