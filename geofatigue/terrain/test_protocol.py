import unittest,json
import numpy as np
from . import fit,recover
from .. import manifest as m

class Protocol(unittest.TestCase):
    def test_clock_reversal_never_reorders(self):
        t=np.array([0,.1,.2,.05,.06,.2,.25,.3])
        a=np.arange(24).astype(float).reshape(-1,3)
        p=np.arange(8).astype(float)
        times,imu,h,count=recover.reject_late(t,a,p)
        self.assertEqual(count,2)
        np.testing.assert_equal(times,np.array([0,.1,.2,.2,.25,.3]))
        self.assertTrue(np.isnan(imu[3]).all() and np.isnan(h[3]))
        np.testing.assert_equal(imu[:3],a[:3])
        np.testing.assert_equal(h[4:],p[-2:])

    def test_validation(self):
        lock=fit.verify_lock()
        v=json.loads((fit.HERE/'validation.json').read_text('utf8'))
        self.assertEqual(v['training_sha256'],m.digest(lock))
        self.assertEqual((lock['train']['people'],v['samples']['people']),(23,8))
        self.assertFalse(v['field_verified'] or v['held_out_opened'])
        for row in v['scores'].values():
            table=np.array(row['confusion'])
            self.assertEqual(table.shape,(3,4))
            self.assertEqual(np.sum(table),v['samples']['windows'])
            self.assertEqual(np.trace(table),row['hits'])
            self.assertEqual(table[:,3].sum(),row['missing'])
            self.assertAlmostEqual(np.mean(row['by_class']),row['balanced'])
