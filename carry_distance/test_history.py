"""Checks for causal history inference without the sensor caches."""
from . import history
import unittest,hashlib,json
import numpy as np


class TestHistory(unittest.TestCase):
    def test_history_range(self):
        x=np.arange(20*120,dtype='f4').reshape(20,120)
        z=history.contextual(x)
        np.testing.assert_allclose(history.contextual(x[:10]),z[:10])
        self.assertEqual(z[0,120],x[0,6])
        self.assertEqual(z[15,120],x[8:16,6].mean())
        self.assertAlmostEqual(z[15,-12],x[8:16,6].std(),places=4)

    def test_history_causality(self):
        t=np.arange(1501)/100
        a=np.random.default_rng(9).normal(size=(len(t),6))
        a[:,2]+=9.80665
        u=np.c_[t,a]
        q=history.distance(u,np.arange(1,16))
        clipped=history.distance(u[:1001],np.array([1.,4.,10.]))
        np.testing.assert_allclose(q[[0,3,9]],clipped,atol=1e-5)
        with self.assertRaises(ValueError):history.distance(u,np.array([1.5]))

    def test_lock(self):
        root=history.model.HERE
        for name,sha in json.loads((root/'history_lock.json').read_text()).items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)
        old=json.loads((root/'results.json').read_text())
        new=json.loads((root/'history_results.json').read_text())
        for k in ('training_fit','wu_development','ox_transfer'):
            for name,g in new[k].items():
                for width,stats in g['ensemble'].items():
                    self.assertEqual(stats['n'],old[k][name]['per_second']['ensemble'][width]['n'])


if __name__=='__main__':unittest.main()
