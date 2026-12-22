"""Regression checks for the single high-distance weighting trial."""
from pathlib import Path
import sys,unittest,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import weighted as w
import numpy as np
e=w.e

class TestImportance(unittest.TestCase):
    def test_training_weights(self):
        a=w.importance(np.array([0.,1.,1.25,1.50,3.]))
        np.testing.assert_allclose(a/a[0],[1.,1.,2.,3.,3.])
        self.assertAlmostEqual(a.mean(),1.)
        for x in [np.array([-1.]),np.array([np.nan]),np.array([])]:
            with self.assertRaises(ValueError):w.importance(x)

    def test_constant_weight_same_model(self):
        rng=np.random.default_rng(e.SEED)
        x=rng.standard_normal((256,12)).astype(np.float32)
        y=rng.uniform(.1,.95,256).astype(np.float32)
        with e.threadpool_limits(limits=1):
            a=e.predict(x,e.fit(x,y))
            b=e.predict(x,w.train_weighted(x,y))
        np.testing.assert_allclose(a,b,atol=1e-5)

    def test_same_observations(self):
        r=json.loads((e.HERE/'weighted_results.json').read_text())
        s=json.loads((e.HERE/'results.json').read_text())
        self.assertEqual(r['baseline']['all'],s['all'])
        for k in ('high','remaining','all','hand_fast','fast'):
            self.assertEqual(r['baseline'][k]['seconds'],r['weighted'][k]['seconds'])
            self.assertEqual(r['baseline'][k]['true_mean_m'],r['weighted'][k]['true_mean_m'])
        self.assertEqual(r['weighted']['high']['seconds']+r['weighted']['remaining']['seconds'],
                         r['validation']['seconds'])

    def test_frozen_reports(self):
        for f,sha in json.loads((e.HERE/'weighted_lock.json').read_text()).items():
            self.assertEqual(hashlib.sha256((e.HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)

if __name__=='__main__':unittest.main()
