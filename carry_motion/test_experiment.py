"""No archive needed. Run with python -B carry_motion/test_experiment.py."""
import sys,unittest,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import experiment as e
import numpy as np

class TestCarryTransfer(unittest.TestCase):
    def test_development_only(self):
        with self.assertRaises(ValueError):e.read('unavailable')
        self.assertFalse(set(e.fetch.SPLITS['train'])&set(e.fetch.SPLITS['val']))

    def test_selection(self):
        cat=e.category
        self.assertIsNone(cat('conbination_scene'))
        self.assertFalse(e.selected(cat('hand_bag'),'fast','hand'))
        for tag in e.POCKET:
            self.assertTrue(e.selected(cat(tag),'normal','pocket'))
            self.assertTrue(e.selected(cat(tag),'fast','pocket_fast'))
            self.assertFalse(e.selected(cat(tag),'normal','pocket_fast'))
        for key in ('hand','hand_fast','fast'):
            self.assertTrue(e.selected(cat('hand_hold'),'fast',key))
        self.assertFalse(e.selected(cat('waving_arm'),'normal','hand'))

    def test_no_cross_session_block(self):
        rows=[(None,None,None,None,np.ones(n)) for n in [14,19]]
        out=e.evaluate(rows,np.r_[np.ones(10),np.zeros(4),np.ones(10)*2,np.zeros(9)])
        self.assertEqual(out['blocks_10s'],2)
        self.assertEqual(out['block_10s_mae_m'],5.)
        labels=np.array([.499,.5,1.,1.5])
        self.assertEqual([r['seconds'] for r in e.bands(labels,labels).values()],[1,1,1,1])

    def test_numeric_runtime_and_future(self):
        t=np.arange(801)/200
        raw=np.random.default_rng(e.SEED).normal(size=(len(t),6))
        raw[:,2]+=9.80665
        x,ok=e.motion.bins(t,raw,[1.,2.,3.,4.])
        short,short_ok=e.motion.bins(t[t<=2.],raw[t<=2.],[1.,2.])
        self.assertTrue(ok.all() and short_ok.all())
        np.testing.assert_array_equal(x[:2],short)
        model=json.loads((e.HERE/'full.json').read_text())
        signal=e.motion.signals(x)
        expected=e.motion.predict(signal,model)
        pred=e.predict(e.motion.features(e.motion.signals(short)),model['members'][0])
        np.testing.assert_allclose(pred,expected[:2],atol=1e-5)
        self.assertTrue(np.isfinite(expected).all())

    def test_result_accounting(self):
        ans=json.loads((e.HERE/'results.json').read_text())
        self.assertEqual(ans['shared_people']+ans['shared_aligned_imu_blocks_800'],0)
        for m in ans['ablation'].values():
            self.assertEqual(m['matched_windows'],m['train_after_exclusion']['seconds'])
            self.assertGreater(m['matched_condition_windows'],0)
            for key in ['all','matched','excluded']:
                self.assertEqual(m['validation']['seconds'],m[key]['seconds'])
        for band in ans['speed_bins'].values():
            self.assertEqual(sum(d['seconds'] for d in band.values()),ans['validation']['seconds'])

    def test_lock(self):
        for file,sha in json.loads((e.HERE/'lock.json').read_text()).items():
            self.assertEqual(hashlib.sha256((e.HERE/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)

if __name__=='__main__':unittest.main()
