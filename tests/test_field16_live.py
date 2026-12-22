import tempfile
from pathlib import Path
import unittest
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from field16 import portable,online,sequence,model,damping


class Live(unittest.TestCase):
    def test_numerical_tree_encoding(self):
        rng = np.random.default_rng(1123)
        x = rng.normal(size=(600,9))
        y = (abs(x[:,1]+x[:,3])<.7).astype(float)
        net = HistGradientBoostingRegressor(max_leaf_nodes=8,max_iter=15,random_state=41).fit(x,y)
        with tempfile.TemporaryDirectory() as stage:
            file = Path(stage)/'tree.npz'
            portable.Trees.encode(net).write(file)
            loaded = portable.Trees.read(file)
            np.testing.assert_allclose(loaded.predict(x),net.predict(x),rtol=0,atol=1.e-12)
            with self.assertRaises(ValueError):
                loaded.predict(np.full((4,9),np.nan))
            loaded.right[0,0] = 999999
            loaded.write(file)
            with self.assertRaises(ValueError):
                portable.Trees.read(file)

    def test_immediate_true_reversal_and_stream_reset(self):
        v = np.r_[np.full(11,.5j),np.full(11,-.5j)]
        view = np.c_[np.zeros(len(v)),v.cumsum().imag,np.zeros(len(v))]
        np.testing.assert_allclose(view,damping.render(view,v))
        view[9] = np.nan
        np.testing.assert_allclose(view,damping.render(view,v),equal_nan=True)

    def test_stream_bounds_and_level(self):
        trail = sequence.Trail(np.arange(1),np.zeros((1,11,3)),np.zeros((1,11),complex),np.ones(1))
        bank = model.Reference(trail,np.array([3j]),np.array([1]))
        stream = online.Stream(bank,None)
        for k in range(100):
            r = stream.tick(np.ones(6),.5j,.5j,.5,.5j,np.array([0.,.5*k,0.]),np.inf)
            self.assertEqual(r[2],0.)
        self.assertEqual(len(stream.recent),80)
        self.assertEqual(len(stream.peaks),19)
        stream.tick(np.ones(6),.5j,.5j,.5,.5j,np.array([0.,50.,1.]),np.inf)
        self.assertEqual(len(stream.peaks),1)
        self.assertTrue(np.isnan(stream.tick(np.ones(6),.5j,.5j,.5,.5j,np.full(3,np.nan),np.inf)).all())


if __name__=='__main__':
    unittest.main()
