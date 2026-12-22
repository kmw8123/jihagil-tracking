"""Synthetic regression tests. No archived trajectories required."""
import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import numpy as np
from azimuth import train
from azimuth.model import basis,corrected,NAMES,WEIGHTS
from tracking.attitude import propagate

class TestAzimuth(unittest.TestCase):
    def setUp(self):
        t=np.arange(0,30,.01)+.003
        self.raw={'ACCE':np.c_[t,np.sin(t),1+.2*np.cos(12*t),9.75+.3*np.sin(13*t)],
                  'GYRO':np.c_[t,.08*np.cos(t),.02*np.sin(t),.15*np.sin(.3*t)]}
        self.obs={'t':np.arange(2.5,29.,.5)}

    def test_prefix_and_inputs(self):
        all_turn,x=basis(self.raw,2.,self.obs)
        early=self.obs['t'][:19]
        short={k:z[z[:,0]<=early[-1]] for k,z in self.raw.items()}
        turn,y=basis(short,2.,{'t':early})
        np.testing.assert_allclose(turn,all_turn[:len(early)],atol=1e-9)
        np.testing.assert_allclose(y,x[:len(early)],atol=1e-9)
        with_truth={**self.raw,'POSI':np.full((1,4),np.nan),'GNSS':np.array([999.])}
        np.testing.assert_allclose(corrected(with_truth,2.,self.obs,experimental=True),
                                   corrected(self.raw,2.,self.obs,experimental=True))

    def test_design(self):
        turn,x=basis(self.raw,2.,self.obs)
        r=dict(turn=turn,X=x,start=np.array([0,17,34]),end=np.array([17,34,51]),
            ref=np.array([5.,8j,-3.]),speed=np.ones(len(turn)))
        H,y=train.design(r)
        self.assertEqual(H.shape,(3,len(NAMES)))
        rotated=dict(r,ref=r['ref']*np.exp(.5j))
        _,z=train.design(rotated)
        np.testing.assert_allclose(y,z,atol=1e-9)
        for j in range(len(NAMES)):
            _,dy=train.design(dict(r,turn=turn+x[:,j]*1e-5))
            np.testing.assert_allclose(train.wrap(y-dy)/1e-5,H[:,j],atol=1e-6)

    def test_default_choice(self):
        model=json.loads(WEIGHTS.read_text(encoding='utf8'))
        chosen=corrected(self.raw,2.,self.obs)
        if model['enabled']:
            expected=corrected(self.raw,2.,self.obs,experimental=True)
        else:
            expected=propagate(self.raw,2.,self.obs['t'])
        np.testing.assert_allclose(chosen,expected)
        self.assertTrue(np.isfinite(chosen).all())

    def test_gap(self):
        raw={k:v[v[:,0]<10.] for k,v in self.raw.items()}
        y=corrected(raw,2.,self.obs,experimental=True)
        np.testing.assert_allclose(y[self.obs['t']>11.],0.)

    def test_disallowed_split(self):
        with self.assertRaises(ValueError):train.loader('not-development',{})

if __name__=='__main__':unittest.main()
