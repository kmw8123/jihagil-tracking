import json
from pathlib import Path
from hashlib import sha256
import unittest
import numpy as np
from pace_blend.model import Blend, target, block
from pace_blend.check import distance_ok, here


class Model:
    def __init__(self,value):
        self.value=value

    def predict(self,x):
        return np.broadcast_to(self.value,(len(x),))


class BlendTest(unittest.TestCase):
    def test_equal_experts(self):
        x=np.zeros((4,24))
        blend=Blend(Model(.7),Model(.7),Model([1,0,1,-.5]))
        np.testing.assert_allclose(blend.predict(x),.7)
        z=np.zeros((4,27))
        t,w=target(z,np.ones(4),np.ones(4))
        self.assertTrue(np.isfinite(t).all())
        self.assertTrue((w>0).all())
        np.testing.assert_allclose(t,0.)

    def test_convex_bounds(self):
        x=np.zeros((4,24))
        blend=Blend(Model(1.5),Model(.5),Model([-1,.2,.75,2.]))
        np.testing.assert_allclose(blend.predict(x),[.5,.7,1.25,1.5])

    def test_groups(self):
        groups=[(np.full((i+1,24),i),np.full(i+1,i),np.ones(i+1)/(i+1)) for i in range(8)]
        split=np.arange(8)%4
        for k in range(4):
            _,a,w=block(groups,split!=k)
            _,b,v=block(groups,split==k)
            self.assertFalse(set(a)&set(b))
            self.assertAlmostEqual(w.sum(),1)
            self.assertAlmostEqual(v.sum(),1)
            self.assertAlmostEqual(v[b==k].sum(),.5)

    def test_frozen_controls(self):
        r=json.loads((here/'distance.json').read_text('utf8'))
        for name,digest in r['sources'].items():
            self.assertEqual(sha256((here/name).read_text("utf8").encode()).hexdigest(),digest)
        old=json.loads((here/'../pace_transfer/distance.json').read_text('utf8'))
        self.assertEqual(old['weights'],r['inputs'])
        for name in ('original','joint'):
            self.assertEqual(r['scores'][name],old['scores'][name])
        a,b=r['scores']['joint'],r['scores']['blend']
        self.assertEqual(b['all']['10']['walks'],26)
        self.assertFalse(distance_ok(a,b))
        self.assertFalse(r['distancePassed'])
        self.assertGreater(b['all']['10']['macroMAE'],a['all']['10']['macroMAE'])
        self.assertLess(b['hand-fast']['10']['macroMAE'],a['hand-fast']['10']['macroMAE'])
