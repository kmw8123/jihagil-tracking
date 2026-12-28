import unittest
from hashlib import sha256
import json
import numpy as np
from . import fit

def read(name):
    return json.loads((fit.HERE/name).read_text(encoding='utf8'))

class Supervision(unittest.TestCase):
    def test_partition(self):
        train=list(fit.jobs("train"))
        val=list(fit.jobs("validation"))
        self.assertEqual((len(train),len(val)),(36,46))
        self.assertFalse(set(train)&set(val))
        self.assertNotIn(('2022','train',64),train)
        with self.assertRaises(ValueError):list(fit.jobs("test"))
        with self.assertRaises(ValueError):fit.raw(("2020","validation",13))

    def test_turns_and_prefix(self):
        # 4m walked, 0m net. A return must not teach zero speed.
        a=np.array([[.5,0,1,0,1]]*4+[[-.5,0,1,0,1]]*4+[[1,0,1,0,1]]*2,float)
        y=np.array([[0,0,0,0],[4.01,0,0,1],[5,0,1/111320,1]])
        q=fit.chunks(y,a)
        self.assertEqual(q.original.tolist(),[0,2])
        self.assertEqual(fit.trainable(q).tolist(),[False,False])
        self.assertEqual(fit.run(q,[.5,0]).tolist(),[0j,1+0j])
        self.assertEqual(fit.metrics(q,[.5,0])['returning']['n'],1)
        self.assertEqual(fit.metrics(q,[.5,0])['sameFloor']['after']['mae'],0)
        # Preserve relative turns even without absolute starting heading.
        b=a.copy()
        b[:,1]=a[:,0];b[:,0]=0
        self.assertEqual(fit.metrics(q,[.5,0]),fit.metrics(fit.chunks(y,b),[.5,0]))

    def test_fit_recovers_constant_and_rejects_gap(self):
        y=np.array([[0,0,0,0],[4,0,3/111320,1],[8,0,6/111320,2]])
        a=np.array([[.5,0,1,0,1]]*8+[[.5,0,0,1,1]]*8,float)
        q=fit.chunks(y,a)
        self.assertTrue(fit.trainable(q).all())
        c=fit.learn({('2019','train',40):q},['2019'])
        np.testing.assert_allclose(c,[.25,.25],atol=.001)
        a[:2,4]=0
        self.assertEqual(fit.trainable(fit.chunks(y,a)).tolist(),[False,True])

    def test_pinned_models_and_denominators(self):
        f,v=read('fit.json'),read('validation.json')
        self.assertEqual(f['code'],fit.files())
        self.assertEqual(f['code'],v['code'])
        self.assertEqual(f['model'],v['model'])
        self.assertNotEqual(f['source'],v['source'])
        self.assertFalse(any(d[k] for d in (f,v) for k in ('fieldVerified','independent')))
        self.assertEqual(f['fit']['floorChange']['n'],288)
        self.assertEqual(f['fit']['eligible'],sum(q['eligible'] for q in f['siteHoldout'].values()))
        self.assertEqual(v['stairs']['floorChange']['n'],20)
        for name in ('floorChange','sameFloor'):
            self.assertEqual(v['all'][name]['n'],sum(q[name]['n'] for q in v['years'].values()))
        if fit.WEIGHTS.exists():
            self.assertEqual(f['model'],sha256(fit.WEIGHTS.read_bytes()).hexdigest())
