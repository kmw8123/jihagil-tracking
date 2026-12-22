import unittest
from pathlib import Path
import hashlib,json
import numpy as np
from floorflow import model
from recovery.guard import guarded

class TestFloorflow(unittest.TestCase):
    def route(self,code,valid=None,start=10):
        p=np.eye(3)[np.array(list(map(int,code)))]
        if valid is None:valid=np.ones(len(code),bool)
        return model.decode(p,valid,start,np.array([-1,10,30,40]),threshold=.6,seconds=6)

    def test_no_rapid_jumps(self):
        self.assertTrue(np.all(self.route('2'*9+'1'*30)==10))
        path=self.route('2'*100)
        self.assertEqual(path[-1],30)
        self.assertEqual(np.count_nonzero(np.diff(path)),1)
        path=self.route('2'*25+'1'*15+'2'*30+'1'*12+'0'*25)
        self.assertEqual(path[-1],30)
        jumps=np.flatnonzero(np.diff(path))
        np.testing.assert_array_equal(path[jumps+1],[30,40,30])
        self.assertTrue(np.all(np.diff(jumps)>=24))

    def test_missing_motion_does_not_unlock(self):
        valid=np.ones(100,bool)
        valid[30:55]=False
        self.assertEqual(self.route('2'*100,valid)[-1],30)
        self.assertEqual(self.route('0'*100,start=-1)[-1],-1)
        self.assertEqual(self.route('2'*100,start=40)[-1],40)

    def observation(self):
        rng=np.random.default_rng(7081)
        return dict(t=np.arange(1,121)/2,turn=rng.normal(size=120),
          X=rng.normal(size=(120,88)),valid=np.ones(120,bool),p=np.full(121,np.nan))

    def test_no_future_or_pressure_features(self):
        o=self.observation()
        g=dict(levels=np.array([-1,0,1]),height=4.)
        start=np.zeros(4)
        path=model.infer({},o,start,g,None)
        short={k:v[:60+(k=='p')] for k,v in o.items()}
        np.testing.assert_allclose(model.inputs(short),model.inputs(o)[:60])
        np.testing.assert_array_equal(model.infer({},short,start,g,None),path[:60])
        old=model.inputs(o)
        o['p'][1:]=1000.
        o['X'][:,86:]=np.nan
        np.testing.assert_array_equal(model.inputs(o),old)
        np.testing.assert_array_equal(model.infer({},o,start,g,None),path)

    def test_pressure_baseline(self):
        o=self.observation()
        o['p']=np.linspace(1000.,999.,121)
        g=dict(levels=np.array([-1,0,1,2]),height=4.)
        np.testing.assert_array_equal(model.infer({},o,np.zeros(4),g,None),guarded(o,g,0)[:,1])

    def test_lock(self):
        for file,sha in json.loads((model.HERE/'lock.json').read_text()).items():
            self.assertEqual(hashlib.sha256((model.HERE/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)

if __name__=='__main__':unittest.main()
