import hashlib,json,unittest
import numpy as np
from floorflow import model,v2
from recovery.guard import guarded

class TestTurningFlow(unittest.TestCase):
    def test_no_stage_without_independent_turn(self):
        p=np.tile([0,0,1.],(100,1))
        valid=np.ones(len(p),bool)
        t=np.zeros(len(p))
        def path():return v2.decode(p,valid,-1,[-1,1,2,3],t,.65,7,1.6)
        self.assertTrue(np.all(path()==-1))
        t[1:6]=.5
        self.assertEqual(path()[-1],1)
        t[25:30]=.5
        self.assertEqual(path()[-1],2)
        self.assertTrue(np.all(np.diff(np.flatnonzero(np.diff(path())))>=24))
        valid[10:12]=False
        self.assertEqual(path()[-1],1)

    def test_future_pressure_lock(self):
        rng=np.random.default_rng(7081)
        o=dict(t=np.arange(1,121)/2,turn=rng.normal(size=120),X=rng.normal(size=(120,88)),
               valid=np.ones(120,bool),p=np.full(121,np.nan))
        g=dict(levels=np.array([-1,0,1]),height=4.)
        def infer(q):return v2.infer({},q,np.zeros(4),g,None)
        y=infer(o)
        o['X'][:,86:]=np.nan
        o['p'][1:]=999.
        np.testing.assert_array_equal(y,infer(o))
        short={k:v[:65+(k=='p')] for k,v in o.items()}
        np.testing.assert_array_equal(y[:65],infer(short))
        o['p'][0]=1000.
        np.testing.assert_array_equal(infer(o),guarded(o,g,0)[:,1])

    def test_lock(self):
        for f,sha in json.loads((model.HERE/'lock_v2.json').read_text()).items():
            self.assertEqual(hashlib.sha256((model.HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),sha)

if __name__=='__main__':unittest.main()
