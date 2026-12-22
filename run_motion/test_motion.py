"""Offline regression suite. Does not access the sensor archives or external cache."""
import hashlib,json,sys,unittest
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import speed,modes,time_audit
from source import Oxford,FILES
import numpy as np

class TestMotion(unittest.TestCase):
    def test_scope(self):
        ox=Oxford.__new__(Oxford)
        ox.allowed=set(FILES)
        with self.assertRaises(ValueError):ox.pairs('unlisted')
        with self.assertRaises(ValueError):ox.read('pocket/extra.csv')
        with self.assertRaises(ValueError):modes.get('other')

    def test_labels_and_blocks(self):
        x=np.arange(251)/100
        np.testing.assert_allclose(speed.reference(np.c_[3*x,4*x]),[5.,5.])
        v=np.r_[np.linspace(0,1,51),np.linspace(.98,0,50)]
        np.testing.assert_allclose(speed.reference(np.c_[v,v*0]),[2.])
        np.testing.assert_allclose(speed.blocks([np.ones(19),np.ones(11)*2]),[10.,20.])
        with self.assertRaises(ValueError):speed.reference(np.full((101,2),np.nan))

    def test_sensor_inputs(self):
        raw=np.zeros((300,16))
        raw[:,9]=-1.
        raw[:,5]=.1
        u=speed.sensor(raw)
        np.testing.assert_allclose(u[0],[0.,0.,9.80665,0.,.1,0.])
        raw[:,[0,1,2,3,13,14,15]]=np.nan
        np.testing.assert_array_equal(speed.sensor(raw),u)

    def test_no_future(self):
        w=speed.weights()
        x=np.random.default_rng(812).normal(size=(701,6))
        x[:,2]+=9.80665
        short=speed.predict(x[:401],w)
        x[401:]=42.
        other=speed.predict(x,w)
        for name in w:np.testing.assert_allclose(short[name],other[name][:4],rtol=1e-4,atol=1e-5)

    def test_numerics(self):
        a=np.random.default_rng(814).normal(size=(201,16))
        a[:,0]=np.arange(201)/100
        r=time_audit.alignment(a[10:101],a)
        self.assertEqual(r['unique'],1)
        self.assertAlmostEqual(r['elapsed_difference'],.01)
        self.assertEqual(r['max_deviation'],0.)
        q=modes.measure(np.array([0,0,1]),np.array([0,-1,1]))
        self.assertEqual(q['matrix'],[[1,0,1],[0,1,0]])
        self.assertAlmostEqual(q['accuracy'],2/3)

    def test_summary(self):
        r=json.loads((HERE/'speed.json').read_text())
        for mode in ['running','handheld','pocket','pooled']:
            g=r[mode]['models']
            counts={q['all']['n'] for q in g.values()}
            self.assertEqual(len(counts),1)
            for q in g.values():
                self.assertEqual(q['high']['n']+q['remainder']['n'],q['all']['n'])
        for f,h in json.loads((HERE/'lock.json').read_text()).items():
            blob=(HERE/f).read_bytes()
            if not f.endswith('.npz'):blob=blob.replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(blob).hexdigest(),h)

if __name__=='__main__':unittest.main()
