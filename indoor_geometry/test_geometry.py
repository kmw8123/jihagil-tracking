"""Grid regressions use only invented unit squares, no real floor plans."""
import unittest,struct,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from indoor_geometry import extract,decode,raster

def square(lo,hi):
    q=np.array([[lo,lo],[hi,lo],[hi,hi],[lo,hi],[lo,lo]],dtype='<f8')
    return struct.pack('<I',len(q))+q.tobytes()

def polygon(*rings):return struct.pack('<BII',1,3,len(rings))+b''.join(rings)
def wrap(wkb):return b'\x80\x04B'+struct.pack('<I',len(wkb))+wkb+b'.'

class TestGrid(unittest.TestCase):
    def test_holes_and_islands(self):
        outer=polygon(square(0,10),square(2,8))
        inner=polygon(square(4,6))
        payload=struct.pack('<BII',1,6,2)+outer+inner
        shapes=decode(extract(wrap(payload)))
        for s in (.5,1.):
            g,o=raster(shapes,s)
            self.assertEqual(g.dtype,np.bool_)
            self.assertEqual(o,(-s,-s))
            self.assertEqual(int(g.sum()),int((100-36+4)/s**2))
            self.assertFalse(g[0].any())
            self.assertFalse(g[-1].any())
            self.assertFalse(g.flags.writeable)
            def point(x,y):return g[tuple(np.rint((np.array([x,y])-o)/s).astype(int))]
            self.assertTrue(point(1,1))
            self.assertFalse(point(3,3))
            self.assertTrue(point(5,5))

    def test_xy(self):
        ring=np.array([[-4.,6.],[-2.,6.],[-2.,11.],[-4.,11.],[-4.,6.]])
        g,o=raster([[ring]],.5)
        self.assertEqual(o,(-4.5,5.5))
        self.assertTrue(g[1,9])
        self.assertFalse(g[5,2])
        self.assertEqual(g.sum(),40)

    def test_bad_wkb(self):
        p=polygon(square(0,1))
        for bad in (p[:-1],p+b'.',b'',b'\x00'+p[1:],p[:9]+b'\xff'*4):
            with self.assertRaises(ValueError):decode(bad)
        with self.assertRaises(ValueError):extract(b'\x80\x04N.')

if __name__=='__main__':unittest.main()
