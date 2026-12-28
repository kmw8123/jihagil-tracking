import unittest
import numpy as np
from .audit import CELL,LIMIT,HERE,point,local_raster,nearest_source,pixel_index,v


class RasterChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v.leg.cv2.setNumThreads(1)

    def test_pixel_centre_with_rotation_and_anisotropy(self):
        frame=np.array([[13.,-18.],[-18.,-12.8],[132.,92.]])
        meta,warp=v.grid(frame,(181,251))
        origin,rot,w,h=meta
        self.assertAlmostEqual(abs(rot),1.)
        for z in [0j,1.1+.9j,-1.2+.34j]:
            dest=np.r_[pixel_index(meta,z)-.5,1]
            np.testing.assert_allclose(dest@warp.T,np.r_[z.real,z.imag,1]@frame,atol=1.e-11)

    def test_axes_and_edges(self):
        values=np.arange(49).reshape(7,7)*.01
        meta=(0j,1+0j,7,7)
        d=({0:values},{0:meta},{})
        self.assertEqual(local_raster(d,0,CELL+1j*CELL)[0],values[2,4])
        self.assertEqual(local_raster(d,0,-4*CELL)[0],-.6)
        self.assertEqual(local_raster(d,0,4*CELL*1j)[0],-.6)

    def test_ink_subpixel_threshold(self):
        img=np.full((120,120),255,np.uint8)
        img[60,60]=203
        img[60,61]=204
        axes=np.diag([20.,-20.])
        d,gray,thick=nearest_source(img,np.array([61.5,60]),axes)
        self.assertEqual(gray,203)
        self.assertFalse(thick)
        self.assertAlmostEqual(d,1.5/20.)
        img[50:70,50:70]=201
        self.assertTrue(nearest_source(img,np.array([61.,60.]),axes)[2])

    def test_penalty_is_open_interval(self):
        layer=np.full((5,5),LIMIT)
        meta=(0j,1+0j,5,5)
        d=({0:layer},{0:meta},{})
        self.assertEqual(local_raster(d,0,0j),(LIMIT,False,True))
        layer[1,1]=0
        self.assertEqual(local_raster(d,0,0j),(LIMIT,True,True))

    def test_frozen_data(self):
        report=v.p.read(HERE/'summary.json')
        self.assertEqual(report['lock'],v.p.sha(HERE/'lock.json'))
        m=report['groups']['scored']
        self.assertEqual((m['points'],m['outside'],m['ink'],m['penalty']),(83,0,0,14))
        self.assertEqual(m['penalty'],m['grid_only']+m['both'])
        self.assertEqual(m['original_penalty'],m['original_only']+m['both'])
        self.assertLessEqual(m['max_lookup_displacement_m'],CELL/np.sqrt(2)+1.e-5)
        self.assertLess(report['registration']['max_fiducial_residual_m'],.01)
        self.assertTrue(all(q['alpha_range']==[255,255] for q in report['registration']['clean']))
