"""Synthetic checks only. No IPIN files, user coordinates or model weights required."""
import unittest
from unittest.mock import patch

import numpy as np

from wall_field import legacy


class DrawingTests(unittest.TestCase):
    def test_image_center_and_rotation(self):
        origin=np.array([5.,-1.])
        p=legacy._center(origin,(9,8),0.,.5)
        np.testing.assert_allclose(np.r_[origin,1.]@p,[3.5,4.])
        np.testing.assert_allclose([6.,0.,1.]@p,[5.5,2.])
        turned=legacy._center(origin,(9,8),-90.,.5)
        np.testing.assert_allclose([6.,0.,1.]@turned,[5.5,6.])

    def test_leave_one_out(self):
        pos=np.array([[-3.,2.],[4.,1.],[-9.,-3.],[5.,-11.],[8.,-10.]])
        expected=legacy._center(np.array([0.,0.]),(20,30),51.,1/22.5)
        marks=np.c_[pos,np.ones(5)]@expected
        actual,error=legacy._affine(pos,marks)
        np.testing.assert_allclose(actual,expected)
        self.assertLess(error,1.e-10)
        for bad in [marks[:,::-1],marks[[0,1,2,4,3]],marks*2,marks+np.eye(5,2)*10]:
            with self.assertRaises(ValueError):
                legacy._affine(pos,bad)

    def test_control_extraction(self):
        image=np.full((160,200),255,'u1')
        marked=image.copy()
        dots=np.array([[60,15],[150,55],[24,97],[105,136],[175,123]])
        for x,y in dots:
            marked[y:y+4,x:x+4]=0
            marked[y-10:y-4,x:x+9]=0
        np.testing.assert_allclose(legacy._dots(image,marked),dots+1.5)
        with self.assertRaises(ValueError):
            legacy._dots(image,image)
        marked[2:6,2:6]=0
        with self.assertRaises(ValueError):
            legacy._dots(image,marked)

    def test_border_ink_and_blank_regions(self):
        image=np.full((50,60,3),255,'u1')
        image[5:40,5:50]=0
        image[6:20,6:20]=255
        image[6:39,21:49]=255
        image[29,10]=255
        interior=legacy._interior(image,240,1.,300.)
        self.assertEqual(interior.dtype,bool)
        self.assertEqual(interior.sum(),14*14)
        self.assertTrue(interior[7,8])
        self.assertFalse(interior[6,20])
        self.assertFalse(interior[29,10])
        self.assertFalse(interior[2,2])
        self.assertFalse(interior[10,37])
        image[5,10]=255
        self.assertFalse(legacy._interior(image,240,1.,300.).any())

    def test_reject_inconsistent_grids(self):
        data={f'Floorplan_F0{i}_clean.pgw':bytes([i]) for i in range(3)}
        with self.assertRaises(ValueError):
            legacy._cnr_frame(data,np.zeros(2))

    def test_asset_guard(self):
        with patch.object(legacy,'ZipFile') as source:
            z=source.return_value.__enter__.return_value
            z.namelist.return_value=[]
            with self.assertRaises(ValueError):
                legacy._assets('2018')
            z.read.assert_not_called()
            folder,files,_=legacy.PLANS['2018']
            z.namelist.return_value=['2018_IPIN_Competition_Track03/02-Supplementary_Materials/'
                                     +folder+'/'+filename for filename in files]
            z.getinfo.return_value.file_size=3
            z.read.return_value=b'bad'
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                legacy._assets('2018')

    def test_reject_other_sites(self):
        with self.assertRaises(ValueError):
            legacy.rasters(2020,[0.,0.])
        with self.assertRaises(ValueError):
            legacy.rasters(2019,[np.nan,0.])
