import unittest
import numpy as np
from metro_pose import align
from metro_pose.outline import creases
from metro_pose.report import HERE,load

class TestLayers(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(783)
        t=np.array([[2.2,1.5],[-1.5,2.2]])
        self.layers={}
        for f,num in [(-1,200),(-2,500),(-3,180)]:
            q=rng.uniform([-70,-23],[83,28],(num,2))
            self.layers[f]=q,q@t+[100,-55]

    def test_no_refit_or_mirror(self):
        r,pose=align.station(self.layers)
        self.assertTrue(r['cross_floor'])
        self.assertEqual(-2,r['base'])
        x,y=self.layers[-1]
        np.testing.assert_allclose(pose.inverse(y),x,atol=.0002)
        self.assertGreater(np.linalg.det(pose.matrix),0)
        self.layers[-1]=x,y+[5,0]
        x,y=self.layers[-3]
        self.layers[-3]=x,y*[1,-1]
        r,b=align.station(self.layers)
        self.assertFalse(r['cross_floor'])
        self.assertFalse(r['checks']['-1']['supported'])
        self.assertFalse(r['checks']['-3']['supported'])
        np.testing.assert_array_equal(b.matrix,pose.matrix)

    def test_reject_line_and_small(self):
        z=np.zeros((50,2))
        z[:,0]=np.arange(len(z))
        self.assertIsNone(align.match(z,z))
        self.assertIsNone(align.match(z[:2],z[:2]))
        with self.assertRaises(ValueError):align.match([[0,np.nan]],z)
        with self.assertRaises(ValueError):align.station({})

    def test_flat_diagonal_and_fold(self):
        a,b,c,d=np.array([[0,0,0],[4,0,0],[4,0,1],[0,0,1]])
        t=np.array([[a,b,c],[a,c,d]])
        self.assertEqual(len(creases(t)),4)
        self.assertEqual(len(creases(np.array([[a,b,c],[a,d,c]]))),4)
        t[1,2,1]=2
        self.assertEqual(len(creases(t)),5)
        self.assertEqual(len(creases(np.zeros((2,3,3)))),0)

    def test_not_independent_position_trials(self):
        d=load(HERE/'aggregate.json')
        self.assertEqual(d['field_walks'],0)
        self.assertEqual(d['app_changes'],0)
        self.assertEqual(d['quarantine'],[dict(code='0422',actual='0421',floors=4)])
        self.assertEqual(d['fit']['layers'],26)
        self.assertEqual(d['other']['layers'],52)
        self.assertEqual(len({(r['code'],r['level']) for r in d['rows']}),78)
        self.assertEqual(d['all']['vertices'],253786)
        self.assertEqual(d['all']['combined'],253217)
        self.assertTrue(all(x['shift5Max']<x['combined'] for x in d['rows']))
        self.assertEqual(len(d['all']['under99']),4)
