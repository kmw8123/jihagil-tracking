import unittest
import numpy as np
from pressure_pair import change as c,verify,read


class Consecutive(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(.5,6.1,.5)
        self.y=np.array([[0.,0.,0.,0.],[2.,0.,0.,0.],[4.,0.,0.,1.],[6.,0.,0.,1.]])
        self.x=np.zeros((len(self.t),3))
        self.x[4:,2]=1
        self.paths={k:self.x.copy() for k in ('fusion',*c.OTHER)}

    def measure(self):
        return c.explain(self.t,self.paths,self.y,np.zeros(2))

    def test_age(self):
        self.assertEqual([c.age_bin(a) for a in [None,0.,2.,5.,10.,10.01]],
                         ['none','2','2','5','10','later'])
        for age in (-.1,np.nan):
            with self.assertRaises(ValueError):
                c.age_bin(age)

    def test_success(self):
        x=self.measure()
        self.assertEqual(x['new_age_2']['pass5'],1)
        self.assertEqual(x['same_known']['pass5'],1)
        self.assertEqual(x['same_age_5']['pass5'],1)

    def test_constant_offset(self):
        self.paths['fusion'][:,0]=6.
        x=self.measure()
        self.assertEqual(x['new_miss']['xy_vector5'],1)
        self.assertEqual(x['all']['xy_any'],3)
        self.assertEqual(x['same_known']['xy_vector5'],0)
        self.assertEqual(x['new']['xy_prior'],1)

    def test_before_only(self):
        for path in self.paths.values():
            path[:8,2]=0.
        x=self.measure()
        self.assertEqual(x['new_age_none']['level'],1)
        self.assertEqual(x['new']['unchanged_wrong'],1)
        self.assertEqual(x['same_miss']['pass5'],1)

    def test_mismatch(self):
        self.paths['prior'][0,2]=1.
        with self.assertRaises(ValueError):
            self.measure()
        self.paths['prior'][0,2]=0.
        self.t[1]+=.01
        with self.assertRaises(ValueError):
            self.measure()

    def test_decompose(self):
        a=np.array([10.,0.])
        self.assertEqual(c.component(a,-a),'angle')
        self.assertEqual(c.component(a,np.array([0.,10.])),'angle')
        self.assertEqual(c.component(a,a*2.),'length')
        self.assertEqual(c.component(a,np.zeros(2)),'short')
        with self.assertRaises(ValueError):
            c.component(a,np.array([np.nan,2.]))

    def test_report(self):
        verify.changes()
        d=read('change')['groups']
        d['all']['new']['pass5']+=1
        with self.assertRaises(ValueError):
            verify.changes(d)
