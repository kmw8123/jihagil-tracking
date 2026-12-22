"""The development map must not merge stacked markers, or train across separate venues."""
import json
import unittest
import numpy as np
from .run import HERE,geometry,fallback,lock
from .consensus import manifest

class TestTransfer(unittest.TestCase):
    def test_stacked_markers(self):
        t=np.arange(0.,101.,.1)
        h=np.where(t>18.,4.,0.)
        y=np.c_[[10.,40.,60.],[10.,10.,10.],[20.,20.,20.0001],[0.,1.,1.]]
        p=np.c_[t,1000*np.exp(-h/8434.5)]
        g,links,info=geometry([(y,p)])
        self.assertAlmostEqual(g['height'],4.)
        self.assertEqual(info['links'],1)
        self.assertEqual(links[0,1][0][:2],(0j,0j))
        with self.assertRaises(ValueError):geometry([(y,np.c_[t,1000*np.exp(h/8434.5)])])

    def test_no_floor_signal(self):
        t=np.arange(1,20)*.5
        gps=np.full((len(t),3),np.nan)
        gps[0]=[11.,14.,4.]
        d=dict(t=t,ref=0j,floor=t*0,gps=gps)
        z=fallback(dict(ACCE=np.empty((0,4))),d,np.zeros(4))
        self.assertTrue(np.all(np.isfinite(z[:11])))
        self.assertTrue(np.isnan(z[11:]).all())

    def test_score_and_overlap(self):
        ref=json.loads((HERE/'validation.json').read_text())['results']
        self.assertEqual(json.loads((HERE/'lock.json').read_text()),lock())
        self.assertEqual(json.loads((HERE/'fusion_lock.json').read_text()),manifest())
        self.assertEqual(ref['all']['default']['references'],607)
        self.assertEqual(ref['all']['default']['missing'],238)
        self.assertEqual(ref['multilevel_equipped']['default']['references'],221)
        self.assertEqual(ref['missing_gyro']['fallback']['pass5'],30)
        extra=json.loads((HERE/'fusion.json').read_text())
        for k,v in extra.items():
            self.assertEqual(v['base'],ref[k]['default'])
            self.assertEqual(v['fused']['floor_count'],v['base']['floor_count'])

    def test_equipment_and_coverage(self):
        from .combined import lock as system_lock
        self.assertEqual(system_lock(),json.loads((HERE/'combined_lock.json').read_text()))
        r=json.loads((HERE/'combined.json').read_text())['scores']
        self.assertEqual(r['all']['references'],607)
        self.assertEqual(r['unseen_pair']['references'],212)
        for a,b in [('gyro','no_gyro'),('seen_pair','unseen_pair')]:
            for k in ('pass5','pass3','missing','floor_count','references'):
                self.assertEqual(r['all'][k],r[a][k]+r[b][k])
        self.assertEqual(r['no_gyro']['missing'],2)

    def test_switches_bound_motion_without_filling_gaps(self):
        from .jumps import check
        path=np.array([[1.,0.,0.],[10.,0.,0.],[2.,1.,1.],[np.nan]*3,[9.,1.,1.]])
        valid=np.array([True,False,True,False,True])
        out,counts=check(path,valid,.5*np.arange(1.,6.),0.,0j)
        self.assertEqual(counts,dict(to_gps=1,from_gps=1,within_source=0,after=0))
        self.assertTrue(np.isnan(out[3]).all())
        np.testing.assert_array_equal(out[:,2],path[:,2])
        self.assertLessEqual(np.linalg.norm(out[1,:2]-out[0,:2]),1.500001)
        # Additional observations cannot change an earlier output.
        short,_=check(path[:2],valid[:2],np.array([.5,1.]),0.,0j)
        np.testing.assert_array_equal(short,out[:2])
