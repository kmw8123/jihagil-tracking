"""Synthetic errors and precomputed anonymous reports only."""
import unittest
import numpy as np
from survey_pair import audit,reference


class PairedScreens(unittest.TestCase):
    def test_overlap(self):
        a=np.array([[0.,1,0],[7.,1,1],[3.,1,0],[10.,1,0],[2.,0,1],[np.inf,0,0]])
        b=a.copy()
        b[:,0]=[5.,4.,12.,8.,6.,np.inf]
        x=audit.tally(a,b,5)
        self.assertEqual((x['n'],x['floor'],x['wrong'],x['missing']),(6,4,1,1))
        self.assertEqual(x['hit_pair'],dict(both=1,only_base=1,only_graph=1,neither=1,base=2,graph=2,either=3))
        self.assertEqual(x['wrong_pair']['only_base'],1)
        self.assertEqual(x['xy_pair']['either'],4)
        self.assertEqual(audit.tally(a,b,3)['hit_pair']['both'],0)

    def test_rejected(self):
        a=np.array([[2.,1.,0.],[np.inf,0.,1.]])
        for b in (np.array([[2.,0.,0.],[np.inf,0.,1.]]),np.array([[2.,1.,0.],[8.,0.,1.]]),
                  np.array([[2.,1.,0.],[np.nan,0.,1.]])):
            with self.assertRaises(ValueError):
                audit.tally(a,b,5)
        with self.assertRaises(ValueError):
            audit.tally(a,a,6)
        with self.assertRaises(ValueError):
            audit.summarize(a,a,np.array([0,1]),np.array([True,False]))

    def test_different_levels_with_same_accuracy(self):
        f=np.array([0.,1.,np.nan,1.,2.])
        g=np.array([0.,2.,np.nan,2.,np.nan])
        self.assertEqual(audit.compare_levels(f,g),dict(n=5,same=1,different=2,one_missing=1,both_missing=1))
        t=np.array([.5,1.])
        a=np.array([[0.,0.,0.],[0.,0.,1.]])
        b=np.array([[0.,0.,0.],[0.,0.,2.]])
        y=np.array([[0.,0.,0.,0.],[1.,0.,0.,3.]])
        with self.assertRaises(ValueError):
            audit.aligned(t,a,b,np.zeros(2),y,lambda *args:np.zeros((1,3)))

    def test_swap_uses_same_horizontal(self):
        a=np.array([3.,8.,np.inf])
        b=np.array([7.,4.,np.inf])
        old=np.array([True,False,False])
        new=np.array([False,True,False])
        d=reference.exchange(a,b,old,new,np.array([True,True,False]))
        self.assertEqual((d['gained'],d['lost'],d['unresolved']),(1,1,1))
        self.assertEqual((d['base_loss'],d['graph_gain'],d['either_after']),(1,1,1))

    def test_verified_aggregates(self):
        doc=audit.read('aggregate.json')
        extra=audit.read('reference.json')
        self.assertEqual(doc['source'],audit.source())
        self.assertEqual(extra['source'],reference.stamp())
        self.assertEqual((doc['walks'],doc['routes']),(9,5))
        for val in (doc['tick_levels']['screens'],doc['marker_levels']):
            self.assertEqual(val['different']+val['one_missing'],0)
            self.assertEqual(val['n'],val['same']+val['both_missing'])
        g=doc['groups']
        c=g['all']['5']
        self.assertEqual((c['n'],c['floor'],c['wrong'],c['missing']),(607,535,70,2))
        self.assertEqual((c['hit_pair']['base'],c['hit_pair']['graph'],c['hit_pair']['either']),(349,357,381))
        self.assertEqual((c['xy_pair']['base'],c['xy_pair']['graph'],c['xy_pair']['either']),(391,402,426))
        for x,y in [('gyro','no_gyro'),('CAR','other'),('change','stable')]:
            for r in ('3','5'):
                for key in ('hit_pair','wrong_pair','xy_pair'):
                    for k,n in g['all'][r][key].items():
                        self.assertEqual(n,g[x][r][key][k]+g[y][r][key][k])
            for k,n in extra['groups']['all'].items():
                self.assertEqual(n,extra['groups'][x][k]+extra['groups'][y][k])
        z=extra['groups']['all']
        self.assertEqual((z['latest_bound'],z['eight_bound'],z['twenty_bound']),(490,511,523))
        self.assertEqual((z['different'],z['ref'],z['base_after'],z['graph_after']),(6,537,350,359))


if __name__=='__main__':
    unittest.main()
