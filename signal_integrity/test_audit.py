import unittest

import numpy as np

from .audit import groups,paired_interval,wins
from .measure import keys,last_window,pairs,read


class Integrity(unittest.TestCase):
    def test_guards(self):
        for it in (('2025','test',0),('2022','validation',24),('2018','train',22),
                   ('2017','train',0),('2025','validation',-1)):
            with self.assertRaises(ValueError):
                keys(*it)

    def test_pair_order(self):
        t=np.arange(.5,40.,.5)
        y=np.zeros((4,4))
        y[:,0]=[0.,12.1,22.3,37.6]
        i,gap=pairs(t,y)
        self.assertEqual(t[i].tolist(),[[6.,12.],[17.,22.],[29.5,37.5]])
        self.assertEqual((gap>=12.).tolist(),[True,False,True])

    def test_radio_boundaries(self):
        t=np.arange(.5,6.,.5)
        q=np.array([[1.50,0,0,-73.],[1.5001,0,0,-54.],[2.1,0,0,-62.]])
        r=last_window(t,q,'wifi')
        self.assertEqual(r['wifi_peak'][2],-73)
        self.assertEqual(r['wifi_peak'][3],-54)
        self.assertEqual(r['wifi_n'][6],2)
        self.assertEqual(r['wifi_n'][7],1)
        self.assertEqual(r['wifi_peak'][7],-62)
        self.assertEqual(r['wifi_2s'][8],0)
        self.assertEqual(r['wifi_callback'][2],1)
        self.assertEqual(r['wifi_callback'][3],1)
        self.assertEqual(r['wifi_callback'][5],0)

    def test_pair_weighting(self):
        x=np.array([[.7,.8],[1.,1.],[.5,.1]])
        self.assertEqual(wins(x).tolist(),[1.,.5,0.])
        s=paired_interval(dict(route=np.array([0,1,1])),np.ones(3,bool),wins(x))
        self.assertEqual(s,[.5,.25,1.])

    def test_aggregate_only(self):
        q=read('signal_integrity/audit.json')
        self.assertEqual((q['train']['walks'],q['validation']['walks']),(311,63))
        self.assertEqual(q['train']['prefix_ticks']+q['validation']['prefix_ticks'],97687)
        self.assertEqual(q['train']['marks'],4032)
        self.assertEqual(q['train']['selected'],3958)
        self.assertEqual(sum(v['n'] for v in q['train']['by_fold']),2162)
        self.assertEqual(q['train']['groups']['long']['weak_target'],[0.,1.])
        for split in ('train','validation'):
            g=q[split]['groups']
            self.assertEqual(g['pairs']['n'],g['same']['n']+g['change']['n'])
            self.assertLessEqual(g['speed_matched']['n'],g['moving']['n'])
            self.assertLessEqual(g['speed_matched']['n'],g['internal']['n'])
            self.assertEqual(g['both']['n'],g['pairs']['wifi_peak']['pairs'])
            self.assertEqual(sum(v['n'] for v in q[split]['by_year'].values()),g['pairs']['n'])
        for row in q['distinguish'].values():
            self.assertGreater(row['pairs'][0],0.)
            self.assertLess(row['pairs'][0],1.)

    def test_score_accounting(self):
        v=read('signal_integrity/audit.json')['validation']['counts']
        self.assertEqual(v['all'],dict(n=691,ok=618,xy=58,floor=6,both=9))
        for k in v['all']:
            for parts in [('moving','slow'),('has_map','no_map'),('wifi','silent'),
                         ('div_low','div_high','steady_low','steady_high')]:
                self.assertEqual(sum(v[tag][k] for tag in parts), v['all'][k])
            self.assertEqual(v['divergent'][k],v['div_low'][k]+v['div_high'][k])

    def test_added_filters(self):
        d=dict(gap=np.array([12.,13.,17.,16.]),same=np.ones(4,bool),
               speed=np.array([[1.,1.02],[1.,1.02],[1.,1.2],[.6,.6]]),
               internal=np.array([True,False,True,True]),wifi_2s=np.ones((4,2),bool))
        self.assertEqual(groups(d)['speed_matched'].tolist(),[True,False,False,False])


if __name__=='__main__':
    unittest.main()
