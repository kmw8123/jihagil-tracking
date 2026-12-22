"""Public numeric checks only. The cached source logs are not needed."""
import json
import unittest
import numpy as np
from .audit import HERE,movement,predict,radius_check


def read(name):
    return json.loads((HERE/name).read_text('utf8'))


class TransferTest(unittest.TestCase):
    def test_pair_partitions_and_switching(self):
        paired=read('../motion_bank/paired.json')
        for year,data in read('report.json').items():
            meta=data['meta']
            g=data['groups']
            p=paired[year]
            q=g['all']
            self.assertEqual(meta['routes'],p['route_groups'])
            self.assertEqual(meta['records'],p['records'])
            self.assertEqual(q['normal'],p['normal']['pass5'])
            self.assertEqual(q['denied'],p['denied']['pass5'])
            self.assertEqual(q['normal_only'],p['remove_gps']['lost'])
            self.assertEqual(q['denied_only'],p['remove_gps']['gained'])
            self.assertEqual(q['union'],p['normal']['pass5']+p['remove_gps']['gained'])
            self.assertLessEqual(max(q['normal'],q['denied']),meta['oracle_route'])
            self.assertLessEqual(meta['oracle_route'],meta['oracle_record'])
            self.assertLessEqual(meta['oracle_record'],q['union'])
            for sub in g.values():
                self.assertEqual(sub['normal']+sub['xy_only']+sub['wrong_floor'],sub['count'])
                self.assertEqual(sub['union']+sub['neither'],sub['count'])
                for key in ('xy_near_previous','xy_near_competitor','xy_after_failure'):
                    self.assertLessEqual(sub[key],sub['xy_only'])
            for key,total in q.items():
                if key=='p90_m':continue
                self.assertEqual(g['pair_seen'][key]+g['pair_new'][key],total)
                self.assertEqual(g['registered'][key]+g['unregistered'][key],total)
                self.assertEqual(g['same_seen'][key]+g['change_seen'][key],g['pair_seen'][key])
                self.assertEqual(g['same_new'][key]+g['change_new'][key],g['pair_new'][key])

    def test_distinct_movement_variants(self):
        display=read('../motion_bank/display_combined.json')
        steady=read('../motion_bank/steady_normal_combined.json')['scores']
        for yr,d in read('report.json').items():
            a=d['groups']['all']
            self.assertEqual(a['momentum'],display[yr]['all']['momentum']['pass5'])
            self.assertEqual(a['fixed'],steady[yr]['all']['direct']['pass5'])
            self.assertEqual(a['guarded'],steady[yr]['all']['guarded']['pass5'])
            for k in ('normal','momentum','guarded','fixed','denied'):
                m=d['motion']
                self.assertLessEqual(m[k+'_reversals'],m[k+'_large_pairs'])
                self.assertLessEqual(m['bound_'+k+'_ticks'],m['bound_points'])
                self.assertLessEqual(m['bound_'+k+'_intervals'],m['bound_intervals'])

    def test_time_mask_and_reversal(self):
        t=np.arange(0.,13.,.5)
        p=np.zeros((len(t),3))
        p[t==6.,0]=1.
        s=movement(t,np.ones(len(t)),{'a':p},np.array([0.,12.]))
        self.assertEqual(s['steps'],2)
        self.assertEqual(s['a_reversals'],1)
        self.assertEqual(s['a_distance'],2.)

    def test_speed_bound_is_conditional(self):
        t=np.array([5.,6.,7.,15.])
        q=np.array([[0.,0.],[0.,0.]])
        p=np.array([[99.,0.],[27.,0.],[28.,0.],[99.,0.]])
        r=radius_check(t,np.array([0.,20.]),q,{'a':p})
        self.assertEqual(r['a_ticks'],0)
        p[1,0]+=.01
        r=radius_check(t,np.array([0.,20.]),q,{'a':p})
        self.assertEqual(r['a_ticks'],1)
        q[1,0]=200.
        r=radius_check(t,np.array([0.,20.]),q,{'a':p})
        self.assertEqual(r['incompatible_endpoints'],1)
        self.assertEqual(r['points'],0)

    def test_only_validation(self):
        with self.assertRaises(ValueError):predict(('2018','other',0))
