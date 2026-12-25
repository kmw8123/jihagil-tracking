import unittest
import json
import numpy as np
from recent_anchor import floor


class FloorChecks(unittest.TestCase):
    def test_transition_use_is_not_retroactive(self):
        f=np.r_[np.ones(5),np.zeros(4),np.nan,np.zeros(5),np.zeros(140),np.ones(6)]
        v=np.c_[np.zeros((len(f),2)),f]
        r=floor.permit(v)
        self.assertFalse(r[:14].any())
        self.assertTrue(r[14:134].all())
        self.assertTrue(r[134:155,0].all())
        self.assertFalse(r[134:155,1].any())
        self.assertFalse(r[155:159].any())
        self.assertTrue(r[-2:].all())
        for i in [3,9,12,14,30,110,155]:
            np.testing.assert_array_equal(r[:i],floor.permit(v[:i]))

    def test_single_and_short_fluctuation_do_not_drift(self):
        f=np.r_[np.ones(7),np.zeros(4),np.ones(9)]
        a=np.c_[np.arange(len(f))*.5,np.zeros(len(f)),f]
        for v in floor.corrected(a,a+[19.,3.,0.]).values():
            np.testing.assert_array_equal(v,a)

    def test_diagnosis_after_seal(self):
        d=json.loads((floor.run.HERE/'diagnosis.json').read_text('utf8'))
        self.assertEqual(d['frozen'],json.loads((floor.run.HERE/'floor_freeze.json').read_text('utf8'))['outputs'])
        self.assertEqual(d['source'],floor.replay.stamp('../recent_anchor/diagnosis.py ../recent_anchor/DIAGNOSIS.md'))
        rows=d['breakdown']
        self.assertEqual(rows['other'],{'wrong_floor':12,'missing':2})
        good,middle,far=(rows[k] for k in ('good','middle','far'))
        self.assertEqual([good['n'],middle['n'],far['n']],[520,47,26])
        for v in (good,middle,far):
            self.assertTrue(v['n']>=v['at_least_one']>=v['two_walks']>=v['two_strong'])
            self.assertTrue(v['n']>=v['winner']>=v['supported_winner']>=v['allowed_winner'])
        self.assertEqual(far['final5'],0)
        self.assertEqual(sum(v['final5'] for v in (good,middle,far)),524)

    def test_paired_outputs(self):
        def read(name):
            return json.loads((floor.run.HERE/name).read_text('utf8'))
        freeze=read('floor_freeze.json')
        results=read('floor.json')
        self.assertEqual(freeze['base'],read('freeze.json')['signature'])
        self.assertEqual(freeze['outputs'],results['signature'])
        self.assertEqual(freeze['source'],floor.replay.stamp('../recent_anchor/floor.py ../recent_anchor/FLOOR_PLAN.md'))
        self.assertEqual(len(results['routes']),5)
        for key,g in results['groups'].items():
            old=g['weak_hybrid']
            self.assertEqual(old,read('report.json')['groups'][key]['weak_hybrid'])
            for new in g.values():
                for m in ['points','floor','missing']:
                    self.assertEqual(old[m],new[m])
                for r in ['3','5']:
                    self.assertEqual(new['pass'+r],old['pass'+r]+new['gain'+r]-new['loss'+r])
                self.assertEqual(new['over10'],new['stayed']+new['introduced'])
                self.assertEqual(old['over10'],new['stayed']+new['recovered']+new['reduced'])
        for k,v in results['groups']['all'].items():
            for m in ['pass3','pass5','floor','points','over10']:
                self.assertEqual(v[m],sum(r[k][m] for r in results['routes']))
