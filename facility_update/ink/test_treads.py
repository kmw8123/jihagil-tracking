import json
from hashlib import sha256
import unittest
import numpy as np
from . import treads as g


class Geometry(unittest.TestCase):
    def test_strips_only_protect_inner_part(self):
        from .mask_check import carve
        layer=np.zeros((100,100))
        arm=(50+50j,0,6,7,20)
        after,zone=carve(layer,np.array([[1.,0.,0.],[0.,1.,0.]]),[arm])
        self.assertTrue(zone[50,50] and zone[65,50])
        self.assertFalse(zone[50,60] or zone[67,50])
        self.assertFalse((after[~zone]>0).any())
        self.assertGreater(after[50,50],.36)

    def test_drawing_only_contrast(self):
        read=lambda k:json.loads((g.ROOT/k).read_text('utf8'))
        old=read('overlap.json')
        new=read('mask_summary.json')
        self.assertEqual(sum(x['ink'] for x in old['floors']),116)
        self.assertFalse(old['has_walk_inputs'] or new['walks'])
        for a,b in zip(old['floors'],new['floors'],strict=True):
            self.assertEqual(a['ink'],b['before_zero'])
            self.assertLess(b['after_zero'],b['before_zero'])
            self.assertEqual(b['off_zone_ink_change'],0)

    def test_repeated_gaps(self):
        im=np.full((110,110),135,np.uint8)
        for n in range(6):
            im[20+7*n,30:38]=210
            im[20+7*n,45:53]=210
        arms=g.flights(g.strips(im,0),0)
        self.assertEqual(len(arms),1)
        self.assertEqual(arms[0][1:],(0,6,7.,23.))
        self.assertEqual(g.flights(g.strips(im.T.copy(),1),1)[0][1],1)
        self.assertFalse(g.flights(g.strips(im[:44].copy(),0),0))
        self.assertFalse(g.flights(g.strips(im[:,:42].copy(),0),0))

    def test_strict_pairs(self):
        q=(10j,0,6,7,24.)
        r=(30+10j,1,7,7,21.)
        s=(30+40j,0,6,7,20.)
        core=[q,r,s]
        c,w=g.strong_links([[[q]],[core],[core]],.0444)
        self.assertEqual([len(v) for v in c.values()],[1,3,3])
        key=next(iter(c[0]))
        for k in c:
            self.assertEqual(c[k][key],(0.,10.))
            self.assertEqual(w[k][key],24.)
        c,_=g.strong_links([[[q],[q]],[core],[[r]]],.0444)
        self.assertEqual([len(v) for v in c.values()],[0,1,1])

    def test_reject_nonorthogonal(self):
        q=(10j,0,6,7,24.)
        c,w=g.strong_links([[[q]],[[q]],[[q]]],.0444)
        self.assertTrue(all(not x for x in c.values()))
        self.assertEqual(c,w)

    def test_report_has_no_map_points(self):
        report=json.loads((g.ROOT/'treads.json').read_text('utf8'))
        self.assertFalse(report['walk_inputs'])
        self.assertFalse(report['confirmed_landings'])
        self.assertTrue(all(sha256((g.ROOT/k).read_bytes()).hexdigest()==h for k,h in report['source'].items()))
        self.assertTrue(all(a['strong_cores']<=a['bent'] for a in report['adjacent']))
        self.assertNotIn('cnr_',json.dumps(report))
