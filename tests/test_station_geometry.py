import unittest
from station_system.geometry import HERE, load


class Geometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=load(HERE/'geometry.json')

    def test_import_is_not_survey(self):
        self.assertEqual(self.r['independent_walks'],0)
        matches=self.r['official']['matches']
        self.assertEqual(len(matches),27)
        self.assertEqual(len({r['id'] for r in matches.values()}),19)
        self.assertEqual(sum(r['floors'] for r in matches.values()),82)
        self.assertEqual(sum(r['floors'] for r in matches.values() if r['matched']),78)
        self.assertEqual({k for k,r in matches.items() if not r['matched']},{'0422'})
        self.assertEqual(matches['0422']['archive_code'],'0421')
        self.assertTrue(all(v['registration']==('unverified' if v['matched'] else 'quarantined')
                            for v in matches.values()))
        check=self.r['official']['kisa_drawing_only']
        self.assertEqual(check['gangnam']['AB02']['ambiguous5'],246)
        for k in ['BB01','BB02','BB03']:
            self.assertEqual(check['ddp'][k]['reason'],'archive_station_mismatch')
            self.assertNotIn('within5',check['ddp'][k])

    def test_gate_and_origins(self):
        r=self.r['placement']
        self.assertEqual(len(r['applied'])+sum(r['exclusions'].values()),r['checked'])
        self.assertEqual((r['first']['before'],r['first']['after']),(24,72))
        self.assertIn('st-1821',r['applied'])
        self.assertNotIn('st-1003',r['applied'])
        self.assertEqual(self.r['seoul']['routes'],171)
        self.assertEqual(self.r['seoul']['intersections'],0)
        self.assertEqual(self.r['daebang_added_cells'],[89]*6)

    def test_desktop_release(self):
        d=self.r['desktop']
        self.assertEqual(d['geometry_checks'],368)
        self.assertEqual(d['wall_hits'],0)
        self.assertLess(d['max_gap_m'],.02)
        self.assertEqual(d['cd_in_solid'],0)
        self.assertEqual(d['jn_regression'],128)
        w=d['windows']
        self.assertEqual(set(w),{'st-0153','st-0412'})
        for sid,menus,lifts in [('st-0153',16,0),('st-0412',6,16)]:
            v=w[sid]
            self.assertEqual((v['menus'],v['lifts']),(menus,lifts))
            self.assertEqual(v['screenshots'],menus*3+lifts)
            self.assertGreater(v['max_avatar_ms'],0)
            self.assertLess(v['max_ms'],5000)

    def test_every_menu(self):
        s=self.r['slope']
        live=load(HERE/'coverage.json')['stations']
        self.assertEqual({k:v['routes'] for k,v in s.items()},
                         {k:v['elevator'] for k,v in live.items() if v['key'].startswith('l1-')})
        self.assertEqual(sum(bool(v['routes']) for v in s.values()),96)
        self.assertEqual([sum(v[key] for v in s.values()) for key in ('routes','net12','net30','roughOnly')],
                         [1671,46,12,10])
        self.assertEqual(s['st-1821']['net12'],0)
        self.assertEqual(s['st-1821']['roughOnly'],10)
