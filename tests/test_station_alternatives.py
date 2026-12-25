import unittest
from station_system.sinseol import HERE,read


class ConstructionOnly(unittest.TestCase):
    def test_excluded_from_service(self):
        d=read(HERE/'sinseol.json')
        self.assertEqual(d['evidence'],'construction_design_only')
        self.assertEqual((d['deployed'],d['independent']),(0,0))
        self.assertEqual(d['historical_service']['repair'],['B1-1F','B2-1F'])
        self.assertEqual(d['combinations'],12)
        self.assertEqual(d['old_menus'],86)
        self.assertEqual(d['paired'],d['combinations']*2*2)
        self.assertEqual(d['door_cases'],[25,25])
        self.assertEqual(d['old_points'],[38,38])
        self.assertEqual(d['ramp_only'],20)
        self.assertEqual(d['old_probe_under45'],d['paired'])
        self.assertEqual(d['proposed_probe_under45'],0)
        self.assertLess(d['min_before'],.05)
        self.assertGreaterEqual(d['min_after'],.45)
        self.assertLess(max(d['worst_search_ms'],d['worst_replan_ms']),5000)
