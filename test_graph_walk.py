"""Synthetic checks with no private map or trajectory dependency."""
import unittest

from graph_walk import Graph, demo, project, score, toy


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.g = Graph(toy())

    def test_parallel_wall_and_missing(self):
        raw = [x*.5 for x in range(21)]
        ids, _ = project(self.g, "a", [x+1.5j for x in raw], raw)
        self.assertFalse(set(self.g.chains[5]) & set(ids))
        other = self.g.chains[5][4]
        r = score(self.g, ["a", other, None, "a"], ["a", "a", "a", None])
        self.assertEqual((r["ticks"],r["missing"],r["radial3"],r["corridor3"]), (3,2,1,0))

    def test_only_one_way_gate(self):
        forward = [8,8.5,9,9.5]
        ids, paths = project(self.g, "b", forward, forward)
        self.assertEqual(ids[2], "c")
        crossings = [(a,b) for p in paths for a,b in zip(p,p[1:])
                     if self.g.points[a].paid != self.g.points[b].paid]
        self.assertEqual(len(crossings), 1)
        back = [9,8.5,8,7.5]
        ids, _ = project(self.g, "c", back, back)
        self.assertEqual(set(ids), {"c"})
        self.assertEqual(score(self.g, ["c","c"], ["c","b"])["corridor3"], 0)

    def test_transition_requires_vertical_evidence(self):
        raw = [11+k*.3 for k in range(11)]
        for z in (None, [-k*.4 for k in range(11)]):
            ids, _ = project(self.g, "d", raw, raw, z)
            self.assertEqual(set(ids), {"d"})
        ids, _ = project(self.g, "d", raw, raw, [k*.4 for k in range(11)])
        self.assertEqual(ids, self.g.chains[3])
        self.assertEqual(score(self.g, ["d","d"], ["d","i"])["same_level"], 0)

    def test_lift_without_horizontal_motion(self):
        g = Graph(dict(nodes={"u":[0,0,0,"a",True],"v":[0,0,4,"b",True]},
                       edges=[["u","v","lift","lift",True]]))
        ids, _ = project(g, "u", [0]*9, [0]*9, [k*.5 for k in range(9)])
        self.assertEqual(ids, g.chains[0])

    def test_no_teleport_or_corner_cut(self):
        g = Graph(dict(nodes={"u":[0,0,0,"a",True],"v":[1,0,0,"a",True],
                              "w":[1,4,0,"a",True]},
                       edges=[["u","v","walk","bend",True],["v","w","walk","bend",True]]))
        raw = [k*.7 for k in range(10)]
        ids, paths = project(g, "u", [1+20j]*10, raw)
        self.assertEqual(ids[0],"u")
        self.assertIn("v", paths[1])
        for i,path in enumerate(paths[1:],1):
            self.assertEqual((path[0],path[-1]), (ids[i-1],ids[i]))
            self.assertLessEqual(sum(g.adj[a][b][0] for a,b in zip(path,path[1:])), 1.5)
        m = score(g, ["u",g.chains[1][4],g.chains[1][5]], ["u","u","u"])
        self.assertEqual((m["radial3"],m["corridor3"]), (2,1))

    def test_stationary_hold_and_causal_prefix(self):
        raw = [0,0,0,0,.6,1.2]
        guide = [0,0,8,8,8,8]
        full = project(self.g, "a", guide, raw)
        prefix = project(self.g, "a", guide[:4], raw[:4])
        self.assertEqual(set(prefix[0]),{"a"})
        self.assertEqual(prefix, tuple(row[:4] for row in full))

    def test_invalid_map_and_clocks(self):
        for j in (1,3):
            data = toy()
            data["edges"][j][2] = "walk"
            with self.assertRaises(ValueError):
                Graph(data)
        with self.assertRaises(ValueError):
            project(self.g,"a",[0],[0,1])
        with self.assertRaises(ValueError):
            project(self.g,"a",[0,float("nan")],[0,1])
        with self.assertRaises(ValueError):
            score(self.g,["a","b"],["a"])

    def test_weighted_demo(self):
        row = demo("ddp")
        self.assertTrue(row["synthetic"])
        self.assertEqual([kind for t,kind in row["events"]],["gate","stairs"])
        self.assertEqual(row["ticks"],42)
        self.assertLessEqual(row["corridor3"],row["same_level"])


if __name__ == "__main__":
    unittest.main()
