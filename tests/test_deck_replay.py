"""Station-level causal replay and measured development split invariants."""
from pathlib import Path
import json
from hashlib import sha256
import unittest
import numpy as np
from pressure_direction.source import bins
from pressure_direction.train import windows
from pressure_direction.cross import decide,block

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf8"))


class SensorEvidence(unittest.TestCase):
    def test_uneven_pressure_is_not_filled(self):
        p=np.array([[.1,1001.],[.12,1002.],[.4,1006.],[.6,1001.],[.98,1004.]])
        q=bins(p,2,"P",[])
        self.assertEqual(q[1],1002.)
        self.assertTrue(np.isnan(q[2]))

    def test_future_and_scale(self):
        y=np.arange(16)*.25
        p=1013*np.exp(-y/8434.5)
        t,x=windows(p,y,y,4,False)
        np.testing.assert_allclose(x[0],[1,.5,.5,0,1,1,.25,.5,.25,.25,.25,.25],atol=1e-8)
        np.testing.assert_allclose(x,windows(.97*p,y,y,4,False)[1],atol=1e-8)
        p[12:]=np.nan
        xx=windows(p,y,y,4,False)[1]
        np.testing.assert_equal(x[t<12],xx[t<12])
        self.assertTrue(np.isnan(xx[t>=12,0]).all())

    def test_fusion_drops_an_entire_unavailable_modality(self):
        x=np.full((3,26),2.)
        x[0,5]=np.nan
        x[1,17]=np.nan
        b=block(x,"fused")
        self.assertTrue(np.isnan(b[0,:16]).all() and np.isnan(b[1,16:]).all())
        self.assertTrue(np.isfinite(b[0,16:]).all() and np.isfinite(b[1,:16]).all())
        self.assertTrue(np.isnan(block(x,"imu")[:,:16]).all())
        self.assertTrue(np.isnan(block(x,"pressure")[:,16:]).all())

    def test_pooled_decision_excludes_future_and_disconnected_history(self):
        p=np.array([[0,0,1],[0,0,1],[0,0,1],[np.nan]*3,[1,0,0],[0,0,1]])
        self.assertEqual(decide(p,2,16),1)
        self.assertEqual(decide(p,3,16),3)
        self.assertEqual(decide(p,4,16),-1)
        self.assertEqual(decide(p,6,16),3)

    def test_measured_people_and_missing(self):
        d=read("pressure_direction/cross.json")
        self.assertEqual(sum(e["people"] for e in d["splits"].values()),52)
        self.assertEqual(sum(e["episodes"] for e in d["splits"].values()),1340)
        for mode,v in d["results"].items():
            for phase,q in v["all"].items():
                self.assertEqual(sum(q.values()),2*q["n"])
                self.assertEqual(q["n"],1340)
                for a,b,c in [("vertical","level","all"),("vertical_has_p","vertical_no_p","vertical")]:
                    for k,n in v[c][phase].items():
                        self.assertEqual(v[a][phase].get(k,0)+v[b][phase].get(k,0),n)
        self.assertEqual(d["results"]["fused"]["all"]["last_recent"]["ok"],1246)
        self.assertEqual(d["results"]["fused"]["vertical_no_p"]["last_recent"]["ok"],25)

    def test_replay_conservation(self):
        for folder in ["deck_tracking","entry_motion","surface_height"]:
            for f in (ROOT/folder).glob("*.json"):
                data=read(f)
                self.assertEqual(len(data["stations"]),100,f)
                for k,q in data["total"].items():
                    for key,n in q.items():
                        self.assertEqual(sum(s[k][key] for s in data["stations"].values()),n)
                    for station in data["stations"].values():
                        v=station[k]
                        self.assertEqual(v["ticks"],v["pending"]+v["wrong"]+v["far"]+v["joint5"])
                        self.assertEqual(v["pending"],v["missing"]+v["unresolved"]+v["level_pending"]+v["blocked"])
                        self.assertEqual(v["visibleLevel"]+v["wrong"],v["visible"])
                        self.assertLessEqual(v["joint3"],v["joint5"])
                        self.assertLessEqual(v["passBoth"],v["joint5"])
                        self.assertLessEqual(v["within10s"],v["recovered"])
                        self.assertLessEqual(v["recovered"],v["diverged"])
                    self.assertEqual(q["ticks"],(23342 if f.stem in ("report","near","first") else 23513) if k.startswith("lag_") else (22050 if f.stem in ("report","near","first") else 22197))
                if "forest" in data["total"]:
                    for phase in ["","lag_"]:
                        self.assertEqual(data["total"][phase+"forest"],data["total"][phase+"height"])

    def test_same_input_direction_check(self):
        for old,new in [("report","near"),("alternate","other")]:
            a=read("deck_tracking/"+old+".json")
            b=read("entry_motion/"+new+".json")
            for station,r in b["stations"].items():
                for phase in ["","lag_"]:
                    base=a["stations"][station][phase+"angle"]
                    q=r[phase+"local"]
                    self.assertEqual(base["ticks"],q["ticks"])
                    self.assertEqual(base["missing"],q["missing"])
                    self.assertGreaterEqual(q["end"],base["end"])
        v=read("entry_motion/near.json")["stations"]["st-1020"]["local"]
        self.assertEqual((v["ticks"],v["joint5"],v["end"]),(227,227,1))

    def test_sources(self):
        for folder in ["deck_tracking","entry_motion","surface_height","pressure_direction"]:
            for f in (ROOT/folder).glob("*.json"):
                for path,digest in read(f)["source"].items():
                    source=(f.parent/path).read_text(encoding="utf8")
                    self.assertEqual(sha256(source.encode()).hexdigest(),digest,path)


if __name__=="__main__":
    unittest.main()
