"""Offline inventory, separation and fail-closed tests. Never fetch a sensor file."""
import json
import unittest
from unittest.mock import patch
from . import manifest as m

PRIOR = "8c1e17082952815112efe77596b7145f65bc89f25f55e53a4f44f1e8689525b8"
LOCK = "d74e783f4af6ed4331bca813da19d2aaa0f97061f11ee1c98272ce86d5764eb0"


class Checks(unittest.TestCase):
    def test_assignment(self):
        partitions=m.partition()
        roster=[p for s in partitions.values() for p in s]
        self.assertEqual([len(partitions[k]) for k in ("train","validation","test")],[23,8,8])
        self.assertEqual(len(set(roster)),len(roster))
        self.assertEqual(set(roster),set(m.ROSTER))
        self.assertEqual(m.split_for("p1"),"train")
        self.assertEqual(m.digest(partitions),LOCK)
        with patch.object(m,"ROSTER",tuple(reversed(m.ROSTER))):
            self.assertEqual(m.digest(m.partition()),LOCK)
        for p in ("p15","p40","p01","p1-stairs.csv"):
            with self.assertRaises(ValueError):
                m.split_for(p)

    def test_known_companions_and_minimal_change(self):
        start,split=m._initial_partition(),m.partition()
        self.assertEqual(m.digest(start),PRIOR)
        self.assertEqual(start["test"],split["test"])
        self.assertEqual(m.crossings(start),1)
        for i,j in ((18,19),(23,24),(32,33)):
            self.assertEqual(m.split_for(f"p{i}"),m.split_for(f"p{j}"))
        self.assertEqual(m.crossings(split),0)
        changes=[i for i,(a,b) in enumerate(zip(sum(start.values(),()),sum(split.values(),()))) if a!=b]
        self.assertEqual(changes,[22,30])
        self.assertEqual(m.split_history()["moved"],2)

    def test_multisession_and_aliases(self):
        people=set()
        for k in ("ground","stairs","ramp"):
            for i in range(1,6):
                name="staris" if k=="stairs" and i==5 else k
                for ext in ("tab","csv"):
                    p,terrain,part=m.parse_filename(f"p4-{name}-{i}.{ext}")
                    self.assertEqual((p,terrain,part),("p4","flat" if k=="ground" else k,i))
                    people.add(m.split_for(p))
        self.assertEqual(people,{m.split_for("p4")})
        self.assertEqual(m.parse_filename("p1-flat_ground.csv"),("p1","flat",1))
        for invalid in ("p4-staris-1.csv","p4-stairs.tab","p3-ground.csv","p40-ramp.csv",
                        "p1-stairs-2.tab","../p1-stairs.csv","p4-ramp-6.csv","p15-stairs.csv"):
            with self.assertRaises(ValueError):
                m.parse_filename(invalid)

    def test_only_metadata_endpoints(self):
        with patch("urllib.request.urlopen") as request:
            for bad in ("https://borealisdata.ca/api/access/datafile/1", m.LIST+"&format=original",
                        "https://example.com/"):
                with self.assertRaises(ValueError):
                    m.download(bad)
            request.assert_not_called()

    def test_dictionary_does_not_read_values(self):
        files=''.join(f'<fileDscr ID="f{i}"/>' for i in range(130))
        xml=f'<codeBook xmlns="ddi:codebook:2_5">{files}<var name="time"><location fileid="f1"/></var></codeBook>'
        self.assertEqual(m.schema(xml)["f1"],("time",))
        with self.assertRaises(ValueError):
            m.schema(xml.replace('fileid="f1"','fileid="unknown"'))

    def test_frozen_summary(self):
        a=json.loads(m.OUTPUT.read_text("utf8"))
        self.assertEqual(a["split_sha256"],LOCK)
        self.assertEqual(a["split_history"],m.split_history())
        self.assertTrue(a["metadata_only"])
        self.assertFalse(a["field_verified"] or a["values_opened"])
        self.assertEqual(a["version"],"3.1")
        self.assertEqual(a["file_metadata_sha256"],"e1abc03fc741f9b9d403a693e884c99e34661ca9a21bb5f28e7cd0956de82ded")
        self.assertEqual(a["sensor_column_names_sha256"],"4e677f7287099044be1d6b980fbd57593fa91e945f498d8bd05b1e869a48567f")
        total=a["summary"]
        self.assertEqual((total["files"],total["people"],total["pressure_files"],
                          total["magnetic_files"],total["original_bytes"]),(124,39,122,121,3275368554))
        for k in ("people","files","pressure_files","magnetic_files","original_bytes",
                  "tab_bytes","all_terrains","all_with_pressure"):
            self.assertEqual(sum(row[k] for row in a["by_split"].values()),total[k])
        for k,v in {"stairs":(43,39,42),"flat":(39,35,38),"ramp":(42,38,42)}.items():
            r=total["terrains"][k]
            self.assertEqual((r["files"],r["people"],r["pressure"]["files"]),v)
        for k,v in {"train":(23,78,20),"validation":(8,23,7),"test":(8,23,6)}.items():
            row=a["by_split"][k]
            self.assertEqual((row["people"],row["files"],row["all_with_pressure"]),v)


if __name__=="__main__":
    unittest.main()
