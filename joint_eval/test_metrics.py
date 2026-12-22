"""Synthetic checks only. No production log, station file or benchmark is opened."""
from contextlib import redirect_stdout,redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from .__main__ import main
from .metrics import evaluate
from .tables import Invalid,recorder_rows

MS=1_000_000


def mark(ms,x=0,floor=0,trip="A"):
    return dict(trip=trip,t_ns=ms*MS,x_m=x,y_m=0,floor=floor)


def segment(a=0,b=1000,f="flat",d="level",trip="A"):
    return dict(trip=trip,start_ns=a*MS,end_ns=b*MS,facility=f,direction=d)


def fix(ms,x=0,floor=0,f="flat",d="level",delay=0,trip="A"):
    return dict(**mark(ms,x,floor,trip),available_ns=(ms+delay)*MS,facility=f,direction=d)


class JointTests(unittest.TestCase):
    def test_thresholds_and_boundaries(self):
        marks=[mark(0),mark(500),mark(1000),mark(1500),mark(2000)]
        spans=[segment(0,500),segment(500,1000,"stairs","up"),
               segment(1000,1500,"elevator","down"),segment(1500,2000,"escalator","up")]
        out=[fix(500,3),fix(1000,5,0,"stairs","up"),fix(1500,5.001,0,"elevator","down"),
             fix(2000,0,1,"escalator","up")]
        s=evaluate(marks,spans,out)
        c=s["checkpoints"]
        self.assertEqual(c["joint_5m"],dict(count=2,total=4,pct=50.))
        self.assertEqual(c["joint_3m"]["count"],1)
        self.assertEqual(c["horizontal_3m"]["count"],2)
        self.assertEqual(c["horizontal_5m"]["count"],3)
        self.assertEqual(c["floor"]["count"],3)
        self.assertEqual(c["facility_direction"]["count"],4)
        self.assertEqual(s["excluded_starts"],1)

    def test_freshness_unknown_and_late_publication(self):
        rows=[mark(i) for i in (0,501,502,1000,1500,2000)]
        out=[fix(0),fix(900,delay=101),fix(1500,None,None,None,None),fix(2000,delay=1)]
        r=evaluate(rows,[segment(0,2000)],out)["checkpoints"]
        self.assertEqual(r["joint_5m"]["count"],1)
        self.assertEqual(r["no_fresh_output"],2)
        self.assertEqual(r["unknown_xy"],4)
        self.assertEqual(r["unknown_direction"],4)

    def test_no_interpolation_no_fallback_no_lookahead(self):
        points=[mark(0),mark(400,10),mark(500,10),mark(600,10)]
        out=[fix(0,0),fix(450,10),fix(550,None,None,"unknown","unknown")]
        a=evaluate(points,[segment(0,600)],out)
        b=evaluate(points,[segment(0,600)],out+[fix(601,10)])
        self.assertEqual(a,b)
        self.assertEqual(a["checkpoints"]["joint_5m"]["count"],1)
        self.assertEqual(a["checkpoints"]["unknown_xy"],1)

    def test_separate_usage_direction_and_position(self):
        points=[mark(0),mark(500),mark(1000)]
        gt=[segment(0,1000,"stairs","down")]
        out=[fix(500,f="stairs",d="up"),fix(1000,f="escalator",d="down")]
        c=evaluate(points,gt,out)["checkpoints"]
        self.assertEqual(c["position_floor_3m"]["count"],2)
        self.assertEqual(c["facility"]["count"],1)
        self.assertEqual(c["direction"]["count"],1)
        self.assertEqual(c["joint_5m"]["count"],0)

    def test_equal_duration_tie_and_flat_alert(self):
        pts=[mark(0),mark(1000)]
        out=[fix(0,f="stairs",d="up"),fix(500)]
        r=evaluate(pts,[segment()],out)
        self.assertEqual(r["flat_false_positives"]["any"]["count"],1)
        self.assertEqual(r["flat_false_positives"]["majority"]["count"],0)
        self.assertEqual(r["flat_false_positives"]["duration_ns"]["pct"],50.)
        self.assertEqual(r["intervals"]["facility_direction"]["count"],0)
        self.assertEqual(r["intervals"]["at_end_facility_direction"]["count"],1)

    def test_short_ghost_does_not_dominate(self):
        pts=[mark(0),mark(1000)]
        out=[fix(0),fix(450,f="elevator",d="down"),fix(460),fix(900)]
        r=evaluate(pts,[segment()],out)
        self.assertEqual(r["flat_false_positives"]["duration_ns"]["pct"],1.)
        self.assertEqual(r["all_intervals_correct_per_trip"]["facility_direction"]["count"],1)
        self.assertIsNone(r["vertical_intervals"]["facility"]["pct"])

    def test_missing_trip_stays_in_denominator(self):
        pts=[mark(0),mark(1000),mark(0,trip="B"),mark(1000,trip="B")]
        gt=[segment(),segment(f="stairs",d="up",trip="B")]
        s=evaluate(pts,gt,[fix(0),fix(500),fix(1000)],per_trip=True)
        self.assertEqual(s["checkpoints"]["joint_5m"]["pct"],50)
        self.assertEqual(s["vertical_intervals"]["unknown_majority"]["pct"],100)
        self.assertEqual(s["vertical_detection"]["missed"]["count"],1)
        self.assertEqual(s["per_trip"][1]["checkpoints"]["no_fresh_output"],1)
        self.assertEqual(s["all_intervals_correct_per_trip"]["facility"]["pct"],50)
        self.assertEqual(evaluate(pts,gt,[])["checkpoints"]["joint_3m"]["total"],2)

    def test_intervals_without_marks_and_no_duration_fill(self):
        points=[mark(0),mark(4000)]
        spans=[segment(0,1000),segment(1000,3000,"escalator","up"),segment(3000,4000)]
        out=[fix(1100,f="escalator",d="up"),fix(3000,f="escalator",d="up"),fix(4000)]
        score=evaluate(points,spans,out)
        self.assertEqual(score["vertical_intervals"]["facility_direction"]["count"],0)
        self.assertEqual(score["by_facility"]["escalator"]["at_end_facility_direction"]["count"],1)
        self.assertEqual(score["intervals"]["facility"]["total"],3)

    def test_wrong_vertical_class_is_detected_but_not_classified(self):
        pts=[mark(0),mark(1000)]
        out=[fix(t,f="elevator",d="up") for t in (0,500,1000)]
        score=evaluate(pts,[segment(f="stairs",d="up")],out)
        self.assertEqual(score["vertical_detection"]["detected"]["pct"],100)
        self.assertEqual(score["intervals"]["direction"]["pct"],100)
        self.assertEqual(score["intervals"]["facility"]["pct"],0)
        self.assertEqual(score["checkpoints"]["joint_5m"]["pct"],0)
        score=evaluate(pts,[segment()],out)
        self.assertEqual(score["flat_false_positives"]["at_end"]["pct"],100)
        self.assertEqual(score["flat_false_positives"]["majority"]["pct"],100)
        self.assertEqual(score["flat_false_positives"]["duration_ns"]["pct"],100)

    def test_invalid_inputs_rejected(self):
        points=[mark(0),mark(1000)]
        cases=[
            ([mark(0),mark(0)],[segment()],[]),
            (points,[segment(0,600),segment(500,1000)],[]),
            (points,[segment(0,400),segment(500,1000)],[]),
            (points,[segment(0,900)],[]),
            (points,[segment(f="unknown")],[]),
            (points,[segment(f="elevator",d="level")],[]),
            (points,[segment()],[fix(3,delay=-1)]),
            (points,[segment()],[fix(3),fix(3)]),
            (points,[segment()],[fix(2,delay=3),fix(3)]),
            (points,[segment()],[fix(0,trip="C")]),
            (points,[segment()],[fix(0,float("nan"))]),
            (points,[segment()],[fix(0,f="invalid")]),
        ]
        for args in cases:
            with self.subTest(case=cases.index(args)),self.assertRaises(Invalid):
                evaluate(*args)

    def test_files_and_recorder_zip(self):
        from recorder.recording import HEADERS
        with tempfile.TemporaryDirectory(prefix="joint-check-") as folder:
            root=Path(folder)
            marks=root/"marks.jsonl"
            pred=root/"pred.csv"
            gt=root/"truth.csv"
            key=root/"points.csv"
            session=root/"record.zip"
            marks.write_text("".join(json.dumps(mark(i,trip="private-trip"))+"\n"
                                     for i in (0,500,1000)),encoding="utf8")
            pred.write_text("trip,t_ns,available_ns,x_m,y_m,floor,facility,direction\n"
                            "private-trip,500000000,500000000,0,0,0,flat,level\n",encoding="utf-8-sig")
            gt.write_text("trip,start_ns,end_ns,facility,direction\n"
                          "private-trip,0,1000000000,flat,level\n",encoding="utf8")
            key.write_text("point_id,x_m,y_m,floor\n1,0,0,0\n2,0,0,0\n",encoding="utf8")
            meta=dict(schema="jihagil.recorder.v1",clock="elapsedRealtimeNanos_relative",
                      complete=True,duration_ns=1_000_000_000,channels={})
            with ZipFile(session,"w") as z:
                for name,fields in HEADERS.items():
                    rows={"labels":["0,1,entrance","500000000,2,gate","1000000000,1,entrance"],
                          "modes":["0,pocket,elevator"]}.get(name,[])
                    z.writestr(name+".csv",",".join(fields)+"\n"+"\n".join(rows))
                    meta["channels"][name]=dict(count=len(rows),last_ns=int(rows[-1].split(",")[0]) if rows else -1)
                z.writestr("meta.json",json.dumps(meta))
            args=["--intervals",gt,"--predictions",pred]
            results=[]
            for source in (["--checkpoints",marks],["--recorder",session,"--trip","private-trip","--points",key]):
                buf=io.StringIO()
                with redirect_stdout(buf):
                    rc=main(list(map(str,source+args)))
                self.assertEqual(rc,0)
                self.assertNotIn("private-trip",buf.getvalue())
                results.append(json.loads(buf.getvalue())["checkpoints"])
            self.assertEqual(results[0],results[1])
            self.assertEqual(results[0]["joint_5m"]["count"],2)
            key.write_text("point_id,x_m,y_m,floor\n1,0,0,0\n",encoding="utf8")
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(list(map(str,source+args))),2)


if __name__=="__main__":
    unittest.main()
