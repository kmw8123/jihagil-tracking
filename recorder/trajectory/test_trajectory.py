"""Deterministic, offline checks. No camera, real place or raw data needed."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from . import process_batch
from .fixture import make_fixture
from .io import S
from .windows import _held


class DesktopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = make_fixture(self.root / "입력" / "한글 기기")

    def file(self, name, lines):
        p = self.root / name
        p.write_text(lines, encoding="utf-8")
        return p

    def transform(self, file, fn):
        with (self.src / file).open(encoding="utf-8", newline="") as f:
            header, *rows = csv.reader(f)
        with (self.src / file).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            for row in rows:
                if fn(row) is not False:
                    w.writerow(row)

    def report(self, out="결과", src=None, **kw):
        r = process_batch(src or self.src, self.root / out, **kw)
        self.assertFalse(r["errors"])
        self.assertEqual(json.loads(Path(r["report"]).read_text(encoding="utf-8")), r)
        return r["sessions"][0]

    def data(self, session, key="labels"):
        with np.load(session[key], allow_pickle=False) as data:
            return dict(data)

    def controls(self, check=5):
        return self.file("points.csv", "session_id,t_ns,x_m,y_m,z_m,role,sigma_m\n"
                         "demo-walk-v2,0,100,25,8,anchor,0.1\n"
                         f"demo-walk-v2,5000000000,{100+check},25,8,check,0.1\n"
                         "demo-walk-v2,12000000000,112,25,8,anchor,0.1\n")

    def test_nested_zip_and_selection(self):
        with (self.src / "location.csv").open("a", encoding="utf-8") as f:
            f.write("1000000000,1050000000,gps,36,127,5\n")
        zip_path = self.root / "기록.zip"
        with zipfile.ZipFile(zip_path, "w") as z:
            for item in self.src.iterdir():
                z.write(item, "phone/" + item.name)
        sess = self.report(src=zip_path)
        self.assertTrue(sess["clock_approximate"])
        self.assertFalse(sess["training_eligible"])
        self.assertEqual(sess["split"], "unassigned")
        self.assertEqual(sess["windows"], 14)
        x, y = self.data(sess, "npz"), self.data(sess)
        self.assertEqual(x["imu"].shape, (15, 100, 6))
        self.assertEqual(x["provider"].tolist(), ["gps"])
        self.assertEqual(x["baro_valid"].sum(), 1500)
        self.assertNotIn("delta_m", x)
        self.assertFalse(y["map_valid"].any())
        np.testing.assert_allclose(y["delta_m"][y["valid"]], [[0, 2, 0]] * 14)

    def test_arrival_not_measurement_cutoff(self):
        samples = np.array([[0, 1, 9], [2, 9, 11], [4, 5, 14]])
        values, valid = _held(samples, np.array([0, 1, 2, 5, 10]), 1)
        np.testing.assert_array_equal(values[:, 0], [0, 9, 9, 14, 14])
        self.assertFalse(valid[0])

    def test_pressure_age_and_receipt_limits(self):
        # First reading expires at measurement + 4s. A late, older callback
        # cannot refresh the newer reading, which expires at receipt + 1.5s.
        samples = np.array([[0, 2.7*S, 1001], [4*S, 6.4*S, 1002], [5*S, 6*S, 1003]])
        grid = np.array([2.68, 2.7, 4, 4.02, 6, 6.4, 7.5, 7.52]) * S
        p, v, age, delay = _held(samples, grid, 4., max_receipt_age=1.5, timing=True)
        np.testing.assert_array_equal(v, [0, 1, 1, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(p[:, 0], [0, 1001, 1001, 0, 1003, 1003, 1003, 0])
        np.testing.assert_allclose(age, [0, 2.7, 4, 0, 1, 1.4, 2.5, 0])
        np.testing.assert_allclose(delay, [0, 2.7, 2.7, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(_held(samples, grid, 1.)[1], [0, 0, 0, 0, 1, 0, 0, 0])

    def test_delayed_pressure_is_causal_and_labels_are_separate(self):
        self.src = make_fixture(self.root / "ios", platform="ios")
        self.transform("imu.csv", lambda r: r[2] != "baro" or int(r[0]) < 13*S)
        original = self.report("fast")

        def delay(row):
            if row[2] == "baro":
                row[1] = int(row[0]) + 2_700_000_000
        self.transform("imu.csv", delay)
        delayed = self.report("delayed")
        x = self.data(delayed, "npz")
        self.assertFalse(x["baro_valid"][0].any())
        self.assertFalse(x["baro_valid"][1, :84].any())
        self.assertTrue(x["baro_valid"][1, 84])
        self.assertAlmostEqual(x["baro_age_s"][1, 84], 2.7)
        self.assertAlmostEqual(x["baro_delay_s"][1, 84], 2.7)
        self.assertEqual(x["baro_age_s"].dtype, np.float32)
        self.assertEqual(x["baro_delay_s"].dtype, np.float32)
        self.assertEqual(delayed["baro_input_fraction"], x["baro_valid"].mean())
        before, after = self.data(original), self.data(delayed)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])
        meta = self.src / "session.json"
        meta.write_text(json.dumps(dict(json.loads(meta.read_text()), platform="android")))
        self.assertEqual(self.report("android")["baro_input_fraction"], 0.)

    def test_legitimate_yaw_and_checks_do_not_influence_labels(self):
        a = self.report("a", controls=self.controls(5))
        b = self.report("b", controls=self.controls(18))
        self.assertEqual(a["checks_total"], 1)
        self.assertEqual(a["checks_matched"], 1)
        self.assertAlmostEqual(a["checks_horizontal_median_m"], 0.)
        self.assertAlmostEqual(b["checks_horizontal_median_m"], 13.)
        labels = self.data(a)
        self.assertEqual(a["map_windows"], 11)
        np.testing.assert_allclose(labels["delta_map_m"][:11], [[2, 0, 0]] * 11, atol=1e-6)
        for k in ("labels", "npz"):
            left, right = self.data(a, k), self.data(b, k)
            for name in left:
                np.testing.assert_array_equal(left[name], right[name])

    def test_masked_interval_cannot_be_bridged(self):
        masks = self.file("exclude.csv", "session_id,start_ns,end_ns\n"
                          "demo-walk-v2,2000000000,7000000000\n")
        r = self.report(exclusions=masks, controls=self.controls())
        self.assertEqual(r["anchors_used"], 0)
        self.assertEqual(r["checks_matched"], 0)
        self.assertEqual(r["checks_total"], 1)
        self.assertFalse(self.data(r)["valid"][:8].any())

    def test_paused_jump_missing_pose_and_relocalization(self):
        before = self.report("before")
        def change(r):
            t = int(r[0])
            if t == 3*S:
                r[2] = "paused"
                r[3:10] = [""] * 7
            if t == 6*S:
                r[-1] = "RELOCALIZING"
            if 8*S < t < 9*S:
                return False
            if t > 12*S:
                r[3] = "22"
        self.transform("pose.csv", change)
        r = self.report(controls=self.controls())
        self.assertEqual(r["segments"], 5)
        self.assertEqual(r["anchors_used"], 0)
        y = self.data(r)
        self.assertFalse(y["valid"][[2, 5, 7, 11]].any())
        self.assertTrue(np.isnan(y["delta_m"][~y["valid"]]).all())
        for name, channel in self.data(before, "npz").items():
            np.testing.assert_array_equal(channel, self.data(r, "npz")[name])

    def test_no_pressure_no_vertical_and_incomplete(self):
        self.transform("imu.csv", lambda r: r[2] != "baro")
        a = self.report("complete")
        self.assertEqual(a["vertical_windows"], 0)
        x = self.data(a, "npz")
        for key in ("baro", "baro_valid", "baro_age_s", "baro_delay_s"):
            self.assertEqual(x[key].shape, (15, 100))
            self.assertFalse(x[key].any())
        m = json.loads((self.src / "session.json").read_text())
        (self.src / "session.json").write_text(json.dumps({**m, "status": "interrupted"}))
        b = self.report("interrupted", station_id="gangnam", split="train")
        self.assertFalse(b["usable"])
        self.assertEqual(b["total_windows"], 15)
        self.assertFalse(self.data(b)["valid"].any())

    def test_cabin_like_height_conflict(self):
        def lift(r):
            if r[2] == "baro":
                r[3] = str(1012.35 - .15 * int(r[0])/S)
        self.transform("imu.csv", lift)
        s = self.report(controls=self.controls())
        self.assertGreater(s["pressure_conflicts"], 10)
        self.assertEqual(s["anchors_used"], 0)
        self.assertEqual(s["checks_matched"], 0)
        self.assertFalse(self.data(s)["valid"][2:12].any())

    def test_splits(self):
        p = self.file("manifest.csv", "session_id,station_id,split\n"
                      "demo-walk-v2,Gangnam,train\nother,gangnam,test\n")
        with self.assertRaises(ValueError):
            self.report(manifest=p)
        with self.assertRaises(ValueError):
            self.report(split="train")
        p.write_text("session_id,station_id,split\ndemo-walk-v2,강남,val\n", encoding="utf-8")
        sess = self.report(manifest=p)
        self.assertEqual(sess["station_id"], "강남")
        self.assertFalse(sess["training_eligible"])
        other = make_fixture(self.src.parent / "second", "copy-of-demo")
        self.assertTrue(other.exists())
        batch = process_batch(self.src.parent, self.root / "batch")
        self.assertEqual(len(batch["sessions"]), 1)
        self.assertIn("Duplicate IMU", batch["errors"][0])

    def test_short_no_pose_and_stale_imu(self):
        self.transform("pose.csv", lambda r: False)
        self.assertFalse(self.report("empty")["usable"])
        short = make_fixture(self.root / "short", seconds=1)
        self.assertEqual(self.report("too-short", src=short)["windows"], 0)
        other = make_fixture(self.root / "loss")
        self.src = other
        self.transform("imu.csv", lambda r: not (3*S < int(r[0]) < 8*S and r[2] == "gyro"))
        r = self.report("gap")
        self.assertFalse(self.data(r)["valid"][3:7].any())

    def test_bad_clock_or_nonfinite_sensors(self):
        for k, value in [(1, "-1"), (3, "nan")]:
            self.src = make_fixture(self.root / str(k))
            def bad(r):
                if int(r[0]) == 0:
                    r[k] = value
            self.transform("imu.csv", bad)
            r = process_batch(self.src, self.root / ("bad" + str(k)))
            self.assertEqual(len(r["errors"]), 1)
            self.assertFalse(r["sessions"])

    def test_android_clock_matching_and_waypoint_template(self):
        clock = self.src / "pose_clock.csv"
        with (self.src / "pose.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        table = "t_ns,recv_ns,source,camera_delta_ns,frame_delta_ns\n" + "".join(
            f"{r['t_ns']},{r['recv_ns']},realtime,0,0\n" for r in rows)
        clock.write_text(table, encoding="utf-8")
        (self.src / "events.csv").write_text("t_ns,kind\n3000000000,waypoint\n")
        r = self.report("realtime")
        self.assertFalse(r["clock_approximate"])
        self.assertEqual(r["waypoint_count"], 1)
        self.assertIn("demo-walk-v2,3000000000,", Path(r["controls_template"]).read_text())
        self.assertNotIn("t_mark", self.data(r, "npz"))
        for k, edit in enumerate([table.replace("realtime", "uptime_estimate", 1),
                                  table.replace("0,3000000,", "1,3000000,", 1)]):
            clock.write_text(edit, encoding="utf-8")
            less = self.report("approx" + str(k))
            self.assertTrue(less["clock_approximate"])
            self.assertLess(less["quality_mean"], r["quality_mean"])

    def test_ios_alignment_outlier_and_drift(self):
        self.src = make_fixture(self.root / "ios", platform="ios")
        rows = "session_id,t_ns,x_m,y_m,z_m,role,sigma_m\n"
        for s in [0, 2, 4, 6, 8, 10, 12]:
            # Sparse artificial drift plus one 50m surveying blunder.
            x = 1.04*s + (50 if s == 6 else 0)
            rows += f"demo-walk-v2,{s*S},{x},0,0,anchor,0.1\n"
        rows += "demo-walk-v2,7000000000,7.28,0,0,check,0.1\n"
        r = self.report("drift", controls=self.file("anchor.csv", rows))
        self.assertFalse(r["clock_approximate"])
        self.assertEqual(r["anchors_used"], 6)
        self.assertEqual(r["reference_type"], "weak_vio")
        self.assertAlmostEqual(r["checks_horizontal_median_m"], 0.)
        np.testing.assert_allclose(self.data(r)["delta_map_m"][:11, 0], 2.08)

    def test_rapid_camera_height_is_not_a_floor(self):
        def bob(row):
            if 4*S < int(row[0]) < 6*S:
                row[4] = str(.8 * np.sin(np.pi * (int(row[0])/S - 4) / 2))
        self.transform("pose.csv", bob)
        labels = self.data(self.report())
        self.assertTrue(labels["valid"][3])
        self.assertFalse(labels["vertical_valid"][3])
        self.assertNotIn("floor", labels)

    def test_viewing_left_displacement_is_to_right_flat_camera_unknown(self):
        for heading in ("left", "down"):
            def rotate(row):
                q = str(np.sqrt(.5))
                row[6:10] = ["0", q, "0", q] if heading == "left" else ["-" + q, "0", "0", q]
            self.transform("pose.csv", rotate)
            y = self.data(self.report(heading))
            if heading == "left":
                np.testing.assert_allclose(y["delta_camera_m"][0], [2., 0., 0.], atol=1e-6)
            else:
                self.assertFalse(y["camera_valid"].any())
                self.assertTrue(y["valid"][0])


    def test_local_filter_has_no_jump_crossing_and_reduces_jitter(self):
        from .align import local_motion
        t = np.arange(240,dtype=np.int64)*40000000
        segment = np.arange(240)//120
        truth = np.column_stack([t/1e9, 15.*segment, np.zeros(240)])
        noisy = truth.copy()
        noisy[:,1] += .015*(-1.)**np.arange(240)
        filtered, shift = local_motion(t,noisy,segment)
        self.assertLess(np.abs(filtered-truth).mean(),np.abs(noisy-truth).mean()*.5)
        np.testing.assert_allclose(filtered[:,0],truth[:,0])
        np.testing.assert_allclose(filtered[[0,119,120,239]],noisy[[0,119,120,239]])
        self.assertLess(shift,.03)

    def test_training_loader_and_no_synthetic_index(self):
        from .dataset import iter_sessions
        self.report("demo",station_id="A",split="train")
        self.assertFalse((self.root/"demo"/"train.csv").exists())
        file=self.src/"session.json"
        meta=json.loads(file.read_text())
        # Exercise the real-file branch inside the test sandbox only.
        meta.pop("synthetic")
        file.write_text(json.dumps(meta),encoding="utf8")
        (self.src/"wifi_summary.csv").write_text(
            "t_ns,recv_ns,count_24,count_5,count_6,strongest_dbm\n1,2,1,2,0,-61\n")
        session=self.report("batch",station_id="예시역",split="train")
        self.assertTrue((self.root/"batch"/"train.csv").is_file())
        self.assertEqual(list(iter_sessions(self.root/"batch","test")),[])
        inputs,targets=next(iter_sessions(self.root/"batch"))
        self.assertNotIn("pose",inputs)
        self.assertEqual(inputs["imu"].shape,(14,100,6))
        np.testing.assert_allclose(targets["horizontal_m"],2)
        x = self.data(session, "npz")
        np.testing.assert_array_equal(x["wifi_summary"],[[1,2,1,2,0,-61]])
        for key in ("baro_age_s", "baro_delay_s"):
            np.testing.assert_array_equal(inputs[key], x.pop(key)[self.data(session)["valid"]])
        np.savez_compressed(session["npz"], **x)
        legacy, _ = next(iter_sessions(self.root/"batch"))
        self.assertNotIn("baro_age_s", legacy)
        self.assertNotIn("baro_delay_s", legacy)
        np.testing.assert_array_equal(legacy["baro"], inputs["baro"])

    def test_recovered_session_without_end_time_never_trains(self):
        f=self.src/"session.json"
        m=json.loads(f.read_text())
        m.update(status="interrupted",duration_ns=0,synthetic=False)
        f.write_text(json.dumps(m))
        s=self.report(station_id="sample",split="train")
        self.assertGreater(s["duration_ns"],15*S)
        self.assertFalse(s["training_eligible"])
        self.assertEqual(s["windows"],0)

    def test_coverage_counts_blank_time_and_rejected_check(self):
        self.transform("pose.csv",lambda row:int(row[0]) < 4*S or int(row[0]) > 8*S)
        s=self.report(controls=self.controls())
        self.assertLess(s["pose_time_coverage"],.76)
        self.assertEqual(s["checks_matched"],0)
        self.assertEqual(s["checks_total"],1)
        self.assertEqual(s["checks_overall_3d_within_1m"],0)
        self.assertIsNone(s["checks_horizontal_p95_m"])

if __name__ == "__main__":
    unittest.main()
