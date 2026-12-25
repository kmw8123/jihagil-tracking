"""Motion-only recorder compatibility, with synthetic inputs and the production Java writer."""
from io import BytesIO
import json
from pathlib import Path
import shutil
import subprocess
import unittest
from unittest.mock import patch
import zipfile

from phone_ticks import check_logger
from phone_ticks.replay import events, replay
from recorder.recording import HEADERS, IMU

HERE = Path(__file__).resolve().parents[1] / "phone_ticks"


def archive(version=2, *, rotate=True, complete=True, delayed=False, reverse=False):
    """Recorder-compatible session in memory. Unrelated CSV bodies must never be opened."""
    headers = dict(HEADERS)
    if version == 2 or (version == 3 and rotate):
        headers["rotation"] = IMU
    if version == 3:
        headers["magnetic"] = IMU
    t = 250_000_000
    recv = t + (10_000_000 if delayed else 0)
    if reverse:
        recv = t - 1
    samples = {
        "acc": [f"{t},{recv},0,0,9.81,3"],
        "gyro": [f"{t},{recv},0,0,0,3"],
        "baro": [f"{t},{recv},101325,3"],
        "rotation": [f"{t},{recv},0,0,0,3"],
    }
    meta = {"schema": f"jihagil.recorder.v{version}", "clock": "elapsedRealtimeNanos_relative",
            "session": "private-test-value", "complete": complete, "duration_ns": 511_000_000,
            "stop": "user", "channels": {}}
    result = BytesIO()
    with zipfile.ZipFile(result, "w") as z:
        for name, fields in headers.items():
            rows = samples.get(name, [])
            meta["channels"][name] = {"state": "ON" if rows else "WAIT", "count": len(rows),
                                      "last_ns": t if rows else -1, "max_gap_ns": 0, "rejected": 0}
            body = "\n".join(rows) if name in samples else "must-not-be-read"
            z.writestr(name + ".csv", ",".join(fields) + "\n" + body + "\n")
        z.writestr("meta.json", json.dumps(meta))
    result.seek(0)
    return result


class RecorderInputs(unittest.TestCase):
    def test_explicit_rotation_and_selective_reads(self):
        blob = archive(3)
        opened = set()
        original = zipfile.ZipFile.open

        def observed(z, key, *args, **kwargs):
            opened.add(key)
            return original(z, key, *args, **kwargs)

        with patch.object(zipfile.ZipFile, "open", observed):
            data = list(events(blob))
            self.assertEqual(opened, {"meta.json", "acc.csv", "baro.csv", "gyro.csv"})
            self.assertEqual(data[0]["gravity"], "none")
            data = list(events(blob, rotation=True))
            self.assertEqual(opened, {"meta.json", "acc.csv", "baro.csv", "gyro.csv", "rotation.csv"})
            self.assertEqual(data[0]["gravity"], "rotation")
        self.assertNotIn("private-test-value", json.dumps(data))
        for sample in data[1:-1]:
            self.assertEqual(set(sample), {"channel", "t_ns", "recv_ns", "values"})

    def test_schema_and_measurement_clock(self):
        for version, rotation, used in ((1, True, False), (2, True, True),
                                        (3, False, False), (3, True, True)):
            with self.subTest(version=version, rotate=rotation):
                rows = list(events(archive(version, rotate=rotation, delayed=True), rotation=True))
                self.assertEqual(rows[0]["gravity"], "rotation" if used else "none")
                self.assertEqual(rows[1]["t_ns"], 250_000_000)
                self.assertEqual(rows[1]["recv_ns"], 260_000_000)
                self.assertEqual(rows[-1], {"end_ns": 511_000_000})

    def test_reject_incomplete_and_reversed_records(self):
        for blob in (archive(complete=False), archive(reverse=True)):
            with self.assertRaises(ValueError):
                list(events(blob, rotation=True))
        for delay in (-1, 250, 1.5, True):
            with self.assertRaises(ValueError):
                list(events(archive(), delay_ms=delay))

    @unittest.skipUnless(shutil.which("node"), "Requires Node.js")
    def test_deadlines_and_missing_recovery(self):
        immediate = replay(archive(delayed=True), rotation=True)
        held = replay(archive(delayed=True), rotation=True, delay_ms=10)
        disabled = replay(archive(), rotation=False)
        self.assertEqual([immediate[k] for k in ("ticks", "usable", "late", "withPressure")],
                         [2, 0, 4, 0])
        self.assertEqual([held[k] for k in ("ticks", "usable", "late", "withPressure")],
                         [2, 1, 0, 1])
        self.assertEqual(disabled["missing"], 2)
        self.assertEqual(disabled["input"]["rotation"], 0)
        self.assertIsNone(disabled["speed"])

    @unittest.skipUnless(shutil.which("node"), "Requires Node.js")
    def test_device_axes_restarts_and_raw_units(self):
        subprocess.run(["node", "--test", str(HERE / "live.test.mjs")],
                       check=True, stdout=subprocess.DEVNULL)

    @unittest.skipUnless(shutil.which("node") and check_logger.jdk(), "Requires JDK and Node.js")
    def test_java_writer(self):
        reports = check_logger.check()
        expected = json.loads((HERE / "synthetic.json").read_text(encoding="utf8"))
        self.assertEqual(set(reports), set(expected))
        for name, sample in reports.items():
            with self.subTest(case=name):
                # The private model is optional, all non-model counts are reproducible offline.
                self.assertEqual(sample, {**expected[name], "speed": None})
                speed = expected[name]["speed"]
                self.assertEqual(speed["missing"], sample["missing"])
                self.assertEqual(speed["stopped"] + speed["moving"], sample["usable"])
                self.assertEqual(sample["usable"] + sample["missing"], sample["ticks"])
                self.assertEqual(sum(sample["input"].values()),
                                 sum(sample["used"].values()) + sample["partial"] + sample["late"])
        self.assertEqual(reports["test"]["ticks"], 480)
        self.assertEqual(reports["test"]["missing"], 480)
        self.assertEqual(reports["test"]["withPressure"], 480)
        self.assertEqual(reports["test"]["late"], 717)
        self.assertEqual(reports["test_10ms"]["late"], 0)
        self.assertEqual(reports["both"]["late"], 9)
        self.assertEqual(reports["both_10ms"]["late"], 0)
        self.assertEqual(reports["both"]["usable"], 8)
        self.assertEqual(reports["both"]["missing"], 4)
        self.assertEqual(reports["field"]["usable"], 0)
        self.assertEqual(reports["pose"]["late"], 2)
        self.assertEqual(reports["pose"]["partial"], 1)
        for state in ("ABSENT", "WAIT", "FAILED", "nogps"):
            self.assertEqual(reports[state]["missing"], 4)
