"""In-memory fixtures only. No model weights, map, station files or field recordings."""
import contextlib
from io import StringIO
import json
import unittest
from unittest.mock import patch

import numpy as np

from field_eval.check import synthetic as v1
from field_integrity import inspect,checked,Rejected
from field_integrity import __main__ as cli
from field_integrity.audit import sample
from field_integrity import reproduce as r


class Integrity(unittest.TestCase):
    def test_expiry_inclusive_and_future_unavailable(self):
        q = np.array([.199999999,.20,.26,.260000001,.30])
        events = np.array([[100000000,200000000],[270000000,300000000]],dtype=np.int64)
        idx,old,fresh = sample(events,q,.16)
        np.testing.assert_array_equal(idx,[-1,0,0,0,1])
        np.testing.assert_array_equal(old,[False,True,True,True,True])
        np.testing.assert_array_equal(fresh,[False,True,True,False,True])
        np.testing.assert_array_equal(sample(events[:1],q[:-1],.16)[2],fresh[:-1])

    def test_clean_and_late_distinguished_from_low_rate(self):
        clean = r.timing()
        late = r.timing(delay=490_000_000)
        slow = r.timing(stride=5)
        self.assertTrue(clean["integrity"]["accepted"])
        for result in (clean,late,slow):
            self.assertEqual((result["legacy_imu"],result["legacy_magnetic"]),(18,18))
        l,s = (record["integrity"]["counts"] for record in (late,slow))
        self.assertEqual((l["fresh_imu_ticks"],l["under_rate_ticks"],l["late_imu_ticks"]),(0,0,18))
        self.assertEqual((s["fresh_imu_ticks"],s["under_rate_ticks"],s["late_imu_ticks"]),(18,18,0))
        self.assertEqual(slow["integrity"]["reasons"],["under_rate_ticks"])
        self.assertEqual(l["fresh_pair_ticks"],0)
        self.assertEqual(l["expired_magnetic"],180)
        self.assertEqual(s["expired_acc"],0)

    def test_optional_clocks(self):
        for key,delay,reason in (("magnetic",490_000_000,"expired_magnetic"),
                                 ("rotation",300_000_000,"expired_rotation"),
                                 ("baro",1_300_000_000,"expired_pressure")):
            group = {"evaluate":[r.synthetic("one",delay=delay,channels=(key,))]}
            self.assertIn(reason,inspect(group,magnetic=True)["reasons"])
            if key!="baro":
                self.assertTrue(inspect(group)["accepted"])
        slow_mag = r.synthetic("one",stride=10,channels=("magnetic",))
        self.assertIn("sparse_field_ticks",inspect({"train":[slow_mag]},magnetic=True)["reasons"])

    def test_copies_before_filtering_and_across_roles(self):
        for kw in (dict(shift_first=1_000_000),dict(origin=10_000_000,alternate=True),
                   dict(delay=510_000_000)):
            pair = r.duplicate(**kw)
            self.assertTrue(pair["legacy_accepted"])
            self.assertFalse(pair["accepted"])
            self.assertIn("duplicate_imu",pair["reasons"])
        groups = dict(train=[r.synthetic("x")],validation=[r.synthetic("x",seed=2)])
        self.assertEqual(inspect(groups)["reasons"],["duplicate_sessions"])
        groups["validation"] = [r.synthetic("y",seed=2)]
        self.assertTrue(inspect(groups)["accepted"])
        groups["evaluate"] = [r.synthetic("another",alternate=True)]
        with self.assertRaises(Rejected) as error:
            checked(groups)
        self.assertEqual(error.exception.report["reasons"],["duplicate_imu"])

    def test_missing_inputs_are_never_duplicates(self):
        files = [v1("a",missing=True),v1("b",missing=True)]
        a = inspect(dict(evaluate=files))
        self.assertFalse(a["accepted"])
        self.assertEqual(a["counts"]["missing_imu"],2)
        self.assertEqual(a["counts"]["duplicate_imu"],0)
        self.assertEqual(a["counts"]["empty_walks"],2)
        with self.assertRaises(ValueError):
            inspect(dict(train=[]))

    def test_cli_prevents_partial_scoring_and_hides_identifiers(self):
        args = ["--app","app","--station","gangnam","--node-map","points",
                "--train","secret_a","--evaluate","secret_b"]
        a = r.synthetic("private_session").getvalue()
        b = r.synthetic("copy",shift_first=1_000_000).getvalue()
        c = r.synthetic("new",seed=2).getvalue()
        for query,status in ((b,1),(c,0)):
            out = StringIO()
            with patch("pathlib.Path.read_bytes",side_effect=[a,query]), \
                    patch.object(cli.score,"run",return_value={"sessions":1}) as run, \
                    contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(args),status)
            self.assertNotIn("private_session",out.getvalue())
            self.assertNotIn("secret",out.getvalue())
            self.assertNotIn("sha256",out.getvalue())
            doc = json.loads(out.getvalue())
            if status:
                run.assert_not_called()
                self.assertNotIn("score",doc)
            else:
                run.assert_called_once()
                self.assertEqual([f.read() for f in run.call_args.args[2]],[c])
                self.assertEqual(doc["score"],{"sessions":1})

    def test_magnetic_preflight_before_models_and_maps(self):
        args = ["--app","app","--station","gangnam","--survey","points","--magnetic",
                "--reference","one","--evaluate","two"]
        a = r.synthetic("survey").getvalue()
        b = r.synthetic("other",seed=2,delay=490_000_000,channels=("magnetic",)).getvalue()
        c = r.synthetic("fresh",seed=2).getvalue()
        for query,status in ((b,1),(c,0)):
            out = StringIO()
            with patch("pathlib.Path.read_bytes",side_effect=[a,query]), \
                    patch.object(cli.score,"read_table",return_value={}), \
                    patch("stationmap.load_station") as station, \
                    patch.object(r.field,"models") as model, \
                    patch.object(r.field,"aggregate",return_value={}) as grade, \
                    contextlib.redirect_stdout(out):
                self.assertEqual(cli.main(args),status)
            if status:
                model.assert_not_called()
                station.assert_not_called()
                grade.assert_not_called()
                self.assertEqual(json.loads(out.getvalue())["integrity"]["reasons"],["expired_magnetic"])
            else:
                grade.assert_called_once()
                refs,queries = grade.call_args.args[:2]
                self.assertEqual((refs[0].read(),queries[0].read()),(a,c))
                self.assertTrue(grade.call_args.args[4])

    def test_clipped_error_and_empty_audit(self):
        with contextlib.redirect_stderr(StringIO()) as err:
            with patch.object(cli,"inspect",side_effect=OSError("private_zip")):
                self.assertEqual(cli.main(["--evaluate","private_zip"]),2)
        self.assertNotIn("private_zip",err.getvalue())
        with self.assertRaises(ValueError):
            inspect({})

    def test_reproduce_saved_counts_and_source(self):
        self.assertEqual(r.report(),json.loads(r.OUTPUT.read_text("utf8")))


if __name__=="__main__":
    unittest.main()
