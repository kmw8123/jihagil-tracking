"""Synthetic-only checks. No official or private trajectories opened."""
import unittest
import json
import numpy as np
from niloc_motion import split, features
from niloc_motion import HERE,digest
from niloc_motion.run import errors,measure,rank,forecasts


def sample(seconds):
    t=np.arange(seconds*200+1)/200
    zero=np.zeros_like(t)
    return {"ACCE":np.column_stack((t,zero,zero,9.81+.2*np.sin(6*t))),
            "GYRO":np.column_stack((t,zero,zero,.3*np.cos(t))),
            "AHRS":np.column_stack((t,zero,zero,np.sin(t/7))),
            "PRES":np.empty((0,2))}


class Tests(unittest.TestCase):
    def test_public_lock_and_totals(self):
        study=json.loads((HERE/"split.json").read_text(encoding="utf8"))
        self.assertEqual(study["split_code"],digest(HERE/"__init__.py"))
        self.assertEqual([sum(study["counts"][p].values())
                          for p in ["fit","selection","internal"]],[26,9,9])
        sealed=json.loads((HERE/"lock.json").read_text(encoding="utf8"))
        for key,sha in sealed["prerequisites"]["sources"].items():
            self.assertEqual(sha,digest(HERE/key))
        report=json.loads((HERE/"internal.json").read_text(encoding="utf8"))
        self.assertEqual(report["frozen_sha256"],digest(HERE/"lock.json"))
        candidates=sealed["selection"]["all"]
        self.assertEqual(report["selected"],max((k for k in candidates if k!="baseline"),
                                               key=lambda k:rank(candidates[k])))
        metrics=report["metrics"]
        self.assertEqual(set(metrics["all"]),{"baseline",report["selected"]})
        for method in metrics["all"]:
            a=metrics["all"][method]
            for item in ["records","seconds","pass3","pass5"]:
                self.assertEqual(a[item],sum(metrics[site][method][item]
                                              for site in ("universityB","officeC")))
            for m in ("3","5"):
                self.assertAlmostEqual(a["rate"+m+"_pct"],100*a["pass"+m]/a["seconds"],places=4)

    def test_grouping(self):
        data={"a":list("abcdefghij"),"b":list("klmnopqrsd")}
        parts=split(data)
        ids=[{x[2] for x in g} for g in parts.values()]
        self.assertEqual(sum(map(len,ids)),19)
        self.assertEqual(len(set.union(*ids)),19)
        self.assertEqual(sum(k==1 for _,k,_ in parts["fit"]),2)
        self.assertEqual(parts,split(data))

    def test_no_future(self):
        full=features.encode(sample(7))
        prev=features.encode(sample(4))
        np.testing.assert_array_equal(prev["t"],[1,2,3,4])
        for key,values in prev.items():
            np.testing.assert_allclose(values,full[key][:4],atol=1.e-6,rtol=0.)

    def test_forbid_extra_label(self):
        with self.assertRaises(ValueError):
            features.encode(dict(sample(2),xy=np.zeros(2)))
        with self.assertRaises(ValueError):
            forecasts({},{"t":[],"x":[],"v":[],"ref":[],"xy":[]})

    def test_no_resets_and_inclusive(self):
        d=measure([errors(np.array([4+0j,3+0j,2+0j]),np.array([1+0j,2+0j,3+0j]))])
        self.assertEqual((d["seconds"],d["pass3"],d["pass5"]),(3,1,2))
        self.assertEqual(d["step_vector_mae_m"],2.)
        self.assertEqual(d["endpoint_mean_m"],6.)
        self.assertGreater(rank(dict(d,pass5=3)),rank(dict(d,pass3=3)))

    def test_direction_error(self):
        d=measure([errors(np.array([-1j]),np.array([1j]))])
        self.assertEqual(d["step_vector_mae_m"],2.)
        self.assertEqual(d["step_length_mae_m"],0.)

    def test_no_mask(self):
        with self.assertRaises(ValueError):
            errors(np.array([1j,np.nan]),np.array([1j,2j]))
        with self.assertRaises(ValueError):
            errors(np.array([1j]),np.array([1j,2j]))
