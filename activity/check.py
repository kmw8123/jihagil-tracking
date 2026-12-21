"""Replay checks using training data and synthetic perturbations only."""
import json
import unittest
import zipfile
import numpy as np
from .experiment import (ZFILE,WEIGHTS,LOCK,digest,partitions,features,read_trial,windows,predict,LABELS)


class Replay(unittest.TestCase):
    @unittest.skipUnless(ZFILE.exists(),"Download to the external cache first")
    def test_disjoint(self):
        with zipfile.ZipFile(ZFILE) as z:
            sets = [{s for s,*_ in rows} for rows in partitions(z).values()]
        self.assertEqual(sum(len(s) for s in sets),len(set.union(*sets)))
        self.assertEqual([len(s) for s in sets],[22,7,7])

    @unittest.skipUnless(ZFILE.exists(),"Download to the external cache first")
    def test_prefix_and_missing(self):
        with zipfile.ZipFile(ZFILE) as z:
            _,_,label,name=partitions(z)["train"][0]
            a = read_trial(z.read(name),LABELS[label])
        b = a.copy()
        b[b[:,0] > a[0,0]+3000,1:] = 1e7
        np.testing.assert_array_equal(next(windows(a)),next(windows(b)))
        masked = (a[:,0] < a[0,0]+100) | (a[:,0] > a[0,0]+2800)
        self.assertIsNone(next(windows(a[masked])))

    @unittest.skipUnless(WEIGHTS.exists(),"Train locally first")
    def test_export(self):
        info=json.loads(LOCK.read_text(encoding="utf8"))
        self.assertEqual(digest(WEIGHTS),info["weights_sha256"])
        w=json.loads(WEIGHTS.read_text(encoding="utf8"))
        x=features(np.tile([0,0,9.81,0,0,0],(150,1)))
        self.assertEqual(int(predict(x[None],w)[0]),LABELS.index("standing"))


if __name__ == "__main__":
    unittest.main()
