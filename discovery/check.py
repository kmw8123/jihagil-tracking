"""No real scoring entries are read. Fake the scoring API for schema checks."""
import unittest
import numpy as np
from .ipin2020 import BASE, GT_PATH, scoring_refs, split_members, SITE


class Fixture:
    def namelist(self):
        return [BASE+part+"/"+str(i)+".txt"
                for part,n in [("01-Training",78),("02-Validation",13),("03-Evaluation",1)]
                for i in range(n)] + [GT_PATH]

    def read(self, name):
        assert name==GT_PATH
        return ("\n".join(f"{1594203133000+500*i},7.5,49.8,2" for i in range(82))).encode()


class Test(unittest.TestCase):
    def test_scoring_schema_with_fake_data(self):
        z = Fixture()
        refs = scoring_refs(z, split_members(z.namelist())["test"][0])
        np.testing.assert_array_equal(refs[1],[.5,49.8,7.5,2])
        self.assertEqual(refs.shape,(82,4))
        with self.assertRaises(ValueError):
            scoring_refs(z, "training.txt")

    @unittest.skipUnless((SITE/"development_counts.json").exists(), "private cache missing")
    def test_development_cache(self):
        for part,n in (("train",78), ("validation",13)):
            self.assertEqual(len(list((SITE/part).glob("*.npz"))),n)
            for i in range(n):
                with np.load(SITE/part/f"{part}-{i:03}.npz",allow_pickle=False) as f:
                    self.assertEqual(set(f.files),{"ACCE","GYRO","PRES","GNSS","POSI"})
                    for key in f.files:
                        a = f[key]
                        self.assertEqual(a.shape[1], 2 if key=="PRES" else 4)
                        self.assertTrue((np.diff(a[:,0])>=0).all())
                        self.assertTrue(np.isfinite(a).all())
                    self.assertTrue(np.isin(f["POSI"][:,3],[1,2,3,4,5]).all())


if __name__ == "__main__":
    unittest.main()
