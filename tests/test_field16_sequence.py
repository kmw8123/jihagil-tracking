import unittest
import numpy as np
from field16 import assessment, model, sequence


def sample(n=201):
    t = np.arange(n)
    field = np.column_stack([np.sin(.1*t+i) for i in range(6)])
    v = .5*np.exp(1j*(t>=40))
    return field,v,v,np.ones(n)


class Profiles(unittest.TestCase):
    def test_arrival_excludes_previous_floor(self):
        arc = np.arange(80)*.5
        eligible = model.within_level(arc,np.array([30,81]))
        self.assertTrue(eligible[29])
        self.assertFalse(eligible[30:50].any())
        self.assertTrue(eligible[50])

    def test_before_first_screen_is_a_miss(self):
        t = np.array([.5,1.])
        y = np.zeros((2,4))
        y[1,0] = .1
        field = dict(full_age=np.zeros(2),full=np.zeros((2,3)))
        d = dict(field_z=np.zeros((2,32),complex),field_p=np.ones((2,32)))
        result = assessment.retrieval((0,0,t,np.zeros(2),y),field,d,'field')
        table = assessment.retrieval_table([result])
        self.assertEqual(table['stale'],dict(n=1,active=0,top=0,any32=0))

    def test_records_only_past_path(self):
        data = sample()
        result = sequence.profile(*data)
        for end in (1,16,21,76,157):
            short = sequence.profile(*(a[:end] for a in data))
            mask = result.tick<end
            np.testing.assert_array_equal(result.tick[mask],short.tick)
            np.testing.assert_array_equal(result.mag[mask],short.mag)
            np.testing.assert_array_equal(result.line[mask],short.line)
        self.assertGreaterEqual(result.tick.min(),19)
        with self.assertRaises(ValueError):
            sequence.profile(*data,reverse=True)

    def test_missing_floor_and_invalid_anchors(self):
        field,v,h,q = sample()
        f = np.zeros(len(v))
        f[90:] = 1
        z = v.cumsum()
        q[50] = 0.
        z[50] = complex(np.nan,np.nan)
        for reverse in [False,True]:
            out = sequence.profile(field,v,h,np.ones_like(q),atlas=(z,f,q),reverse=reverse)
            self.assertTrue(len(out.tick)>50)
            self.assertNotIn(50,out.tick)
            self.assertNotIn(83 if reverse else 96,out.tick)
            self.assertTrue(np.isfinite(out.line).all())

    def test_global_retrieval_and_no_query_id(self):
        data = sample()
        x = sequence.profile(*data)
        keys = set()
        for i,j,feat in sequence.batches(x,x):
            self.assertTrue(np.isfinite(feat).all())
            self.assertEqual(feat.shape[1],59)
            keys.update(zip(i[i==j],j[i==j]))
        self.assertEqual(len(keys),len(x.tick))

    def test_unseen_floor_has_no_results(self):
        data = sample()
        x = sequence.profile(*data)
        ref = model.Reference(x,np.zeros(len(x.tick),complex),np.zeros(len(x.tick)))
        z,p = model.query(*data,np.ones(len(data[0])),ref,None)
        self.assertFalse(p.any())
        self.assertEqual(z.shape,(len(data[0]),32))


if __name__=='__main__':
    unittest.main()
