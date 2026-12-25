import json
from hashlib import sha256
from types import SimpleNamespace
import unittest
import numpy as np
from graph_walker.pace import prepare
from pace_wide.check import here,base,wide,graph_extra,observations


class WideCheck(unittest.TestCase):
    def test_no_test_input(self):
        for name in ("test","ff_p3",""):
            with self.assertRaises(ValueError):
                observations(name)

    def test_report(self):
        v=json.loads((here/"distance.json").read_text("utf8"))
        for k,h in v["source"].items():
            self.assertEqual(sha256((here/k).read_text("utf8").encode()).hexdigest(),h)
        prev=json.loads((base/"distance.json").read_text("utf8"))
        self.assertEqual(prev["weights"]["joint"],v["weights"]["joint"])
        self.assertEqual(prev["scores"]["joint"],v["scores"]["joint"])
        self.assertFalse(v["distancePassed"])
        for k in ('all','hand-fast'):
            self.assertGreater(v['brief']['wide'][k],v['brief']['joint'][k])
        self.assertEqual(v["scores"]["wide"]["all"]["10"]["walks"],26)

    def test_cutoff_and_causality(self):
        def calc(tail):
            s=np.arange(0,7.01,.01)
            zero=np.zeros_like(s)
            def r(x):
                return np.column_stack((s,zero,zero,x))
            z=9.81+2*np.sin(2*np.pi*3.2*s)+(s>5.)*tail
            obs=SimpleNamespace(heading=0.,origin=np.zeros(2),sensors={
                'TotalAcceleration':r(z),'Gravity':r(zero+9.81),
                'Gyroscope':r(zero),'Orientation':r(zero)})
            v=prepare(obs)
            return v[0],v[1],wide(v[1],graph_extra(obs,v))
        t,old,new=calc(0.)
        _,_,changed=calc(20.)
        self.assertAlmostEqual(new[-1,19],3.2)
        self.assertLessEqual(old[-1,19],2.6)
        np.testing.assert_allclose(new[t<=5.],changed[t<=5.])
        self.assertGreater(changed[-1,0],5.)
