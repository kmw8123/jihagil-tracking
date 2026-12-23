from unittest import TestCase
import numpy as np
from pressure_pair.filter import Posterior,transition


class Transition(TestCase):
    def setUp(self):
        self.f=[-2,0,1]
        self.p=Posterior(self.f,-2,np.eye(3))

    def test_transition_from_training(self):
        y=np.array([[0,0,0,0],[15,0,0,-2],[45,0,0,-2]])
        a,n=transition([dict(mark=y)],self.f)
        self.assertEqual(n,1)
        np.testing.assert_allclose(a.sum(1),1.)
        self.assertTrue((a>0).all())
        self.assertGreater(a[1,0],a[1,2])
        self.assertGreater(a[0,0],a[1,1])

    def test_invalid_labels(self):
        for end,f in [(0.,0),(1.,5),(float('nan'),1.)]:
            with self.assertRaises(ValueError):
                transition([dict(mark=np.array([[0,0,0,0],[end,0,0,f]]))],self.f)
        with self.assertRaises(ValueError):
            Posterior([0,1],0,np.ones((2,2)))

    def test_missing_packets_do_not_change_display(self):
        p=Posterior(self.f,1,np.tile([.9,.1,0.],(3,1)))
        for k in range(100):
            self.assertEqual(p.update(1),1)

    def test_does_not_skip_unseen_floor_numbers(self):
        self.assertEqual(self.p.update(-2),-2)
        self.assertEqual(self.p.update(0),0)
        self.assertAlmostEqual(self.p.p.sum(),1.)
        self.assertAlmostEqual(self.p.p[1],.85)

    def test_no_replay_after_radio_lead(self):
        p=Posterior(self.f,-2,np.eye(3)*.97+.01)
        self.assertEqual(p.update(-2,radio=[0,1,0]),-2)
        for _ in range(7):
            p.update(-2,radio=[0,1,0])
        self.assertEqual(p.update(0),0)
        self.assertGreater(p.p[1],.85)

    def test_sequence_prefix(self):
        def simulate(values):
            p=Posterior(self.f,-2,np.eye(3)*.97+.01)
            return [p.update(-2,radio=x) for x in values]
        first=[[.1,.8,.1]]*7
        self.assertEqual(simulate(first),simulate(first+[[0.,0.,1.]]*8)[:7])
        self.assertEqual(simulate(first)[-1],0)
