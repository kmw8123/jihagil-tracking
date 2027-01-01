import unittest
import numpy as np

from experiments.domestic import motion, state, engine
from . import labels as cohort

def mock_record(n=20):
    return dict(t=np.arange(n)*.5,ref=np.arange(n)*.5j,cam=np.ones(n,dtype=complex),
                ids=np.zeros(n,int),complete=True)

class DomesticTests(unittest.TestCase):
    def test_cuts(self):
        a=mock_record()
        a["ids"][9:]=1
        self.assertTrue(np.isnan(motion.labels(a)[9]))
        errors=cohort.evaluate(a,a["ref"])
        self.assertEqual(cohort.metrics(errors)["missing"],11)
        self.assertEqual(cohort.metrics(errors)["along3"],4)

    def test_lateral_and_pause(self):
        a=mock_record()
        path=a["ref"].copy()
        path[5:]+=10
        e=cohort.evaluate(a,path)
        self.assertEqual(cohort.metrics(e)["along3"],15)
        self.assertEqual(cohort.metrics(e)["radial3"],0)
        a["ref"][:]=0
        self.assertEqual(cohort.metrics(cohort.evaluate(a,path))["along3"],0)

    def test_lag(self):
        x=dict(head=np.ones(32,complex),start=2)
        late=np.zeros(32);late[6]=2.
        path=motion.integrate(x,np.zeros(32),late)
        self.assertTrue((path[:6+motion.LAG]==0).all())
        self.assertEqual(path[6+motion.LAG],1.)

    def test_delayed_baro(self):
        b=np.array([[0.,1.e9,1000],[1.e9,4.e9,1000.1]])
        v=state.slope_window(b,np.arange(5))
        self.assertTrue((v[:4]==0).all())
        self.assertLess(v[4],0)

    def test_no_location_or_reference_input(self):
        import inspect
        self.assertEqual(list(inspect.signature(engine.Pedestrian.estimate).parameters),
                         ["self","acc","gyro","baro","t","ios","start"])

    def test_platforms_are_independent(self):
        records={}
        inputs={}
        for name,ios in [("phone_a",False),("phone_b",True)]:
            a=mock_record(80)
            a.update(ios=ios,h=np.zeros(80))
            z=np.zeros((80,24))
            z[:,0]=z[:,5]=1.8
            z[:,15]=1.8
            z[:,18]=1.
            if ios:
                z[40:,21]=.4
            else:
                z[40:,21]=.18
            inputs[name]=dict(now=z,late=z,slow=np.zeros((80,23)),start=2.,head=np.full(80,1j))
            records[name]=a
        model=engine.Pedestrian.train(records,inputs)
        self.assertEqual(model.supported.tolist(),[False,True])
        for a in records.values():
            a["ios"]=not a["ios"]
        self.assertEqual(engine.Pedestrian.train(records,inputs).supported.tolist(),[True,False])

    def test_cadence(self):
        t=np.arange(400)*.01
        a=np.c_[t*1.e9,t*1.e9,t*0,t*0,9.8+1.5*np.cos(2*np.pi*1.85*t)]
        self.assertLess(abs(motion.step(a)[0]-1.85),.05)
