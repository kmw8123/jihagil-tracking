import unittest
from dataclasses import replace
import numpy as np
from .anchor import Sensors, Start, correction
from .matching import edges, match, Frame, gate_displacement
from .events import Passage, passages

def flight(length=10.,x=0,lower="B1",upper="1F",op=None):
    return dict(a=[x,0,0],b=[x+length,5,0],fromFloor=lower,toFloor=upper,operation=op)

def signals():
    p=np.arange(100)*(.4+0j)
    return Sensors(p,p,np.ones(len(p))*2,np.zeros(len(p)),
                   {36:Passage(36,5,25,5.,0.,1+0j,1.)})

class Anchors(unittest.TestCase):
    def test_no_evidence_no_snap(self):
        s=signals()
        for station,events in (({},s.events),({"stairs":[flight()]},{}),({"gates":[]},s.events)):
            p,_=correction(replace(s,events=events),station)
            np.testing.assert_array_equal(p,s.path)

    def test_direction_level_and_activity(self):
        s=signals()
        stairs={"stairs":[flight()]}
        for station,start in [(stairs,Start("B3")),({"escalators":[flight(op="down")]},Start()),
                              (stairs,Start("B1","exit-2"))]:
            np.testing.assert_array_equal(correction(s,station,start)[0],s.path)
        for attrs in (dict(quiet=.9),dict(straight=.45),dict(dz=-5.),dict(dz=.2)):
            a=replace(s,events={36:replace(s.events[36],**attrs)})
            np.testing.assert_array_equal(correction(a,stairs,Start("B1"))[0],s.path)
        # A descending staircase is legal if we start on the upper level.
        down=replace(s,events={36:replace(s.events[36],dz=-5.)})
        self.assertEqual(correction(down,stairs,Start("1F"))[1][0]["reason"],"span")

    def test_step_is_bounded_and_causal(self):
        s=signals()
        p,log=correction(s,{"stairs":[flight()]})
        np.testing.assert_array_equal(p[:36],s.path[:36])
        self.assertAlmostEqual((p[36]-s.path[36]).real,.35)
        self.assertAlmostEqual(p[-1]-s.path[-1],1.)
        self.assertTrue(log[0]["reason"]=="span")

    def test_diagonal_rotation(self):
        s=signals()
        axis=np.exp(.67j)
        a=replace(s,path=s.path*axis,revised=s.revised*axis,events={36:replace(s.events[36],axis=axis)})
        p,_=correction(a,{"stairs":[flight()]})
        self.assertAlmostEqual(p[-1]-a.path[-1],axis)

    def test_ambiguous_and_consensus(self):
        s=signals()
        p,l=correction(s,{"stairs":[flight(7.),flight(10.)]})
        self.assertEqual(l[0]["reason"],"ambiguous")
        np.testing.assert_array_equal(p,s.path)
        p,l=correction(s,{"stairs":[flight(10.),flight(10.,x=30)]})
        self.assertAlmostEqual(p[-1]-s.path[-1],1.)
        self.assertEqual(l[0]["n"],2)

    def test_motor_agreement_prevents_forcing_full_mesh(self):
        s=signals()
        moving=np.arange(100)*(.2165+0j)
        a=replace(s,path=moving,revised=moving,
                  events={52:replace(s.events[36],tick=52,quiet=1.,dz=4.5,begin=5,end=41)})
        p,l=correction(a,{"escalators":[flight()]})
        self.assertEqual(l[0]["reason"],"motor_agreement")
        np.testing.assert_array_equal(p,moving)

    def test_unreachable_next_landing(self):
        s=signals()
        choices=list(edges({"stairs":[flight()]}))
        matches=match(choices,Start(),[],s.events[36],s.revised)
        e=replace(s.events[36],begin=38,end=58,tick=69)
        v=flight(10,120,"1F","2F")
        v["a"][1],v["b"][1]=5.,10.
        self.assertEqual(match(list(edges({"stairs":[v]})),Start(),matches,e,s.revised),[])

    def test_two_reachable_landmarks(self):
        s=signals()
        d=flight(10.,16.,"1F","2F")
        d["a"][1],d["b"][1]=5.,10.
        s.events[71]=replace(s.events[36],begin=40,end=60,tick=71)
        _,l=correction(s,{"stairs":[flight(),d]},Start("B1"))
        self.assertEqual([r["reason"] for r in l],["span","sequence"])

    def test_gate_pass_and_near_miss(self):
        state=Frame(next(edges({"stairs":[flight()]})),25,1+0j,0.)
        path=np.arange(80)*(.5+0j)
        u=np.full(len(path),2.)
        u[45]=.1
        lines=[("1F",21-1j,21+1j)]
        def probe(lines=lines,path=path,act=u):
            return gate_displacement(state,lines,path,act,50)
        self.assertAlmostEqual(probe(),1.+0j)
        self.assertIsNone(probe(act=u+1.))
        self.assertIsNone(probe(lines=[("1F",21+3j,21+5j)]))
        self.assertIsNone(probe(lines=[("2F",21-1j,21+1j)]))
        self.assertIsNone(probe(path=path*1j))
        bypass=path.copy()
        bypass[44:50]+=4j
        self.assertIsNone(probe(path=bypass))
        self.assertIsNone(probe(path=np.minimum(path.real,22.)+0j))

    def test_walking_gate_detects_relative_pace_dip(self):
        state=Frame(next(edges({"stairs":[flight()]})),25,1+0j,0.)
        v=np.full(80,.65)
        v[44:47]=[.56,.5,.54]
        path=np.cumsum(v)+0j
        gates=[("1F",23-1j,23+1j)]
        u=np.ones(80)*2.
        self.assertIsNotNone(gate_displacement(state,gates,path,u,54,True))
        self.assertIsNone(gate_displacement(state,gates,np.arange(80)*(.65+0j),u,54,True))

    def test_no_plateau_or_gap(self):
        t=np.arange(81)*.5
        h=.4*t
        b=np.c_[t*1e9,t*1e9,1000*np.exp(-h/8434.5)]
        self.assertEqual(list(passages(b,np.ones((len(t),1)),np.ones(len(t),complex))),[])

if __name__=="__main__":
    unittest.main()
