import unittest
from dataclasses import replace
import numpy as np
from experiments.domestic_anchors.anchor import Sensors
from experiments.domestic_anchors.matching import Frame,Edge,Start
from .turns import turns,Turn
from .geometry import Plan
from .landmarks import Pick,project,agree,apply
from .confirmed import Link,guarded
from .early import early_links
from experiments.domestic_anchors.events import Passage

def grid(kind,wall=False):
    v=np.arange(161)*.15-12
    x,y=np.meshgrid(v,-v)
    mask=(abs(y)<=1.1)
    if kind=="corner":
        mask=(mask&(x<=1.1))|((y>=-1.1)&(abs(x)<=1.1))
    elif kind=="cross":
        mask=mask|(abs(x)<=1.1)
    elif kind=="tee":
        mask=(mask&(x<=1.1))|(abs(x)<=1.1)
    elif kind=="hall":
        mask=np.ones_like(mask)
    surface=(abs(x-1.2)<.05)&wall
    return Plan.build("B1",-12.,-12.,.15,mask,surface)

def curve():
    t=np.arange(60)-20
    path=.55*(np.minimum(t,0)+1j*np.maximum(t,0))
    e=Edge("a","stairs","","B2","B1",-15+0j,-11+0j,-5,5.)
    s=Frame(e,0,1+0j,0.)
    return path,Turn(38,20,0j,1+0j,1j,90.,(s,))

class TestPlanar(unittest.TestCase):
    def test_no_invented_wall_at_hole_or_map_boundary(self):
        p=grid("corner")
        self.assertEqual(p.sample(1000+0j,True),0)
        self.assertEqual(p.sample(3+0j,True),0)
        self.assertFalse(np.isfinite(p.wall_distance(np.array([0j]),1)[0]))
        self.assertTrue(np.isfinite(grid("tee",True).wall_distance(np.array([0j]),1)[0]))
    def test_free_hallway_is_not_a_junction(self):
        for name in ("straight","corner","hall"):
            self.assertFalse(grid(name).branches(np.array([0j]),1,1j)[0])
    def test_measured_arms_must_exist(self):
        for name in ("cross","tee"):
            p=grid(name)
            self.assertTrue(p.branches(np.array([0j]),1,1j)[0])
            self.assertTrue(p.branches(np.array([0j]),1,-1j)[0])
        self.assertFalse(grid("tee").branches(np.array([0j]),1,1)[0])
    def test_elbow_support_and_opposite_turn(self):
        path,t=curve()
        items=project(grid("corner",True),t.states[0],t,path)
        self.assertIn("turn",[i.kind for i in items])
        self.assertIn("wall",[i.kind for i in items])
        rev=replace(t,outgoing=-1j,angle=-90.)
        self.assertFalse(project(grid("corner",True),t.states[0],rev,path.conjugate()))
        self.assertFalse(project(grid("hall"),t.states[0],t,path))
    def test_no_motion_or_straight_line(self):
        for p in (np.zeros(60,dtype=complex),np.arange(60,dtype=complex)):
            s=Sensors(p,p,np.zeros(60),np.zeros(60),{})
            self.assertFalse(list(turns(s,{},Start())))
    def test_turn_sign_and_receipt(self):
        path,t=curve()
        for p,d in [(path,1),(path.conjugate(),-1)]:
            s=Sensors(p,p,np.ones(60),np.zeros(60),{})
            ev=list(turns(s,{},Start()))
            self.assertEqual(len(ev),1)
            self.assertAlmostEqual(ev[0].angle,90*d)
            self.assertEqual(ev[0].tick-ev[0].bend,18)
            self.assertFalse(list(turns(replace(s,slope=np.ones(60)*.3),{},Start())))
    def test_no_registration_no_planar_update(self):
        p,t=curve()
        q,h=apply(p,[(replace(t,states=()),[])])
        self.assertFalse(h)
        np.testing.assert_array_equal(p,q)
    def test_no_double_correction_and_causal_smoothing(self):
        p,t=curve()
        opts=[Pick(k,2+0j,1.,0.,1) for k in ("turn","junction","wall")]
        q,h=apply(p,[(t,opts)])
        self.assertEqual(len(h),1)
        np.testing.assert_array_equal(p[:38],q[:38])
        self.assertAlmostEqual(q[-1]-p[-1],1.)
        self.assertAlmostEqual(q[38]-p[38],.30)
    def test_conflicting_frames_or_weak_support(self):
        a=Pick("turn",2+0j,1.,0.,1)
        self.assertIsNone(agree([a],4))
        self.assertIsNone(agree([a,replace(a,delta=-1+0j)],2))
    def test_link_does_not_modify_history(self):
        p,t=curve()
        r=Link(45,20,1+0j,("turn",))
        q,log=guarded(p,[],[r],{},("turn",))
        self.assertEqual(len(log),1)
        np.testing.assert_array_equal(p[:45],q[:45])
        self.assertAlmostEqual(q[-1]-p[-1],1.)
        q,h=guarded(p,[],[r],{},("wall",))
        np.testing.assert_array_equal(p,q)
        self.assertFalse(h)
    def test_no_label_or_unsupported_geometry(self):
        p,t=curve()
        r=Link(45,-1,1+0j,())
        q,log=guarded(p,[],[r],{})
        np.testing.assert_array_equal(p,q)
        self.assertFalse(log)

    def test_early_ambiguity_with_and_without_map_support(self):
        p,t=curve()
        s=Sensors(p,p,np.ones(60),np.zeros(60),{})
        e=Passage(25,0,10,3.,0.,1+0j,1.)
        tied=[(.82,6.,("turn",)),(.8,10.,("turn",))]
        self.assertFalse(list(early_links(s,[(t,e,tied)],("turn",))))
        self.assertFalse(list(early_links(s,[(t,e,tied)],("wall",))))
        adverse=[(.72,6.,("junction",)),(.96,10.,())]
        self.assertFalse(list(early_links(s,[(t,e,adverse)],("junction",))))
        good=[(.87,6.,("turn",)),(.56,10.,("turn",))]
        links=list(early_links(s,[(t,e,good),(t,e,good)],("turn",)))
        self.assertEqual(len(links),1)
        self.assertEqual(links[0].tick,t.tick)
        self.assertAlmostEqual(links[0].displacement,.25+0j)

if __name__=="__main__":
    unittest.main()
