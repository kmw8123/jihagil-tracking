"""Synthetic fixtures plus anonymous locked aggregates only."""
import unittest
import numpy as np

from . import gate,screen,filter
from .run import HOME,sources,ARMS
from ..ipin.predict import read,sha
from ..ipin.update import locate as immediate
from unseen_site.static_map import locate as unchanged


def pressure(height):
    return np.r_[1000.,1000.*np.exp(-np.asarray(height)/8434.5)]


def track(n=10,direction=1,initial=0):
    q=np.zeros((n,3))
    q[:,0]=initial
    q[4:,2]=direction
    return q


def scene():
    layers={k:np.ones((50,50)) for k in (-1,0,1)}
    return layers,{k:(0j,1+0j,50,50) for k in layers},{}


class Gate(unittest.TestCase):
    def test_stability_and_causality(self):
        for sign in (1,-1):
            q=track(direction=sign)
            pres=pressure(sign*np.array([0,.3,1.,2.,2.5,3.,3.3,3.5,3.5,3.51]))
            anchors={0:{'a':0j},sign:{'a':1j}}
            all_,r,ticks=gate.schedule(q,pres,anchors)
            self.assertEqual(all_,{9:[1j]})
            self.assertEqual(ticks,[5])
            self.assertEqual(r['approved'],1)
            for n in range(5,len(q)):
                prefix,a,_=gate.schedule(q[:n],pres[:n+1],anchors)
                self.assertEqual(prefix,{})
                self.assertEqual(a['unfinished'],1)
            pres[-1]=np.nan
            decisions,r,_=gate.schedule(q,pres,anchors)
            self.assertEqual((decisions,r['interrupted']),({},1))

    def test_not_stationary_only_or_no_pressure(self):
        q=track(40)
        anchors={0:{'a':0j},1:{'a':0j}}
        decisions,r,_=gate.schedule(q,pressure([0]*40),anchors)
        self.assertEqual((decisions,r['timeout']),({},1))
        decisions,r,_=gate.schedule(q,np.full(41,np.nan),anchors)
        self.assertEqual((decisions,r['no_pressure']),({},1))

    def test_approach_and_adjacent_candidates(self):
        self.assertFalse(gate.approach([3j]*6,0j))
        self.assertFalse(gate.approach([0j],0j))
        self.assertFalse(gate.approach([0j,0j]+[20j]*5,0j))
        self.assertTrue(gate.approach([5j,4j],0j))
        q=track()
        pres=pressure([0]*4+[3.5]*6)
        anchors={0:{'a':20j,'b':.5j},1:{'a':20j,'b':1j,'c':0j}}
        decisions,_,ticks=gate.schedule(q,pres,anchors)
        self.assertEqual(decisions,{6:[1j]})
        self.assertEqual(ticks,[2])
        self.assertEqual(gate.schedule(track(initial=25),pres,anchors)[0],{})
        self.assertEqual(gate.schedule(track(direction=2),pres,anchors)[1]['nonadjacent'],1)

    def test_no_future_injection(self):
        d=scene()
        raw=track()
        n=len(raw)
        obs=[None]*n
        w=dict(start=np.zeros(4),phase=np.ones(n,dtype=complex),
               phi=np.zeros(n),turn=np.zeros(n),hasgyro=True,p=pressure([0]*4+[3.5]*6))
        anchors={0:{'a':0j},1:{'a':1j}}
        ref=unchanged(w,raw,d,obs)
        now,im=immediate(w,raw,d,obs,anchors)
        acts=gate.schedule(raw,w['p'],anchors)[0]
        late,ap=filter.locate(w,raw,d,obs,acts)
        self.assertEqual((np.flatnonzero(im).tolist(),np.flatnonzero(ap).tolist()),([4],[6]))
        np.testing.assert_array_equal(late[:6],ref[:6])
        np.testing.assert_array_equal(late[:,2],now[:,2])
        self.assertFalse(np.array_equal(late[6:],ref[6:]))
        w['turn'][7:]=1.4
        obs[7:]=[(.8j,1,.3)]*3
        w['p'][8:]=np.nan
        altered,_=filter.locate(w,raw,d,obs,gate.schedule(raw,w['p'],anchors)[0])
        np.testing.assert_array_equal(altered[:7],late[:7])


class Guard(unittest.TestCase):
    def test_crossing(self):
        d=scene()
        d[0][0][:,27]=0
        self.assertEqual(screen.segment(d,0,-1j,1j),'clear')
        self.assertEqual(screen.segment(d,0,-1,1.5),'ink')
        self.assertEqual(screen.segment(d,0,1.5,-1),'ink')
        self.assertEqual(screen.segment(d,0,20j,0j),'outside')
        self.assertEqual(screen.segment(d,1,-1,1.5),'clear')
        self.assertEqual(screen.segment(d,3,-1,1.5),'outside')

    def test_decline_added_chord(self):
        d=scene()
        d[0][0][:,27]=0
        base=np.zeros((5,3))
        alt=base.copy()
        alt[2:,0]=1.
        at=[False,False,True,False,False]
        show,a=screen.display(base,alt,at,.25,d)
        np.testing.assert_array_equal(show,base)
        self.assertEqual(a['declined'],3)
        free,_=screen.display(base,alt,at,.25,d,guard=False)
        count=screen.inspect(d,base,free)
        self.assertEqual((count['chord_ink'],count['changed_ink']),(3,1))
        inherited=screen.inspect(d,free,free)
        self.assertEqual(inherited['inherited_ink'],1)

    def test_blocked_rollback_is_a_failure(self):
        d=scene()
        d[0][0][:,27]=0
        base=np.zeros((5,3))
        base[2:,0]=1.
        alt=base.copy()
        alt[1,0]=-.5
        show,a=screen.display(base,alt,[False,True,False,False,False],.25,d)
        self.assertEqual(a['rollback_missing'],1)
        self.assertTrue(np.isnan(show[2]).all())
        np.testing.assert_array_equal(show[3:],base[3:])
        self.assertEqual(screen.inspect(d,base,show)['missing'],1)

    def test_do_not_extend_through_missing(self):
        d=scene()
        base=np.zeros((4,3))
        changed=base.copy()
        changed[:,0]=2
        changed[2]=np.nan
        out,_=screen.display(base,changed,[False,True,False,False],.25,d)
        self.assertAlmostEqual(out[1,0],1.5)
        self.assertTrue(np.isnan(out[2]).all())
        np.testing.assert_array_equal(out[3],base[3])


class Regression(unittest.TestCase):
    def test_frozen(self):
        locked=read(HOME/'sealed.json')
        summary=read(HOME/'summary.json')
        self.assertEqual(locked['source'],sources())
        self.assertEqual(locked['source'],read(HOME/'design.json'))
        self.assertEqual(summary['locked_sha256'],sha(HOME/'sealed.json'))
        self.assertTrue(locked['prefix_verified'])
        self.assertEqual(locked['hashes']['joint'],read(HOME.parent/'joint.json')['prediction'])
        self.assertEqual(locked['hashes']['radio'],read(HOME.parent/'radio.json')['prediction'])
        for name in ARMS:
            s=summary['scores'][name]
            self.assertEqual(s['all']['points'],607)
            self.assertEqual(s['first']['points'],39)
            self.assertEqual(s['all']['transition5'],s['first']['hit5'])
            self.assertEqual(s['no_pressure']['hit5'],summary['scores']['joint']['no_pressure']['hit5'])
            self.assertEqual(sum(summary['first_mark_reasons'][name].values()),39)
            self.assertEqual(sum(s['all'][k] for k in
                             ('hit5','xy_only','floor_only','both','missing')),607)
        for k in ('changed_ink','chord_ink','changed_outside','chord_outside'):
            self.assertEqual(locked['walls']['settled'].get(k,0),0)
        self.assertEqual(summary['scores']['joint']['all']['hit5'],146)


if __name__=='__main__':
    unittest.main()
