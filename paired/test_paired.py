"""No datasets or station assets required."""
import unittest,json
import numpy as np
from .cache import ROOT,HERE,checksum
from .revision import discordance
from .score import tables
from .channel import confirm
from .landings import correction
from .station import fuse
from .bridge import locate
from station_context.test_tracker import link

class Test(unittest.TestCase):
    def test_frozen(self):
        hashes=json.loads((HERE/'lock_protected.json').read_text())
        for name,sha in hashes.items():
            self.assertEqual(sha,checksum(ROOT/name),name)

    def test_cross(self):
        errors=np.array([[3,1,0],[5,0,1],[5.01,0,1],[9,1,0],[np.inf,0,0]])
        m=tables(errors)
        self.assertEqual([m[k] for k in ('pass5','wrong_floor_only','wrong_xy_only','wrong_both','missing')],[1]*5)
        self.assertEqual(m['floor_count'],2)
        r=discordance(errors,errors[::-1])
        self.assertEqual((r['joint_gain'],r['joint_loss']),(1,1))

    def test_correct_and_no_leak(self):
        p=np.tile([.1,.8,.1],(70,1))
        x=np.zeros(70)
        p[20]=np.nan
        f=confirm(x,np.arange(3),p,.7,32)
        self.assertTrue(np.all(f[:52]==0))
        self.assertTrue(np.all(f[52:]==1))
        self.assertTrue(np.array_equal(f[:40],confirm(x[:40],np.arange(3),p[:40],.7,32)))
        self.assertTrue(np.array_equal(x,confirm(x,np.arange(3),p*np.nan,.7,32)))

    def test_ambiguous(self):
        z=np.zeros(16,dtype=complex)
        self.assertIsNone(correction(z,14,[(0,6,10),(0,-6,10)],30))
        self.assertIsNone(correction(z,14,[(100,106,10)],15))
        self.assertEqual(correction(z,14,[(0,6,10)],15),(0,6,10))

    def test_bridge_prefix(self):
        g=dict(levels=np.arange(2),height=4.,xyz=np.array([[0,0,0],[10,0,0],[14,0,4],[20,0,4]]))
        def run(n):
            i=np.arange(n)
            d=dict(ref=0j,t=i/2,gyro=np.ones(n,dtype=complex),old=np.ones(n),az=np.ones(n),
                   floor=(i>=18).astype(float),valid=i>=0,gps=np.full((n,3),np.inf),turn=np.zeros(n))
            return locate(d,g,{(0,1):[(8+0j,14+0j,12.)]},0,limit=38,reset=.6)
        p,n=run(60)
        self.assertEqual(n,1)
        for size in (7,19,22,47):
            np.testing.assert_allclose(run(size)[0],p[:size])
        self.assertEqual(run(19)[1],0)

    def test_map_wins(self):
        e=link(kind='escalator',target=-2)
        x=np.minimum(np.arange(25)*.5,10.)
        base=np.c_[x,x*0,x*0-1]
        out=list(fuse([e],0,np.arange(25)/2,base,[None]*25,[6]*25))
        self.assertEqual(out[8][0],0)
        self.assertEqual(out[-1][0],-2)
        mid=np.r_[x[:11],x[:11][::-1]]
        back=np.c_[mid,mid*0,mid*0-1]
        self.assertTrue(all(r[0]==0 for r in fuse([e],0,np.arange(22)/2,back,[None]*22,[6]*22)))

    def test_lift_requires_height_to_name_floor(self):
        e=link(kind='elevator',target=-2,length=0.)
        out=list(fuse([e],0,np.arange(20)/2,np.zeros((20,3)),[None]*20,[4]*20))
        self.assertEqual(out[-1],(None,'elevator','down'))
        h=np.r_[np.linspace(0,-8,15),np.full(12,-8.)]
        x=np.zeros(len(h))
        x[-5:]=np.arange(1.,6.)*.45
        out=list(fuse([e],0,np.arange(len(h))/2,np.c_[x,x*0,x*0-2],h,[4]*len(x)))
        self.assertIsNone(out[-6][0])
        self.assertEqual(out[-1][0],-2)

    def test_change_in_wifi_support_never_sets_floor_or_uses_future(self):
        from .xy_radio import adjust
        times=np.arange(1.,6.,.5)
        p=np.zeros((len(times),3))
        p[8:,2]=1
        loc=np.array([[3.,0.,0.],[4.,0.,1.]])
        support=(np.array([1.1,3.1,6.]),np.array([[1.,0.],[0.,1.],[1.,0.]]),loc)
        moved=adjust(p,times,support,.1,.65,25.)
        np.testing.assert_array_equal(moved[:,2],p[:,2])
        self.assertEqual(moved[0,0],0)
        self.assertGreater(moved[1,0],0)
        self.assertEqual(moved[8,0],0)
        for n in range(1,len(times)):
            np.testing.assert_allclose(moved[:n],adjust(p[:n],times[:n],support,.1,.65,25.))
        np.testing.assert_array_equal(adjust(p,times,(np.empty(0),np.empty((0,2)),loc),.1,.65,25.),p)

    def test_assisted_consistency(self):
        from .xy_radio import lock
        self.assertEqual(lock(),json.loads((HERE/'lock_xy_radio.json').read_text()))
        for part in ('test','validation'):
            a=json.loads((HERE/(part+'_assisted.json')).read_text())
            r=a['results']
            p=json.loads((HERE/(part+'_protected.json')).read_text())['results']
            b=json.loads((HERE/(part+'_baseline.json')).read_text())
            for k,d in r.items():
                self.assertEqual(d['floor_count'],p[k]['floor_count'])
                self.assertEqual(d['pass5']+d['wrong_xy_only']+d['wrong_floor_only']+
                                 d['wrong_both']+d['missing'],d['references'])
            self.assertEqual(r['all']['pass5']-b['all']['pass5'],a['delta']['joint_gain']-a['delta']['joint_loss'])
            for k in ('2019','2020','2025'):self.assertEqual(r[k],p[k])
