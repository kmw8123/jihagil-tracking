"""Check model, train split, causal inputs, floor and position invariants."""
import unittest
import numpy as np
from .train import HERE,observed,encode,match,course,sha,pins,src
from .fusion import combine
from .validate import selection,read

class Checks(unittest.TestCase):
    def test_receipt_order_and_cut(self):
        g=np.array([[0,0,0,3],[.01,.1,.1,4],[.08,.2,.1,5],[.6,.2,.1,7],
                    [1.1,.2,.2,3],[1.6,.2,.1,52],[2.13,.4,.4,5.]])
        t=np.arange(.5,2.1,.5)
        start=np.zeros(4)
        ix,y=observed(g,t,start)
        np.testing.assert_array_equal(ix,[0,2])
        np.testing.assert_array_equal(y[:,0],[.08,1.1])
        raw=np.array([[0.,0,0],[1.,0,0],[np.nan,np.nan,np.nan],[2.,1.,1.]])
        np.testing.assert_array_equal(course(raw),[0,1,0,1+1j])
        packet=encode(g,t,start,raw)
        self.assertEqual(packet[-1].shape,(2,43))
        for i in range(1,5):
            small=encode(g[g[:,0]<=t[i-1]],t[:i],start,raw[:i])
            for a,b in zip(small,packet):np.testing.assert_array_equal(a,b[:len(a)])
        empty=encode(g[:0],t,start,raw)
        self.assertEqual(empty[-1].shape,(0,43))

    def test_no_receipt_after_landmark(self):
        t=np.arange(.5,3.1,.5)
        g=np.array([[.1,0,.001,3],[.51,0,.002,3],[1.2,0,.003,4]])
        y=np.array([[0.,0,0,0],[1.3,0,0,0]])
        inputs=encode(g,t,y[0],np.zeros((len(t),3)))
        mask,_,w=match(inputs,t,y)
        np.testing.assert_array_equal(mask,[True,True,False])
        np.testing.assert_array_equal(w,[.5,.5])

    def test_motion_floor_and_clock(self):
        t=np.arange(1.,15.,.5)
        r=np.c_[np.arange(len(t))*.5,np.zeros((len(t),2))]
        r[18:,2]=1
        start=np.zeros(4)
        gps=((np.arange(len(t)),t,np.arange(len(t))+2j,np.full(len(t),6.),None),np.full(len(t),4.))
        x,c,e=combine(t,r,start,[0,1],.3,gps,'learned_20')
        self.assertTrue(np.all(np.diff(np.where(e[:,0])[0])>=6))
        self.assertTrue(np.all(np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1)<=1.50000001))
        np.testing.assert_array_equal(x[:,2],r[:,2])
        y,counts,_=combine(t,r,start,[0,1],.3,gps,'off')
        np.testing.assert_array_equal(r,y)
        self.assertEqual(counts['gnss'],0)
        self.assertGreater(c['gnss'],1)
        r[2]=np.nan
        self.assertTrue(np.isnan(combine(t,r,start,[0,1],.3,gps,'off')[0][2]).all())

    def test_no_stationary_beacon_or_ambiguous_stairs_as_truth(self):
        r=np.array([[1.,0,0],[2.,0,1],[2.1,0,1]])
        t=np.array([.5,1.,1.5])
        p=(([],[],[],[],None),[])
        def trial(a,b,ok=True):
            return combine(t,r,np.zeros(4),[0,1],.5,p,'off',
                radio=[(3+1j,1,4),None,None],stairs={0:a,1:b},valid_barometer=np.full(4,ok))
        _,n,_=trial({'x':2.2j},{'x':2.2j})
        self.assertEqual((n['radio'],n['stairs']),(0,1))
        for args in [({'x':1j},{'x':1j},False),({'x':50j},{'x':50j}),
                     ({'x':1j},{'y':1j}),({'x':1j,'y':-1j},{'x':1j,'y':-1j})]:
            v,n,_=trial(*args)
            self.assertEqual(n['stairs'],0)
            np.testing.assert_array_equal(v,r)

    def test_locked(self):
        for file in ('fit','validation_seal','validation','dev_seal','dev'):
            d=read(file)
            self.assertEqual(pins(d['source']),d['source'])
        trained=read('fit')
        self.assertEqual({k:v['records'] for k,v in trained['training'].items()},src.TRAIN)
        self.assertEqual(read('validation_seal')['validation'],src.VAL)
        self.assertEqual(read('dev_seal')['development'],src.EVAL)
        self.assertEqual(read('dev_seal')['control'],read('../joint')['prediction'])
        v=read('validation')
        self.assertEqual(selection(v['table']),v['selected'])
        self.assertEqual(v['selected'],read('dev_seal')['profile'])
        self.assertFalse(v['field_verified'] or read('dev')['field_verified'])
        g=read('dev')['group']
        for name,row in g.items():
            scores=row['scores']
            for pair,change in row['compared'].items():
                a,b=pair.split('_to_')
                self.assertEqual(scores[a]['hit5']+change['gained']-change['lost'],scores[b]['hit5'])
            for k in ('off','radio','facility'):
                self.assertEqual(row['updates'][k]['gnss'],0)
            self.assertEqual(scores['facility_fix']['floor'],scores['radio']['floor'])
        for key in ('hit5','hit3','points','transition','transition5','floor','missing'):
            for mode,m in g['all']['scores'].items():
                self.assertEqual(sum(g[s]['scores'][mode][key] for s in src.EVAL),m[key])
        self.assertEqual(g['all']['scores']['joint'],read('../joint')['scores']['all']['joint'])
        self.assertEqual(g['all']['scores']['facility_fix']['hit5'],215)
if __name__=='__main__':unittest.main()
