"""Receiver boundaries, paired replay parity and integrity. All sensor inputs synthetic."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from radio_gate import fixed as f


KEYS=(np.array([7,8]),np.array([2]))


def sample(stamps, *, kinds=None, launch=1000., duration=160.):
    t=np.arange(.5,duration+.001,.5)+launch
    when=np.asarray(stamps,float)+launch
    kinds=np.zeros(len(when),int) if kinds is None else np.array(kinds,int)
    return dict(t=t,mag=np.tile([38.,-2.,13.],(len(t),1)),valid=np.ones(len(t),bool),
                time=when,age=np.zeros(len(when)),db=np.full(len(when),-64.),
                source=np.where(kinds==0,7,2),kind=kinds)


def fixture():
    w=sample([.31,.5,4.,21.,30.,35.,76.,79.],kinds=[1,0,0,0,1,0,1,0],duration=80.)
    n=len(w['t'])
    base=np.zeros((n,3))
    base[:,0]=np.arange(n)*.15
    base[n//2:,2]=1
    a=dict(t=w['t'],v=np.full(n,.15+0j),base=base)
    centres=np.array([[0,0,0],[0,7,4],[1,14,6],[1,21,3]],float)
    rng=np.random.default_rng(314)
    width=f.s.g.learn.features(w,a['v'],base[:,2],KEYS,'research').shape[1]
    net=dict(centres=centres,A=rng.normal(size=(width,7))*.1,b=np.ones(7),
             B=rng.normal(size=(7,6))*.4,c=np.ones(6),C=rng.normal(size=(6,4)),d=np.zeros(4))
    grid=f.s.field.Grid(centres,np.full(4,.25))
    return w,a,net,grid


class ReceiverTests(unittest.TestCase):
    def test_dropout_uses_completion_not_observation_or_tick(self):
        times=[0,.1,29.99,30.,30.01,74.999,75.,104.999,105.,149.9,150.,160.,160.1]
        w=sample(times,kinds=[0,1,0,0,1,0,1,1,0,0,1,0,0])
        w['age'][:]=3.
        keep,p=f.select(w,KEYS,'dropout')
        np.testing.assert_allclose(keep['time']-1000,[.1,29.99,75.,104.999,150.,160.])
        # Receipt at 29.99s is first delivered at tick 30.0s.
        np.testing.assert_array_equal(np.flatnonzero(p[:,0]),[59,319])
        np.testing.assert_array_equal(np.flatnonzero(p[:,1]),[0,149,209,299])
        for k in f.SENSOR:
            np.testing.assert_array_equal(keep[k],w[k])
        # Changing the absolute time origin does not change a launch-relative mask.
        shifted={**w,'time':w['time']+500.,'t':w['t']+500.}
        np.testing.assert_array_equal(f.select(shifted,KEYS,'dropout')[1],p)

    def test_sparse_keeps_valid_batches_not_all_packets(self):
        w=sample([1.,2.,3.,4.,4.,4.,20.,33.99,34.,40.,64.],kinds=[0,0,0,0,0,1,1,0,0,1,0])
        w['source'][0]=301
        w['age'][1]=5.1
        w['db'][2]=-104.
        w['age'][3]=5.
        w['source'][4]=8
        keep,p=f.select(w,KEYS,'sparse')
        np.testing.assert_array_equal(keep['time']-1000.,[4.,4.,34.,64.])
        self.assertFalse(p[:,1].any())
        self.assertEqual(p[:,0].sum(),3)
        full,q=f.select(w,KEYS,'full')
        self.assertTrue(q[7].all())
        self.assertEqual(len(full['time']),8)
        self.assertFalse(np.any(p & ~q))

    def test_no_hidden_transmitter_or_label_input(self):
        w=sample([10.,11.],kinds=[0,1])
        self.assertFalse(f.select(w,KEYS,'off')[1].any())
        for m in f.MODES:
            self.assertFalse(f.select(sample([]),KEYS,m)[1].any())
            self.assertFalse(f.select(w,(np.array([],int),np.array([],int)),m)[1].any())
        for k in ('z','mark','POSI','f'):
            with self.assertRaises(ValueError):
                f.select({**w,k:np.ones(2)},KEYS,'full')
        with self.assertRaises(ValueError):
            f.select(w,KEYS,'other')
        with self.assertRaises(ValueError):
            f.select(sample([4.,1.]),KEYS,'full')

    def test_future_and_excluded_packets_have_no_influence(self):
        w,a,net,grid=fixture()
        control,p,_,_=f.compare(w,a,'dropout',net,grid,KEYS)
        # Removed packets can vary without changing either the pulse or screen.
        w['db'][~f.received_window(w['t'],w['time'])]=-103.
        other,q,_,_=f.compare(w,a,'dropout',net,grid,KEYS)
        np.testing.assert_array_equal(p,q)
        np.testing.assert_array_equal(control,other)
        cut=80
        w['db'][w['time']>w['t'][cut-1]]=-110.
        w['mag'][cut:]+=80
        changed,r,_,_=f.compare(w,a,'dropout',net,grid,KEYS)
        np.testing.assert_array_equal(changed[:cut],control[:cut])
        np.testing.assert_array_equal(r[:cut],p[:cut])
        self.assertFalse(np.array_equal(r,p))

    def test_same_forward_pass_as_schedule_and_common_inputs(self):
        w,a,net,grid=fixture()
        data={**a,'origin':np.zeros(2)}
        for mode in f.MODES:
            view,pulse,counts,peak=f.compare(w,a,mode,net,grid,KEYS)
            self.assertLessEqual(peak,f.ATOL)
            self.assertEqual(counts['ticks_with_reception'],pulse.any(1).sum())
            if mode!='dropout':
                old,arrivals=f.s.predict(mode,w,grid,a,f.s.Atlas(net),KEYS)
                np.testing.assert_array_equal(old['support'],view)
                np.testing.assert_array_equal(arrivals,pulse.any(1))
            data[mode+'_view']=view
            data[mode+'_pulse']=pulse
        f.verify(data)
        for key,edit in [('off_pulse',lambda p:np.ones_like(p)),('sparse_pulse',lambda p:p.astype(float)),
                         ('sparse_view',lambda p:p+[0,0,1]),('dropout_view',lambda p:p[:-1])]:
            with self.subTest(key=key), self.assertRaises((AssertionError,ValueError)):
                f.verify({**data,key:edit(data[key])})
        with self.assertRaises(ValueError):
            f.verify({**data,'labels':np.ones(1)})
        # The full mask is also the reference in earlier modes' subset checks.
        with self.assertRaises((ValueError,TypeError)):
            f.verify({**data,'full_pulse':data['full_pulse'].astype(float)})

    def test_hidden_split_and_modified_files_rejected_before_load(self):
        site=next(iter(f.SITES))
        with patch.object(f,'digest',return_value='changed'),patch.object(np,'load') as reader:
            with self.assertRaises(ValueError):
                f.load(site,0,{f.path(site,0).name:'expected'})
            for key,i in [('test',0),(site,-1),(site,f.N[site]),(site,False)]:
                with self.assertRaises(ValueError):
                    f.load(key,i,{})
            reader.assert_not_called()

    def test_public_report(self):
        doc=json.loads(f.REPORT.read_text('utf8'))
        self.assertEqual(doc['source'],f.version())
        self.assertEqual(doc['modes'],list(f.MODES))
        self.assertEqual((doc['walks'],doc['ticks'],doc['prefix_checks']),(63,56533,252))
        for mode in f.MODES:
            stats=doc['counts'][mode]
            self.assertEqual((stats['walks'],stats['ticks']),(63,56533))
            self.assertLessEqual(doc['prefix_peak_m'][mode],f.ATOL)
            self.assertEqual(stats['wifi_ticks']+stats['ble_ticks']-stats['both_ticks'],
                             stats['ticks_with_reception'])
            for k in ('ticks_with_reception','wifi','ble','times'):
                self.assertLessEqual(stats[k],doc['counts']['full'][k])
        self.assertEqual([doc['counts'][k]['ticks_with_reception'] for k in f.MODES[:3]],[0,898,9709])
        self.assertGreater(doc['counts']['dropout']['ticks_with_reception'],0)


if __name__=='__main__':
    unittest.main()
