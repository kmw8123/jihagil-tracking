import unittest
import numpy as np
from signal_sequence import early,update,diagnose,fusion,evaluate,forecast,history as h
from .test_signal_sequence import scene,stream


class Signals(unittest.TestCase):
    def test_clear_on_floor_change(self):
        w=scene()
        f=np.zeros(80)
        f[7:]=1
        a=early.encode(w,np.ones(80),f,np.arange(80),h.channels([w,w]),'full')
        self.assertTrue(early.active(a)[6])
        self.assertFalse(a['wifi'][7:40].any())
        self.assertFalse(a['ble'][7:16].any())
        self.assertTrue(a['ble'][16,0].any())
        self.assertFalse(a['ble'][16,1:].any())

    def test_rows(self):
        w=scene()
        w.update(v=np.arange(80)*(1+.1j),f=np.zeros(80),z=np.array([0j,3j,5j]),
                 mark=np.array([[0.,0.,0.,0.],[1.,0.,0.,0.],[8.49,0.,0.,0.]]))
        k=h.channels([w,w])
        r=early.row(w,k)
        np.testing.assert_array_equal(r['z'],[5j])
        np.testing.assert_allclose(r['remaining'],w['v'][11:17].sum())
        w['f'][12]=1
        empty=early.row(w,k)
        self.assertFalse(len(empty['z']))
        self.assertEqual(h.join([empty,r])['mag'].shape,r['mag'].shape)
        w['t'][10]+=1.
        with self.assertRaises(ValueError):
            early.row(w,k)

    def test_masked_packets(self):
        w=scene()
        keys=h.channels([w,w])
        w['time'][1:4]=1.5
        events=update.packets(w,keys,'full')
        self.assertTrue(events[3].all())
        counts=update.count(events,np.zeros(80),10)
        np.testing.assert_array_equal(counts[3],[1,1,1])
        self.assertEqual(counts[12,-1],1)
        self.assertEqual(counts[13,-1],0)
        np.testing.assert_array_equal(update.count(events,np.arange(80),10)[4],[0,0,0])
        self.assertFalse(update.packets(w,keys,'none').any())
        self.assertEqual(update.packets(w,keys,'sparse').sum(),1)
        w['db'][0]=-102.
        self.assertTrue(update.packets(w,keys,'sparse')[3,0])
        x=early.encode(w,np.ones(80),np.zeros(80),np.arange(80),keys,'sparse')
        self.assertFalse(early.active(x).any())

    def test_no_future_input(self):
        w=scene()
        keys=h.channels([w,w])
        v=np.linspace(0.,1.,80)+.2j
        f=np.zeros(80)
        bank=early.encode(w,v,f,np.arange(15),keys,'full')
        bank.update(z=np.arange(15)+1j,remaining=np.ones(15)*2j)
        class Mock:
            def predict(self,a):
                return np.clip(a[:,0]/7.,0.,1.)
        a=forecast.run(w,v,f,'full',keys,bank,Mock())
        w['mag'][12:]=0
        w['db'][w['time']>5.5]=-100.
        v[12:]=30j
        f[12:]=3.
        b=forecast.run(w,v,f,'full',keys,bank,Mock())
        for k in a:
            np.testing.assert_array_equal(a[k][:12],b[k][:12])


class Transition(unittest.TestCase):
    def test_forecast_origin(self):
        f=np.zeros(30)
        f[17:]=1.
        i=np.array([1,10,18,29])
        r=dict(valid=np.ones((30,1),bool),score=np.full((30,1),.9),z=np.arange(30)[:,None]+0j)
        result=diagnose.assess(f,i,i-6,f[i],r)
        self.assertEqual(result['all']['best5'],2)
        self.assertEqual(result['stable']['marks'],2)
        self.assertEqual(result['changed']['marks'],1)
        self.assertEqual(result['short']['available'],0)
        self.assertEqual(result['changed']['best3'],0)

    def test_no_forecasts_keeps_screen(self):
        s,v,r=stream()
        lead=dict(r,remaining=np.zeros_like(r['z']),events=np.zeros((len(v),2),bool))
        _,views,_=fusion.solve(s,v,r,lead)
        for x in views.values():
            np.testing.assert_array_equal(x,s)

    def test_current_displacement(self):
        s,v,r=stream()
        s[17:,2]=2.
        lead=dict(r,remaining=np.full_like(r['z'],4j))
        ref,now=fusion.now(s,v,lead)
        np.testing.assert_allclose(ref['z'],r['z']-4j)
        np.testing.assert_allclose(now['z'][16],r['z'][16]-3.)
        np.testing.assert_allclose(now['z'][17],r['z'][17])
        np.testing.assert_allclose(now['z'][18],r['z'][18]-.5)

    def test_fresh_gate_and_prefix(self):
        s,v,r=stream()
        r['score'][:,1]=.98
        lead=dict(r,z=r['z']+3.,remaining=np.full_like(r['z'],3.),events=np.zeros((len(s),2),bool))
        lead['events'][5,0]=True
        _,a,d=fusion.solve(s,v,r,lead)
        self.assertTrue(d['trust'].any())
        np.testing.assert_array_equal(a['fresh'],s)
        lead['events'][8,1]=True
        _,x,b=fusion.solve(s,v,r,lead)
        self.assertFalse(np.allclose(x['fresh'],s))
        cut=lambda q:{k:val[:18] for k,val in q.items()}
        _,p,c=fusion.solve(s[:18],v[:18],cut(r),cut(lead))
        evaluate.prefix(x,b,p,c,18)
        for screen in x.values():
            self.assertLessEqual(abs(np.diff(screen[:,0]+1j*screen[:,1])).max(),1.50001)


if __name__=='__main__':
    unittest.main()
