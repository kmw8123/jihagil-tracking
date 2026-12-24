"""Offline regression checks for the learned causal correction."""
import unittest
import numpy as np
from magnetic_path.fit import motion
from radio_gate import model as m,fit,read,evaluate as ev
from future_risk import trees


def sample(n=75):
    t=np.arange(n)*.5
    base=np.column_stack([t,t*0,t*0])
    return dict(t=t,v=np.full(n,.5+0j),base=base,target=t+6j,
                score=np.full(n,.26),pulse=np.zeros((n,2),bool))


def design(w):
    return m.design(*(w[k] for k in ('t','v','base','target','score','pulse')))


class GateTest(unittest.TestCase):
    def test_frozen_cut(self):
        trained=read('fit')
        self.assertEqual(fit.select(trained['summary']),trained['threshold'])
        self.assertEqual(trained['threshold'],read('weights')['threshold'])

    def test_harder_cut_breaks_exact_tie(self):
        summary={k:{str(c):dict(pass5=1,pass3=1,loss=0,reverse=0) for c in m.CUTS}
                 for k in fit.KINDS}
        self.assertEqual(fit.select(summary),m.HOLD)
        summary['phone']['0.05']['pass5']+=1
        self.assertEqual(fit.select(summary),.05)

    def test_no_fix(self):
        w=sample()
        w['base'][31:34]=np.nan
        w['score'][31:34]=-np.inf
        w['target'][31:34]=complex(np.nan,np.nan)
        d=design(w)
        z=m.blend(d,np.ones(len(w['t'])))
        self.assertTrue(np.isnan(z[31:34]).all())
        # Offset history resets. The independent speed cap still bounds a
        # return from the last visible point across four half-second intervals.
        origin=z[30,:2]
        delta=w['base'][34,:2]-origin
        self.assertGreater(np.linalg.norm(delta),6.)
        expected=origin+delta*(6./np.linalg.norm(delta))
        np.testing.assert_allclose(z[34,:2],expected,rtol=0.,atol=1.e-12)
        fresh=np.zeros(12,dtype='f4')
        fresh[1:3]=[w['score'][34],1.]
        fresh[-1]=np.linalg.norm(expected-w['base'][34,:2])
        np.testing.assert_array_equal(d['x'][34,16:],np.tile(fresh,4))
        # Two consecutive supported candidates are available again at 35.
        np.testing.assert_array_equal(z[35],w['base'][35]+[0.,.2,0.])
        released=m.blend(d,(np.arange(len(z))<31).astype(float))
        np.testing.assert_array_equal(released[35:],w['base'][35:])
        self.assertEqual(d['begin'][35],34)
        self.assertTrue(np.isfinite(d['x']).all())
        motion(w['base'],z)

    def test_time_and_floor_reset(self):
        w=sample()
        w['base'][28:,2]=1
        w['t'][50:]+=2.
        w['pulse'][49]=True
        d=design(w)
        self.assertEqual(d['begin'][49],28)
        self.assertEqual(d['begin'][51],50)
        self.assertEqual(d['age'][50],20.)
        np.testing.assert_array_equal(d['scale'][50:60],0.)
        self.assertEqual(d['scale'][60],1.)
        z=m.blend(d,d['scale'])
        np.testing.assert_equal(w['base'][:,2],z[:,2])
        motion(w['base'],z)

    def test_bad_inputs_rejected(self):
        for name in ('base','score','v','target','t'):
            w=sample()
            if name=='base':
                w[name][12,2]=np.nan
            else:
                w[name][12]=np.nan
            with self.subTest(field=name),self.assertRaises(ValueError):
                design(w)

    def test_missing_candidates(self):
        w=sample()
        w['target'][:]=complex(np.nan,np.nan)
        w['score'][:]=-np.inf
        d=design(w)
        np.testing.assert_equal(d['base'],d['screen'])
        self.assertTrue(np.isfinite(d['x']).all())

    def test_signals_and_cap(self):
        w=sample()
        d=design(w)
        gain=np.ones(len(w['t']))
        weights=m.accept(d,gain,.02)
        self.assertEqual(weights[:10].sum(),0.)
        self.assertTrue((weights[10:]==1).all())
        limited=m.blend(d,weights)
        self.assertGreater(limited[-1,1],1.)
        self.assertLessEqual(abs(np.diff(limited[:,1])).max(),.200001)
        np.testing.assert_equal(m.accept(d,gain,m.HOLD),0.)
        np.testing.assert_equal(m.accept(d,np.zeros_like(gain),0.),0.)
        w['pulse'][:,0]=True
        full=design(w)
        np.testing.assert_equal(m.accept(full,gain,0.),0.)
        np.testing.assert_equal(m.accept(full,gain,0.,False),1.)

    def test_prefix_invariant_after_turn(self):
        w=sample()
        bank=read('weights')
        def replay(a,n):
            return ev.run(a,n,bank['model'],bank['threshold'])
        first=replay(w,42)
        w['pulse'][42:]=True
        w['target'][42:]*=-1
        w['base'][42:,2]=3
        full=replay(w,len(w['t']))
        for a,b in zip(first,full,strict=True):
            for k in a:
                np.testing.assert_array_equal(a[k],b[k][:42])

    def test_no_future_annotation(self):
        w=sample()
        d=design(w)
        y=w['base'][[39,58,67]]
        w['marks']=np.column_stack([w['t'][[39,58,67]]+.25,y])
        w['marks'][-1,3]=1.
        w['truth']=m.coord(y)
        x,u,r=m.examples(d,w)
        self.assertEqual(r['eligible'],2)
        np.testing.assert_array_equal(x,d['x'][[39,58]])
        self.assertTrue((u<0.).all())

    def test_frozen_bank_one_tick(self):
        w=sample(1)
        d=design(w)
        pred=trees.predict(read('weights')['model'],d['x'])
        self.assertEqual(pred.shape,(1,))
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_equal(d['base'],m.blend(d,m.accept(d,pred,.1)))
