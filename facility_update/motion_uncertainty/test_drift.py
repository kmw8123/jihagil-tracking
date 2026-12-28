import unittest,json
from pathlib import Path
from .learn import np,features,pairs,multiplier,memory
from ..drift_channels.stream import check_arm
from ..anchor_guard.stream import play

HERE=Path(__file__).parent
def load(key):return json.loads((HERE/key).read_text('utf8'))
class Toy:
    def predict(self,x):
        return 0.7*x[:,1]-0.2*x[:,7]+.01

class Drift(unittest.TestCase):
    def test_past_only(self):
        u=np.random.default_rng(824)
        w=u.normal(size=100)+1j*u.normal(size=100)
        w[15:19]=0
        for n in (1,3,12,31,74):
            np.testing.assert_array_equal(features(w[:n]),features(w)[:n])
            np.testing.assert_array_equal(multiplier(w[:n],(Toy(),0)),multiplier(w,(Toy(),0))[:n])
        np.testing.assert_allclose(features(w),features(w*1j),atol=1e-7)

    def test_window(self):
        x=np.arange(16)
        np.testing.assert_allclose(memory(x,4),[sum(x[max(0,i-3):i+1]) for i in range(len(x))])
        y=multiplier(np.r_[0j,.1j,1,20j],(Toy(),0))
        self.assertEqual(y[0],1.)
        self.assertTrue(np.all((.5<=y)&(y<=2.)))

    def test_fit_marker_boundary(self):
        raw=np.c_[np.arange(1,21)*.6,np.zeros((20,2))]
        w=dict(t=np.arange(1,21)*.5)
        y=np.array([[0.,40.,-1.,0.],[3.,40.,-1.,0.],[6.,40.,-1.,1.],[9.,40.,-1.,1.]])
        self.assertEqual(pairs(w,raw,y)[0].tolist(),[5,17])
        raw[17,:]=np.nan
        self.assertEqual(pairs(w,raw,y)[0].tolist(),[5])

    def test_channels_equal_unmodified_control(self):
        context=[(i*.5,.63+0j,1,{1},.2,(.43*i+0j,3.),None,{},True) for i in range(20)]
        out=check_arm(1,context,(Toy(),0.))
        np.testing.assert_array_equal(out['fixed'][0],play(1,context,True,False)[0])
        np.testing.assert_array_equal(out['fixed'][0],out['fusion'][0])
        self.assertTrue(np.any(out['adaptive'][0]!=out['fixed'][0]))

    def test_support_and_separation(self):
        for stage,n in (('development',607),('validation',83)):
            d=load(stage+'_lock.json')
            self.assertEqual(set(d['training']['segments']),{'2018','2022','2025'})
            self.assertEqual(sum(x['segments'] for x in d['training']['segments'].values()),1606)
            q=load(stage+'.json')
            prior=load('../anchor_guard/'+stage+'.json')
            self.assertEqual(q['overall']['guard']['metrics'],prior['guard']['metrics'])
            for k,r in load('../drift_channels/'+stage+'.json')['overall'].items():
                m=r['metrics']
                self.assertEqual(n,sum(m[c] for c in ('missing','xy_only','floor_only','hit5','both')))
                self.assertEqual(m['hit5'],prior['guard']['metrics']['hit5']+r['gain']-r['loss'])
                if k in ('fixed','adaptive'):
                    self.assertEqual(m,q['overall']['guard' if k=='fixed' else k]['metrics'])
