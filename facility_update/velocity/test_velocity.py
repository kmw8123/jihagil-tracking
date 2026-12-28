"""No weight bundle, trajectory or sensor IDs needed."""
import unittest
import numpy as np
from .learn import adjust,read,sha,HERE,train,src

class Tests(unittest.TestCase):
    def test_vector_recovery(self):
        a=np.exp(1j*np.arange(16))[:,None]
        y=a[:,0]*(.07-.17j)
        beta=train(a,y,np.full(16,1./16),.000001)
        self.assertLess(abs(beta[0]-(.07-.17j)),.00001)

    def test_prefix(self):
        rng=np.random.default_rng(456)
        n=513
        ones=np.ones(n)
        w=dict(t=np.arange(n)*.5,start=np.zeros(4),hasgyro=np.array(True),
               valid=ones>0,turn=.04*ones,phase=np.exp(1j*rng.normal(0,.13,n)),
               phi=np.cumsum(.04*ones),energy=rng.random(n),p=np.full(n+1,1000.),
               x=rng.normal(size=(n,54)).astype('f'))
        w['valid'][12]=False
        net=dict(mu=np.zeros(54,'f'),sd=np.ones(54,'f'),height=4.,
                 W=rng.normal(size=(54,16)).astype('f'),b=rng.normal(size=16).astype('f'),
                 v=rng.normal(size=16).astype('f'),c=np.array([.2],'f'))
        c=rng.normal(size=15)*(.07-.05j)
        x,v=adjust(w,(net,.25),c)
        self.assertTrue(np.isnan(x[12]).all())
        for m in [1,7,31,346,410,512]:
            head={k:(q if k=='start' or q.ndim==0 else q[:m+int(k=='p')]) for k,q in w.items()}
            y,b=adjust(head,(net,.25),c)
            np.testing.assert_array_equal(y,x[:m])
            np.testing.assert_array_equal(b['phase'],v['phase'][:m])

    def test_overlap(self):
        o=read(HERE/'overlap.json')
        self.assertTrue(o['post_hoc'])
        self.assertFalse(o['field_verified'])
        for k,d in o['source'].items():self.assertEqual(sha(HERE/k),d)
        f=o['diagnostic']
        self.assertEqual(f['any']+f['neither'],f['points'])
        self.assertEqual(f['both_map_variants']+f['inertial_only'],f['any'])
        self.assertEqual(f['raw_transfer']+f['residual_transfer']-f['shared_transfer'],f['any_transfer'])
        self.assertEqual((f['selected'],f['points'],f['neither'],f['same_floor_lost_all']),(146,607,425,290))
        self.assertEqual((f['shared_transfer'],f['new_transfer'],f['any_transfer']),(2,2,6))

    def test_seal(self):
        lock=read(HERE/'fit.json')
        self.assertEqual(lock['train'],src.TRAIN)
        self.assertEqual(lock['val'],src.VAL)
        self.assertEqual(sum(lock['segments'].values()),1785)
        self.assertNotIn('2017',lock['train']|lock['val'])
        self.assertEqual(lock['preferred'],'base')
        self.assertTrue(all(x['points']==83 for x in lock['metrics'].values()))
        doc=read(HERE/'scores.json')
        self.assertEqual(doc['locked'],sha(HERE/'sealed.json'))
        for signature in (lock,read(HERE/'sealed.json')):
            for k,d in signature['source'].items():self.assertEqual(sha(HERE/k),d)
        self.assertFalse(doc['field_verified'])
        s=doc['scores']['all']
        self.assertEqual(s['selected'],read(HERE.parent/'joint.json')['scores']['all']['joint'])
        a,b=s['selected'],s['residual']
        self.assertEqual(a['hit5']+s['change']['gain']-s['change']['loss'],b['hit5'])
        self.assertEqual((b['points'],b['walks'],b['floor'],b['transition']),(607,9,472,39))
        self.assertEqual((b['hit5'],b['hit3'],b['transition5']),(144,92,4))

if __name__=='__main__':unittest.main()
