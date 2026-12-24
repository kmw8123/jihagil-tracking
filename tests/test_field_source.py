"""No local recordings needed. Synthetic geometry plus anonymous public counts."""
from pathlib import Path
from hashlib import sha256
import json,unittest
import numpy as np
from field_source import core,session


class FieldSource(unittest.TestCase):
    def test_order_and_same_floor(self):
        pts=np.c_[np.array([30.,29.,28.,0.,1.]),np.zeros(5),np.array([0,0,0,0,1])]
        p=np.array([[.4,.3,.2,.1,.99],[.1,.1,.1,.3,.9],[0.,0.,0.,0.,1.],[0.,0.,0.,0.,0.]])
        t=np.arange(4)*.5
        view=np.zeros((4,4),complex)
        view[1:,1:]=20.
        r=core.judge(t,np.zeros(4),view,pts,p,t,np.zeros(4),np.zeros(4))
        self.assertEqual([r[k] for k in core.NAMES],[4,4,2,1,1,1,1,1])
        self.assertEqual((r['silent'],r['zero_row'],r['lost_n']),(2,1,3))
        self.assertEqual((r['lost_positive'],r['lost_top3']),(1,1))

    def test_ties_zero_padding_and_new_hits(self):
        t=np.arange(3)*.5
        pts=np.array([[9,0,0],[8,0,0],[7,0,0],[5,0,0]],float)
        p=np.array([[.2]*4,[.0]*4,[.2]*4])
        view=np.array([[10.,7.,5.,5.],[8.,0.,0.,0.],[0.,0.,0.,0.]])
        r=core.judge(t,np.zeros(3),view,pts,p,t,np.array([0,0,1]),np.zeros(3))
        self.assertEqual((r['registered'],r['positive'],r['top3'],r['top1']),(2,1,0,0))
        self.assertEqual((r['won_n'],r['same'],r['smooth']),(2,2,2))
        self.assertEqual(r['isolated_steer_gain'],1)

    def test_future_observations_and_missing_screen(self):
        n=25
        d=dict(t=np.arange(1,n+1)*.5,start=np.array([0.]),active=np.full(n,.1j),
               ref=np.array(0j),prior=np.zeros((n,3)))
        d['prior'][5]=np.nan
        d['prior'][10:,2]=1.
        points=np.array([[0,0,0],[1,1,0],[0,5,1],[0,7,1]],float)
        p=np.full((n,4),.25)
        a=core.replay(d,points,p,n)
        p[13:]=0.
        b=core.replay(d,points,p,13)
        np.testing.assert_array_equal(b,a[:13])
        self.assertTrue(np.isnan(a[5,-1]))
        with self.assertRaises(ValueError):
            core.replay(d|dict(truth=np.zeros(n)),points,p,n)

    def test_sessions(self):
        seen=[]
        for ref,q in session.folds([0,1,2,3]*3):
            self.assertFalse(set(ref)&set(q))
            seen.extend(q)
        self.assertEqual(sorted(seen),list(range(12)))
        with self.assertRaises(ValueError):
            list(session.folds([0,1]))

    def test_public_aggregates(self):
        root=Path(__file__).resolve().parents[1]/'field_source'
        for name in ('archive','session'):
            doc=json.loads((root/(name+'.json')).read_text('utf8'))
            for path,h in doc['source'].items():
                self.assertFalse(Path(path).is_absolute())
                self.assertEqual(sha256((root/path).read_bytes()).hexdigest(),h)
            modes=doc['results'] if name=='archive' else {'train':doc}
            for split,subset in modes.items():
                row=subset['all']
                core.explain(row)
                for key,count in row.items():
                    self.assertEqual(count,sum(v[key] for v in subset['sites'].values()))
                self.assertEqual((row['n'],row['prior']),(4032,2976) if split=='train' else (691,446))
                if name=='archive':
                    self.assertEqual(row['smooth'],1509 if split=='train' else 522)
                else:
                    self.assertGreater(doc['original_checks'],0)
                    self.assertEqual(doc['prefix'],20)


if __name__=='__main__':
    unittest.main()
