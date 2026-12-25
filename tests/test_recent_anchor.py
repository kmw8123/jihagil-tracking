import json
import unittest
from pathlib import Path
import numpy as np
from recent_anchor import model
from recent_anchor.run import HERE,source


class TestRecentAnchor(unittest.TestCase):
    def test_one_walk_cannot_vote_twice(self):
        z=np.array([[1j,2j+26],[1j,2j+27],[1j,2j+26],[1j,2j+29]])
        ok=np.ones(z.shape,bool)
        pos,n,_=model.vote(z,np.array([[.8,.41]]*4),ok)
        self.assertEqual(n,1)
        self.assertAlmostEqual(abs(pos-1j),0)
        ok[:,0]=False
        self.assertEqual(model.vote(z,np.ones(z.shape),ok)[1],1)
        self.assertIsNone(model.vote(z,np.ones(z.shape),ok&False))

    def test_consensus_rejects_a_single_high_outlier(self):
        z=np.array([[3+1j,4+1j,30+4j]])
        x,n,_=model.vote(z,np.array([[.8,.75,.99]]),np.ones(z.shape,bool))
        self.assertEqual(n,2)
        self.assertLess(abs(x-3.5-1j),.1)

    def test_context_resets_and_shift(self):
        t=np.arange(26,dtype=float)*.5
        q=dict(t=t,v=np.r_[0,np.full(25,.5+0j)],mag=np.ones((26,3)),valid=np.ones(26,bool),
               time=t,source=np.zeros(len(t),int),kind=np.zeros(len(t),int),
               db=np.full(len(t),-53.),age=np.zeros(len(t)))
        references=[]
        for i in (0.,1.,2.):
            marks=np.array([[0.,0.,0.,1.],[5.,0.,0.,1.],[10.,0.,0.,2.]])
            references.append(dict(q,f=np.where(t<7.,1.,2.),mark=marks,z=np.array([0j,2j+i,8j+i])))
        a=model.gallery(references)
        ticks=np.array([13,14,18,19,23])
        f=np.where(t<7.,1.,2.)
        f[19]=np.nan
        z,ok,x=model.context(q,f,ticks,a)
        self.assertEqual(ok.any(-1).tolist(),[[True]*4,[True,False,False,False],
            [True,True,False,False],[False]*4,[True,False,False,False]])
        self.assertEqual(z[0,3,0]-z[0,0,0],6.+0j)
        # Translate every peer coordinate together. Sensor evidence is invariant.
        bank=dict(a[1],z=a[1]['z']+3.+27j)
        z2,ok2,x2=model.context(q,f,ticks,(a[0],bank,a[2]))
        np.testing.assert_allclose(z2-z,3.+27j)
        np.testing.assert_array_equal(ok,ok2)
        np.testing.assert_array_equal(x,x2)
        with self.assertRaises(ValueError):
            model.context(dict(q,z=z),f,ticks,a)

    def test_frozen_results(self):
        data=json.loads((HERE/'freeze.json').read_text('utf8'))
        doc=json.loads((HERE/'report.json').read_text('utf8'))
        self.assertEqual(data['source'],source())
        self.assertEqual(data['signature'],doc['signature'])
        self.assertEqual((data['train']['records'],data['dev']),(25,9))
        self.assertEqual(data['train']['queries'],1551)
        self.assertEqual(set(doc['groups']['all']),set(model.ARMS))
        base=doc['groups']['all']['weak_hybrid']
        self.assertEqual((base['points'],base['pass3'],base['pass5'],base['over10']),(607,428,520,26))
        for method,v in doc['groups']['all'].items():
            self.assertEqual((v['missing'],v['floor']),(2,593))
            self.assertEqual(data['motion'][method]['ticks'],14739)
            for radius in ('3','5'):
                self.assertEqual(v['pass'+radius],base['pass'+radius]+v['gain'+radius]-v['loss'+radius])
            self.assertEqual(v['stayed']+v['introduced'],v['over10'])
            self.assertEqual(v['stayed']+v['recovered']+v['reduced'],26)
            for family in [['single','multi'],['gyro','without'],['first','same']]:
                for metric in ['points','pass3','pass5','missing','floor','over10']:
                    self.assertEqual(sum(doc['groups'][k][method][metric] for k in family),v[metric])
