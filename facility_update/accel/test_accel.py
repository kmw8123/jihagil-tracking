import json, unittest
import numpy as np
from .motion import features,score,detect,targets,rank,HERE,hashes,CONFIG,src

class Motion(unittest.TestCase):
    def test_pressure_not_in_input(self):
        t=np.arange(0,20,.02)
        a=np.c_[t,np.cos(2*t),np.sin(t),9.8+np.cos(13*t)]
        u=features(a,0.)
        np.testing.assert_equal(u[1].shape[1],108)
        for n in (100,231,627):
            for left,right in zip(features(a[:n],0.),u):np.testing.assert_array_equal(left,right[:len(left)])

    def test_teacher(self):
        for direction in (-1,0,1):
            p=1000*np.exp(-np.arange(17)*.13*direction/8434.5)
            ok,y=targets(p)
            self.assertEqual(ok.sum(),11)
            self.assertTrue(np.all(y[ok]==direction))
        self.assertFalse(targets(np.full(17,np.nan))[0].any())

    def test_rearm_and_gaps(self):
        z=np.r_[np.ones(18),[0,0,0],-np.ones(9)]
        v=z==z
        e=detect(z,v,'0.22-8')
        self.assertEqual((sum(e),sum(abs(e))),(0,2))
        v[26]=False
        self.assertEqual(sum(abs(detect(z,v,'0.22-8'))),1)
        self.assertEqual(sum(abs(detect(z,v,'hold'))),0)

    def test_missing_conflict(self):
        y=np.array([[0,0,0,1],[2,0,0,2],[3,0,0,2],[7,0,0,3]])
        t=np.arange(.5,3.1,.5)
        r=score((t,None,t>0),np.array([1,-1,1,0,1,-1]),y)
        self.assertEqual((r['up'],r['floor'],r['missing']),(0,2,1))
        self.assertEqual((r['false_intervals'],r['false_events']),(1,2))

    def test_locked(self):
        load=lambda f:json.loads((HERE/f).read_text('utf8'))
        fit=load('fit.json')
        sealed=load('sealed.json')
        report=load('scores.json')
        for r in [fit,sealed,report]:self.assertEqual(r['source'],hashes(*r['source']))
        self.assertFalse(report['field_verified'])
        self.assertEqual((fit['train'],fit['val'],sealed['eval']),(src.TRAIN,src.VAL,src.EVAL))
        self.assertEqual(fit['selected'],max(CONFIG,key=lambda k:rank(k,fit['metrics'])))
        self.assertEqual(fit['selected'],'hold')
        self.assertEqual((fit['recordings'],sealed['walks']),(141,9))
        for v in report['scores']['all'].values():
            self.assertEqual((v['points'],v['shift']),(607,39))
        for k in sealed['variants']:
            a=report['scores']['all'][k]
            for key,val in a.items():
                self.assertEqual(val,sum(report['scores'][s][k][key] for s in src.EVAL))

if __name__=='__main__':unittest.main()
