import json
import unittest
import numpy as np
from motion_consensus import model,run


class CrossTime(unittest.TestCase):
    def arrays(self):
        shape=(1,len(model.OFFSETS),2,3)
        return np.zeros(shape,complex),np.zeros(shape,bool),np.zeros(shape),np.zeros(shape[:2],complex)

    def test_same_reference_does_not_vote_across_time(self):
        z,v,s,d=self.arrays()
        v[:,:,:,0]=True
        x=model.temporal(z,v,s,d)
        self.assertEqual(x.shape,(1,4,2,3,45))
        self.assertEqual(x[0,0,0,0,2],0.)
        self.assertEqual(x[0,0,0,0,5],0.)
        v[:,1,:,1]=True
        a=model.temporal(z,v,s,d)
        self.assertEqual(a[0,0,0,0,2],1.)
        self.assertEqual(a[0,0,0,0,5],1.)
        v[:,1,:,2]=True
        self.assertEqual(model.temporal(z,v,s,d)[0,0,0,0,5],2.)

    def test_reversal_can_pass_distance_but_not_direction(self):
        z,v,s,d=self.arrays()
        v[0,0,0,0]=v[0,1,0,1]=True
        d[0,1]=4.
        z[0,1,0,1]=8.
        x=model.temporal(z,v,s,d)
        self.assertEqual(x[0,0,0,0,:4].tolist(),[8.,0.,0.,1.])
        np.testing.assert_array_equal(x,model.temporal((z+71j)*1j,v,s,d*1j))
        v[:,1]=False
        # Only unmasked queries are consumed by fit() and predict(). An invalid
        # anchor row can change, but no valid anchor may read it as support.
        used=v[:,:4]
        self.assertTrue(used.any())
        np.testing.assert_array_equal(model.temporal(z,v,s,d)[used],model.temporal(z*1000,v,s,d*1000)[used])
        self.assertEqual(model.temporal(z,v,s,d)[0,0,0,0,:8].tolist(),[30.,30.,0.,0.,0.,0.,0.,0.])

    def test_reanchor_requires_fresh_peers(self):
        x=None
        for i in range(5):
            x=model.follow(x,(complex(i),2,.8),1.+0j)
        self.assertEqual(x[1],5)
        self.assertIsNone(model.follow(x,(5.,1,1.),1.))
        self.assertIsNone(model.follow(x,None,1.))
        self.assertEqual(model.follow(x,(20.,2,.8),1.)[1],1)

    def test_proof_and_loss_accounting(self):
        load=lambda k:json.loads((run.HERE/k).read_text('utf8'))
        a,b=load('freeze.json'),load('report.json')
        self.assertEqual(a['source'],run.sources())
        self.assertEqual(a['signature'],b['signature'])
        self.assertEqual((a['train']['records'],a['dev'],a['train']['queries']),(25,9,1551))
        self.assertEqual((a['train']['pairs'],a['train']['features']),(84046,134))
        self.assertEqual(b['search']['far']['n'],26)
        self.assertEqual(b['search']['far']['twin_found'],22)
        for k,x in b['groups']['all'].items():
            self.assertEqual((x['points'],x['floor'],x['missing']),(607,593,2))
            self.assertEqual(x['pass5'],520+x['gain5']-x['loss5'])
            self.assertEqual(x['pass3'],428+x['gain3']-x['loss3'])
            self.assertEqual(x['recovered']+x['stayed']+x['reduced'],26)
            self.assertEqual(x['stayed']+x['introduced'],x['over10'])
            for col in ('pass3','pass5','over10','recovered','missing','points'):
                self.assertEqual(x[col],sum(r[k][col] for r in b['routes']))
                for pair in (['first','same'],['single','multi'],['gyro','without']):
                    self.assertEqual(x[col],sum(b['groups'][m][k][col] for m in pair))
