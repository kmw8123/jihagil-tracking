import json
import unittest
import numpy as np
from twin_peak import model,run


class TwinSearch(unittest.TestCase):
    def test_peaks_are_distinct_and_walk_specific(self):
        # A repeat at the same location cannot displace a lower-scoring distant peak.
        a=np.array([[9.,8.,6.,5.,4.,2.,1.],[-np.inf]*7])
        record=np.array([0,0,0,0,1,1,1])
        z=np.array([0j,0j,3+4j,8j,10j,11j,9j])
        i,s=model.choose(a,record,z)
        self.assertEqual(i[0,0].tolist(),[0,4])
        self.assertEqual(i[0,1,0],2)
        self.assertEqual(s[0,1,0],6.)
        self.assertFalse(np.isfinite(s[0,1,1]))
        self.assertFalse(np.isfinite(s[1]).any())

    def test_nearby_repeats_do_not_supply_independent_votes(self):
        z=np.array([[[[1j,2j,33j],[1j,2j,33j]]]])
        ok=np.ones(z.shape,bool)
        a,b,d=model.support(z,ok)
        self.assertEqual(a[0,0,0].tolist(),[1,1,0])
        np.testing.assert_array_equal(a,b)
        self.assertEqual(d[0,0,1].tolist(),[1.,1.,25.])
        ok[...,1:]=False
        self.assertEqual(model.vote(z[0],np.ones(z[0].shape),ok[0],2)[1],1)
        self.assertIsNone(model.vote(z[0],np.ones(z[0].shape),ok[0]&False,2))

    def test_decay_and_rejection(self):
        state=None
        for i in range(3):
            state=model.advance(state,(i+0j,2,1.),1+0j)
        self.assertEqual(state[1],3)
        for step in range(5):
            state=model.advance(state,None,1+0j)
            self.assertAlmostEqual(state[0].real,3+step)
            self.assertLess(state[2],1.)
        self.assertIsNone(model.advance(state,None,1+0j))
        self.assertEqual(model.advance(state,(100j,2,1.),1+0j)[1],1)
        self.assertIsNone(model.advance(None,(0j,1,1.),0j))

    def test_shift_and_boundary(self):
        t=np.arange(40,dtype=float)*.5
        q=dict(t=t,v=np.r_[0,np.full(len(t)-1,.5+0j)],mag=np.ones((len(t),3)),valid=np.ones(len(t),bool),
               time=t,source=np.zeros(len(t),int),kind=np.zeros(len(t),int),
               db=np.full(len(t),-55.),age=np.zeros(len(t)))
        f=np.where(t<10.,1.,2.)
        marks=np.array([[0.,0.,0.,1.],[5.,0.,0.,1.],[8.,0.,0.,1.],[13.,0.,0.,2.]])
        refs=[dict(q,f=f,mark=marks,z=np.array([0j,2j+i,9j+i,14j+i])) for i in (0.,1.,3.)]
        keys,bank,rec=model.prev.gallery(refs)
        f=f.copy()
        f[27]=np.nan
        ticks=np.array([13,20,24,27,29,35,36])
        z,ok,x=model.context(q,f,ticks,(keys,bank,rec))
        self.assertTrue(ok[0].all())
        self.assertFalse(ok[1:,: ,1].any())
        self.assertFalse(ok[3].any())
        self.assertFalse(ok[4,1:].any())
        self.assertFalse(ok[5,2:].any())  # tick 35 minus eight reaches the gap itself
        self.assertTrue(ok[6,2,0].all())  # tick 36 minus eight is the first new reception
        self.assertFalse(ok[6,3].any())
        y,k,b=model.context(q,f,ticks,(keys,dict(bank,z=bank['z']+100-211j),rec))
        np.testing.assert_array_equal(ok,k)
        np.testing.assert_array_equal(x,b)
        np.testing.assert_allclose(y-z,100-211j)
        with self.assertRaises(ValueError):
            model.context(dict(q,z=y),f,ticks,(keys,bank,rec))


class TwinReplay(unittest.TestCase):
    def test_frozen(self):
        f=json.loads((run.HERE/'freeze.json').read_text('utf8'))
        r=json.loads((run.HERE/'report.json').read_text('utf8'))
        self.assertEqual(f['source'],run.sources())
        self.assertEqual(f['signature'],r['signature'])
        self.assertEqual((f['train']['records'],f['train']['queries'],f['dev']),(25,1551,9))
        self.assertEqual(f['train']['pairs']-f['train']['added'],46479)
        self.assertEqual(r['search']['far']['n'],26)
        self.assertEqual(r['search']['far']['first_found'],18)
        for row in r['search'].values():
            self.assertLessEqual(row['first_found'],row['twin_found'])
            self.assertLessEqual(row['twin_found'],row['n'])
        for name,v in r['groups']['all'].items():
            self.assertEqual((v['points'],v['missing'],v['floor']),(607,2,593))
            self.assertEqual(f['motion'][name]['ticks'],14739)
            self.assertEqual(v['pass5'],520+v['gain5']-v['loss5'])
            self.assertEqual(v['pass3'],428+v['gain3']-v['loss3'])
            self.assertEqual(v['stayed']+v['reduced']+v['recovered'],26)
            self.assertEqual(v['stayed']+v['introduced'],v['over10'])
            for field in ('pass5','pass3','missing','floor','over10','points'):
                self.assertEqual(sum(x[name][field] for x in r['routes']),v[field])
                for k,j in [('first','same'),('multi','single'),('gyro','without')]:
                    self.assertEqual(sum(r['groups'][a][name][field] for a in [k,j]),v[field])
