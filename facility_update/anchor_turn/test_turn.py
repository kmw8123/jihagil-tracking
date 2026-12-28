import unittest
from .train import angle,fit,pi,np,pairs
from .stream import candidate,expire,predict
from ..anchor_guard.stream import play
from .run import m,HERE,pins

class TurnTest(unittest.TestCase):
    def test_limit_and_opposite(self):
        self.assertIsNone(angle(0j,1))
        self.assertIsNone(angle(-1+1j,1))
        self.assertAlmostEqual(angle(1+1j,1),pi/6)
        self.assertAlmostEqual(angle(1-1j,1),-pi/6)
        self.assertEqual(angle(1j,1j),0)
    def test_site_balance(self):
        self.assertAlmostEqual(fit({'a':[(1,0)]*10,'b':[(1,1)]}),.5)
        self.assertEqual(fit({'a':[(.1,.3)]}),1)
        self.assertEqual(fit({'a':[(.2,-.3)]}),0)
        with self.assertRaises(ValueError):fit({'a':[]})
    def test_no_wrong_floor_or_missing_training_step(self):
        t=np.arange(.5,11,.5)
        raw=np.column_stack([t,np.zeros(len(t)),np.zeros(len(t))])
        y=np.array([[0.,40.,-1.,0],[7.,40.,-.99991,0],[10.,40.,-.99987,0]])
        self.assertEqual(len(pairs(t,raw,y)),1)
        y[1,3]=1
        self.assertEqual(len(pairs(t,raw,y)),0)
        y[1,3]=0
        raw[2]=np.nan
        self.assertEqual(len(pairs(t,raw,y)),0)
    def test_pair_filters(self):
        records=[(0,0j,1,0j,'origin')]
        f=lambda t,z,w,k,flag:candidate(records,t,z,w,12+0j,k,.2,flag)
        self.assertIsNone(f(10,10+1j,1,'gps',True))
        self.assertTrue(f(10,10+1j,1,'stairs',True)[2])
        self.assertLess(f(10,10+1j,5,'stairs',True)[1],f(10,10+1j,1,'stairs',True)[1])
        for t,z,w in [(41,10,1),(1,10,1),(10,10,12),(10,4,1),(10,-10,1)]:
            self.assertIsNone(f(t,z,w,'stairs',True))
    def test_no_retroactive_update(self):
        self.assertEqual(expire(1,0),0)
        self.assertEqual(expire(1,15),0)
        self.assertEqual(expire(1,7.5),.5)
        v=[(i*.5,1+0j,0,{0},.2,((11+3j,3.) if i==10 else None),None,{},False) for i in range(20)]
        a=play(0,v,True,False)[0]
        b=predict(0,v,.5,False)[0]
        np.testing.assert_array_equal(b[:11],a[:11])
        self.assertGreater(b[-1,1],a[-1,1])
        np.testing.assert_array_equal(predict(0,v[:13],.5,False)[0],b[:13])
        np.testing.assert_array_equal(predict(0,v,.5,True)[0],a)
    def test_seals(self):
        for name,points in [('validation',83),('development',607)]:
            p=HERE/(name+'_lock.json')
            seal=m.p.read(p)
            self.assertEqual(seal['source'],pins())
            self.assertEqual(seal['prefixes'],18)
            self.assertEqual(sum(seal['training']['split'].values()),183)
            r=m.p.read(HERE/(name+'.json'))
            self.assertFalse(r['independent'] or r['field'])
            self.assertEqual(r['seal'],m.p.sha(p))
            control=r['overall']['guard']['metrics']
            for k in ['all_pairs','stairs_only']:
                q=r['overall'][k]
                self.assertEqual(q['metrics']['floor'],control['floor'])
                self.assertEqual(q['metrics']['points'],points)
                for d in ['3','5']:
                    delta=q['paired']['same'+d]
                    self.assertEqual(q['metrics']['hit'+d]-control['hit'+d],delta['gain']-delta['loss'])
