"""Protect causal stair correction, pairing and same-walk controls."""
import unittest
import numpy as np
from .geometry import paired
from .zone import correct,pull
from .raster import HERE,p

class AreaTest(unittest.TestCase):
    def setUp(self):
        self.marks={0:{'a_1':20j,'a_2':21j,'b_1':1,'c_1':0},1:{'a_1':20j,'a_2':21j,'b_1':5}}
        self.track=np.zeros((24,3))
        self.track[:,1]=np.minimum(12,np.arange(24))
        self.track[13:,2]=1
        self.pressure=np.linspace(1000,999.45,25)
        self.events=np.zeros((24,3),bool)
    def trial(self,n=24):
        return correct(self.track[:n],self.pressure[:n+1],self.marks,self.events[:n],.35,np.zeros(4))
    def test_pairing(self):
        groups=paired(self.marks,0,1)
        self.assertEqual(len(groups),1)
        self.assertEqual(len(groups['a']),2)
        self.assertFalse(paired(self.marks,1,1))
        self.assertFalse(paired(self.marks,0,2))
        self.assertIsNone(pull(21j,groups,5))
        self.assertIsNone(pull(0,groups,50))
        self.assertIsNone(pull(12j,{**groups,'other':[(3j,3j)]},5))
        self.assertTrue(0<pull(12j,groups,5).imag<6)
    def test_no_future_or_jump(self):
        result,counts=self.trial()
        self.assertEqual(counts,dict(changes=1,with_pressure=1,corrected=1))
        self.assertGreater(result[-1,1],12)
        np.testing.assert_array_equal(result[:,2],self.track[:,2])
        self.assertLessEqual(np.linalg.norm(np.diff(result[:,:2],axis=0),axis=1).max(),1.50000001)
        for i in range(1,len(result)):
            np.testing.assert_array_equal(result[:i],self.trial(i)[0])
    def test_negative_controls(self):
        for pressure in [self.pressure[::-1],np.ones(25)*1000,np.zeros(25),np.full(25,np.nan)]:
            self.pressure=pressure
            result,n=self.trial()
            np.testing.assert_array_equal(result,self.track)
            self.assertEqual(n['corrected'],0)
        self.pressure=np.linspace(1000,999.45,25)
        self.track[:,2]=0
        np.testing.assert_array_equal(self.trial()[0],self.track)
    def test_integrity(self):
        for item in ['area','raster']:
            path=HERE/(item+'_seal.json')
            lock=p.read(path)
            for k,digest in lock['source'].items():self.assertEqual(p.sha(HERE/k),digest)
            doc=p.read(HERE/(item+'.json'))
            self.assertEqual(doc['signature'],p.sha(path))
            self.assertFalse(doc['field_verified'])
            table=p.read(HERE.parent/('branches' if item=='raster' else 'motion_fix')/'validation.json')
            for k,v in doc.get('scores',doc.get('results')).items():
                if item=='area':
                    orig=dict(table['table'][k])
                    orig.pop('used')
                    delta=v['changes']
                    after=v['current']
                else:
                    orig=table['scores'][k]['control']
                    delta=v
                    after=v['changed']
                self.assertEqual(orig,v['control'])
                self.assertEqual(after['points'],83)
                self.assertEqual(after['hit5']-orig['hit5'],delta['gained']-delta['lost'])

if __name__=='__main__':unittest.main()
