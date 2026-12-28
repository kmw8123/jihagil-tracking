import unittest,numpy as np
from ..branches.model import locate as control
from .model import locate
from .run import HERE,SEEDS,CONDS,p
from .contrast import differences

class Factors(unittest.TestCase):
    def test_original_and_prefix(self):
        n=120
        rng=np.random.default_rng(33)
        w={'start':np.zeros(4),'hasgyro':True,'turn':rng.normal(0,.06,n)}
        w['phi']=np.cumsum(w['turn'])
        w['phase']=np.exp(1j*np.sin(np.arange(n)*.14))
        x=np.c_[np.arange(n)*.45,np.zeros((n,2))]
        x[25]=np.nan
        d=({0:np.ones((100,100))},{0:(0j,1+0j,100,100)},{})
        d[0][0][:,55:65]=0.
        expected=control(w,x,d,[None]*n,{},alternative=False)
        ref=locate(w,x,d,[None]*n,{})
        for a,b in zip(expected,ref):np.testing.assert_array_equal(a,b)
        for key,opts in CONDS.items():
            a,_=locate(w,x,d,[None]*n,{},n=32,**opts)
            b,_=locate(w,x[:47],d,[None]*47,{},n=32,**opts)
            np.testing.assert_array_equal(a[:47],b)
            self.assertTrue(np.isnan(a[25]).all())

    def test_decomposition(self):
        seal=p.read(HERE/'sealed.json')
        d=p.read(HERE/'result.json')
        for k,v in seal['source'].items():self.assertEqual(p.sha(HERE/k),v)
        self.assertEqual(d['signature'],p.sha(HERE/'sealed.json'))
        self.assertFalse(d['field_verified'])
        self.assertEqual((seal['prefixes'],seal['walks']),(90,9))
        control=p.read(HERE.parent/'branches/validation.json')
        self.assertEqual(control['no_plan'],d['reference']['raw'])
        for k,rows in d['metrics'].items():
            self.assertEqual(set(rows),set(map(str,SEEDS)))
            for seed,r in rows.items():
                old=control['scores'][seed]['control']
                self.assertEqual((r['points'],r['walks'],r['floor']),(83,9,old['floor']))
                self.assertEqual(r['hit5'],old['hit5']+r['gained']-r['lost'])
                if k=='111':
                    for m,n in old.items():self.assertEqual(r[m],n)
        q=p.read(HERE/'contrast.json')
        for k,v in q['source'].items():self.assertEqual(p.sha(HERE/k),v)
        self.assertEqual(q['effects'],differences(d))
        for g,r in q['effects'].items():
            self.assertEqual(len(r['pairs']),4)
            for row in r['pairs']:
                self.assertEqual(sum(a!=b for a,b in zip(row['off'],row['on'])),1)
if __name__=='__main__':unittest.main()
