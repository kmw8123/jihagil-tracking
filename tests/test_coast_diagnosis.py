"""No private files. Exercise the clock-only constructor and published counts."""
import json
import unittest
import numpy as np
from coast_diagnosis import core, audit


class ClockOnly(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(90)*.5
        self.p=np.c_[self.t*3,-self.t,np.ones(len(self.t))]
        self.v=np.arange(90)*.01-.1j

    def test_anchor_order_and_mixture(self):
        result,ok=core.candidates(self.t,self.p,self.v)
        np.testing.assert_array_equal(result[:,0],self.p)
        for j,k in enumerate(core.LAGS):
            self.assertFalse(ok[:2*k,j].any())
            self.assertTrue(ok[2*k:,j].all())
            for i in (2*k, 2*k+2, 89):
                d=sum(self.v[i-2*k+1:i+1])
                q=self.p[i-2*k]+[d.real,d.imag,0]
                np.testing.assert_allclose(result[i,1+j],q,atol=1e-10)
                np.testing.assert_allclose(result[i,1+j+core.K],(q+self.p[i])/2,atol=1e-10)
        self.v[70:]=100j
        self.p[70:]=-50
        changed,_=core.candidates(self.t,self.p,self.v)
        np.testing.assert_array_equal(result[:70],changed[:70])

    def test_gap_and_return_to_floor(self):
        self.t[7:]+=.5
        self.v[15]=np.nan
        self.p[21,0]=np.nan
        self.p[30,2]=0
        result,ok=core.candidates(self.t,self.p,self.v)
        self.assertEqual(np.flatnonzero(~ok[:,0]).tolist(),
                         [0,1,7,8,15,16,17,21,22,23,30,31,32])
        for i,k in enumerate(core.LAGS):
            for j in (i+1,i+1+core.K):
                np.testing.assert_array_equal(result[~ok[:,i],j],self.p[~ok[:,i]])
        with self.assertRaises(ValueError):
            core.candidates(self.t[::-1],self.p,self.v)

    def test_exclusive_recoveries_not_double_counted(self):
        e=np.zeros((6,15,3))
        e[:,:,0]=np.array([6,5,6,7,10,np.inf])[:,None]
        e[:4,:,1]=1
        e[0,8:10,0]=5
        e[1,[1,12],0]=6
        e[2,[6,7],0]=3
        e[4,1,0]=0
        valid=np.ones((6,7),bool)
        s=core.summary(e,valid)
        self.assertEqual((s['n'],s['floor'],s['missing']),(6,4,1))
        r=s['5']
        self.assertEqual((r['previous'],r['ceiling'],r['unreachable']),(1,3,1))
        self.assertEqual((r['gains']['only_half'],r['gains']['long_only']),(1,1))
        self.assertEqual(r['losses']['any'],1)
        self.assertEqual(s['3']['ceiling'],1)
        valid[0,0]=False
        with self.assertRaises(ValueError):
            core.summary(e,valid)

    def test_aggregate(self):
        doc=json.loads(audit.OUT.read_text('utf8'))
        self.assertEqual(doc['source'],audit.version())
        self.assertEqual((doc['prefix_checks'],doc['shared_multi_xy5']),(135,18))
        for mode,base in zip(core.MODES,(658,523,292)):
            m=doc['modes'][mode]
            self.assertEqual(m['all']['5']['previous'],base)
            for radius in ('3','5'):
                for k in ('previous','xy','ceiling','unreachable'):
                    self.assertEqual(m['all'][radius][k],m['multi'][radius][k]+m['single'][radius][k])
                for block in ('all','multi','single'):
                    stats=m[block][radius]
                    self.assertEqual(stats['ceiling'],stats['previous']+stats['gains']['any'])
                    self.assertEqual(stats['ceiling']+stats['unreachable'],m[block]['floor'])
                    for k in ('gains','losses'):
                        x=stats[k]
                        self.assertEqual(x['any'],x['short']+x['long_only'])
                        self.assertEqual(x['any'],x['any_full']+x['only_half'])
        for mode,n in [('research',22),('phone',105)]:
            m=doc['modes'][mode]
            self.assertEqual(m['multi']['5']['xy'],n)
            extra=m['posthoc_multi_5']
            self.assertEqual(m['multi']['5']['gains']['any'],
                             extra['recovered_by_both']+extra['clock_only'])


if __name__=='__main__':
    unittest.main()
