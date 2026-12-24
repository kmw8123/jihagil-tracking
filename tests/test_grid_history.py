"""Aggregate verification and synthetic grids. No measurement cache is read."""
import shutil
import subprocess
import unittest
from grid_history import HERE,read
from grid_history.parity import compare,worker
from grid_history.verify import MISMATCH,verify


class ReportTests(unittest.TestCase):
    def test_development_totals(self):
        c=verify()
        self.assertEqual((c['walks'],c['ticks'],c['windows']),(72,71272,35653))
        self.assertEqual((c['unmapped'],c['empty']),(7,15))
        self.assertEqual(c['matrix_values'],8*c['cells'])
        self.assertEqual(c['aux_values'],(35653-7)*5)
        self.assertFalse(any(c[k] for k in MISMATCH))

    def test_changed_inputs_and_metrics(self):
        for k in ('source','latency','aux_values','ticks','matrix_values','empty',*MISMATCH):
            d=read('parity')
            if k=='source':
                d['source'].pop('history.mjs')
            elif k=='latency':
                d['latency_ms']['through_candidates']['p95']=-.1
            else:
                d['groups']['research']['counts'][k]+=1
            with self.subTest(k=k),self.assertRaises(ValueError):
                verify(d)


@unittest.skipUnless(shutil.which('node'),'Node required')
class HistoryTests(unittest.TestCase):
    def test_javascript(self):
        result=subprocess.run(['node','--test',str(HERE/'history.test.mjs')],
                              timeout=60,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_generated_floors(self):
        try:
            import numpy as np
            from route_transfer import field
        except ImportError:
            self.skipTest('Use the numerical environment for synthetic comparison')
        rng=np.random.default_rng(20261224)

        def radio(n,k):
            a=rng.random((n,k))
            a[rng.random((n,k))<.7]=0.
            return field.h.unit(a)

        def survey(n):
            k=rng.integers(-8,9,(n,2))
            return field.Floor(dict(z=1.5*(k[:,0]+1j*k[:,1]),ok=rng.random(n)>.2,
                                    mag=rng.normal(size=(n,3)),
                                    wifi=radio(n,16),ble=radio(n,5)))

        banks={2:survey(137),3:survey(1),0:survey(89)}
        n=192
        tick=np.arange(n)
        levels=np.full(n,2.)
        levels[61:64]=0.
        levels[70:89]=3.
        levels[121:125]=np.nan
        starts=np.maximum.accumulate(np.where(
            np.r_[True,levels[1:]!=levels[:-1]]|(tick==150),tick,0))
        step=rng.uniform(-2.,2.,n)+1j*rng.uniform(-1.5,1.5,n)
        step[:10]=np.array([0.,.75,-2.25,1.5,15.5,0.,0.,0.,0.,.001])
        step[10:60]=2.
        step[165:]=0.
        q=dict(tick=tick*2,start=starts,floor=levels,u=step.cumsum(),arc=abs(step).cumsum(),
               mag=rng.normal(0,20,(n,3)).astype('f4'),ok=rng.random(n)>.25,
               wifi=radio(n,16).astype('f4'),ble=radio(n,5).astype('f4'))
        for key in ('ok','wifi','ble'):
            q[key][105:121]=0
        with worker() as (send,ask):
            send(banks)
            counts,error,ns=compare(q,banks,ask)
            self.assertEqual(counts['unmapped'],4)
            self.assertGreater(counts['zero_support'],0)
            self.assertEqual(error,{'matrices':0.,'aux':0.})
            self.assertEqual(ns.shape,(n,2))
            self.assertTrue((ns[:,1]>=ns[:,0]).all())
            self.assertFalse(any(counts[k] for k in MISMATCH))
            # Same beginning despite different pipe boundaries and later values.
            first=ask(1,banks[2].n,q,np.arange(40))
            again=ask(1,banks[2].n,q,np.arange(18))
            for x,y in zip(first[0],again[0],strict=True):
                np.testing.assert_array_equal(x[:18],y)
            for k in first[2]:
                np.testing.assert_array_equal(first[2][k][:18],again[2][k])


if __name__=='__main__':
    unittest.main()
