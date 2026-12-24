"""Generated regression cases and aggregate checks. No private trajectories."""
import shutil
import subprocess
import unittest
from corridor_live import ARMS,ATOL,HERE,read
from corridor_live.parity import worker,differential
from corridor_live.verify import verify


class CorridorReports(unittest.TestCase):
    def test_aggregate(self):
        self.assertTrue(verify())
        groups=read('parity')['groups']
        self.assertEqual(sum(g['controls']['walks'] for g in groups.values()),72)
        self.assertEqual(sum(g['controls']['ticks'] for g in groups.values()),71272)

    def test_invalid_results_fail_closed(self):
        for case in ('source','max_abs_m','direct','gaps','fields','missing'):
            d=read('parity')
            r=d['groups']['external']['arms']['augmented']['damp']
            if case=='source':
                d['source'].pop('live.mjs')
            elif case=='missing':
                d['groups']['research']['arms'].pop('blend')
            elif case=='fields':
                r['private']=0
            else:
                r[case]+=1
            with self.subTest(case=case),self.assertRaises(ValueError):
                verify(d)


@unittest.skipUnless(shutil.which('node'),'Install Node.js to run JS tests')
class CorridorRuntime(unittest.TestCase):
    def test_js(self):
        p=subprocess.run(['node','--test',str(HERE/'live.test.mjs')],capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)

    def test_fresh_walk_and_unseen_suffix(self):
        q=[.75,.1,.4,.3,.85,6]
        rows=[[[0,0,-2],[0,0,-2],[7,1,-2],[0,0],q] for _ in range(24)]
        with worker() as ask:
            first=ask(rows)
            self.assertEqual(first[:11],ask(rows[:11]))
            rows[11:]=[[None,None,None,None,None]]*13
            z=ask(rows)
            self.assertEqual(first[:11],z[:11])
            self.assertEqual(z[11:],[6*[None]+[0]]*13)

    def test_differential_replay(self):
        try:
            import numpy as np
            from survey_reverse import cross
        except ImportError:
            self.skipTest('Use the research Python environment for the differential test')
        with worker() as ask:
            for seed in (0,1,2,3):
                rng=np.random.default_rng(714390+seed)
                n=180
                v=.3+.06*(rng.normal(size=n)+1j*rng.normal(size=n))
                track=np.cumsum(v)
                base=np.column_stack((track.real,track.imag,np.arange(n)//60-2))
                def offset(d):
                    p=base.copy()
                    p[:,0]+=d+.2*rng.standard_normal(n)
                    return p
                q=np.tile([.68,.12,.31,.4,.8,6.],(n,1))
                q[24:35,0]=.4
                q[46:52,1]=.46
                q[82,1]=np.nan
                q[100:121,3]=.024
                q[130:132,0]=0.
                old=offset(-8.)
                old[75]=np.nan
                new=offset(21.)
                new[133,2]-=1
                new[147,0]=np.nan
                v[142]=np.nan+0j
                base[51:54]=np.nan
                base[113]=np.nan
                if seed==1:
                    base[0]=np.nan
                if seed==2:
                    base[-1]=np.nan
                if seed==3:
                    base[16,2]-=1
                w=dict(previous=old,augmented=new,v=v,raw_previous=old,raw_augmented=new,
                       raw_blend=offset(0.),q_previous=q,q_augmented=q,q_blend=q)
                ref=cross.relative(base,w)
                for arm,tag in zip(ARMS,('previous','augmented','blend'),strict=True):
                    damp=ref['damp'] if arm=='augmented' else cross.damp(ref[arm])
                    report=differential(ask,base,w,tag,ref[arm],damp)
                    for result in report.values():
                        self.assertLessEqual(result['max_abs_m'],ATOL)
                        self.assertEqual(result['gaps'],4+int(seed in (1,2)))
                        self.assertEqual(result['ticks'],n)


if __name__=='__main__':
    unittest.main()
