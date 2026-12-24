"""Tests use frozen public metadata and generated candidate arrays only."""
import shutil
import subprocess
import unittest
from temporal_live import HERE,read,HEAD_ATOL,DISPLAY_ATOL
from temporal_live.verify import verify


class LiveTests(unittest.TestCase):
    def test_counters(self):
        self.assertEqual(verify()['ticks'],71272)

    def test_dependencies(self):
        d=read('parity')
        d['source'].pop('live.mjs')
        with self.assertRaises(ValueError):
            verify(d)
        d=read('parity')
        d['groups']['external']['counts']['heads']+=1
        with self.assertRaises(ValueError):
            verify(d)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_javascript(self):
        r=subprocess.run(['node','--test',str(HERE/'live.test.mjs')],capture_output=True,timeout=45)
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)

    @unittest.skipUnless(shutil.which('node'),'Node required')
    def test_generated_forward_and_controller(self):
        try:
            import numpy as np
            from temporal_vote import network
            from temporal_live.parity import compare,worker
        except ImportError:
            self.skipTest('Use the research environment for numeric tests')
        rng=np.random.default_rng(714396)
        doc=read('../temporal_vote/time')
        params=network.unpack('time',doc['model'])
        with worker(doc) as step:
            for n in (13,76,157):
                v=.4+.1j*rng.normal(size=n)
                z=np.cumsum(v)
                base=np.column_stack((z.real,z.imag,np.arange(n)//28))
                floor=base[:,2].copy()
                base[6]=np.nan
                floor[10]+=1
                count=(n+1)//2
                loc=z[::2,None]+5.+rng.normal(size=(count,8))+1j*rng.normal(size=(count,8))
                data=dict(base=base,v=v,reference=floor,z=loc,score=rng.uniform(.1,.95,loc.shape))
                stats,errors=compare(data,step,params)
                self.assertEqual(stats['ticks'],n)
                self.assertEqual(stats['missing'],1)
                self.assertEqual(stats['windows'],count)
                self.assertLessEqual(errors['head'],HEAD_ATOL)
                self.assertLessEqual(errors['position'],DISPLAY_ATOL)


if __name__=='__main__':
    unittest.main()
