"""Public checks and generated measurements only. No development files needed."""
import shutil
import subprocess
import unittest
from yaw_live import HERE,ARMS,ATOL,read
from yaw_live.parity import worker,replay
from yaw_live.verify import verify


class YawLiveTests(unittest.TestCase):
    def test_public_report(self):
        self.assertTrue(verify())

    def test_source_or_counter_change_fails(self):
        for field in ('source','max_abs_m','brakes','direct','changes'):
            with self.subTest(field=field):
                report=read('parity')
                if field=='source':
                    report['source'].pop('live.mjs')
                else:
                    report['groups']['missing']['research']['brake'][field]+=1
                with self.assertRaises(ValueError):
                    verify(report)


@unittest.skipUnless(shutil.which('node'),'Node.js required for JS tests')
class YawLiveRuntime(unittest.TestCase):
    def test_javascript(self):
        p=subprocess.run(['node','--test',str(HERE/'live.test.mjs')],capture_output=True,timeout=30)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)

    def test_reset_and_first_observation(self):
        rows=[[0,0,-2,12,0,False,False] for _ in range(24)]
        rows[15][-1]=True
        with worker() as compare:
            old=compare(False,0j,rows)
            for k in ARMS:
                self.assertEqual([r[3] for r in old[k]],[0]*11+[1]*4+[0]*9)
                self.assertEqual(old[k][:12],compare(False,0j,rows[:12])[k])
            rows[0][-2]=True
            expected=[[0,0,0,0,-2] for _ in rows]
            self.assertEqual(compare(False,0j,rows)['brake'],expected)

    def test_differential_replay(self):
        try:
            import numpy as np
            from yaw_anchor import switch
        except ImportError:
            self.skipTest('Use the research Python environment for NumPy and SciPy')
        rng=np.random.default_rng(714396)
        t=np.arange(1,180)*.5
        xy=lambda: rng.normal(size=len(t))+1j*rng.normal(size=len(t))
        base=.12*np.cumsum(xy())
        target=base+xy()*5.
        levels=np.arange(len(t))//43-2
        empty=np.array([])
        with worker() as compare:
            for heading,magnetic in ((empty,empty),(np.array([6.]),empty),(empty,np.array([6.01])),
                                     (np.array([-1.]),empty),(empty,np.array([30.,30.,40.]))):
                def flags(x):
                    return np.diff(np.r_[0,np.searchsorted(x,t,side='right')])>0
                active=switch.missing(t,heading,magnetic)
                result=replay(compare,base[0],base,target,levels,flags(heading),
                              flags(magnetic),active,False)
                self.assertEqual(set(result),set(ARMS))
                for values in result.values():
                    self.assertLessEqual(values['max_abs_m'],ATOL)
                    self.assertEqual(values['changes'],int(active.sum()))
                if len(heading)+len(magnetic)==0:
                    self.assertGreater(result['brake']['brakes'],0)
            stats=replay(compare,0j,base,target,levels,flags(empty),flags(empty),
                         np.ones(len(t),bool),True)
            self.assertEqual(stats['replace']['changes'],len(t))


if __name__=='__main__':
    unittest.main()
