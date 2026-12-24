"""Public metadata and generated grids only. No private data dependencies."""
import unittest
import shutil
import subprocess
from temporal_input import HERE,read
from temporal_input.verify import verify
from temporal_input.parity import worker,compare,LIMITS


class EvidenceTests(unittest.TestCase):
    def test_replay_report(self):
        totals=verify()
        self.assertEqual((totals['walks'],totals['ticks'],totals['features']),
                         (72,71272,207643072))

    def test_metadata_rejection(self):
        for key in ('source','different_mask','different_rival','different_bits',
                    'different_position','features','different_vote'):
            doc=read('parity')
            if key=='source':
                doc['source'].pop('stream.mjs')
            else:
                doc['groups']['external']['counts'][key]+=1
            with self.subTest(key=key),self.assertRaises(ValueError):
                verify(doc)


@unittest.skipUnless(shutil.which('node'),'Node is required to run the JS checks')
class RuntimeTests(unittest.TestCase):
    def test_javascript(self):
        result=subprocess.run(['node','--test',str(HERE/'stream.test.mjs')],
                              timeout=45,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_generated_grids(self):
        try:
            import numpy as np
            from temporal_vote import network
        except ImportError:
            self.skipTest('Use research Python for synthetic comparisons')
        doc=read('../temporal_vote/time')
        model=network.unpack('time',doc['model'])
        rng=np.random.default_rng(724351)
        with worker(doc) as ask:
            for n,angle in ((1,0.),(23,.35),(64,-1.2),(181,.75)):
                rot=np.exp(1j*angle)
                v=(.44+.23j*rng.normal(size=n))*rot
                z=np.cumsum(v)+17.-12j
                floor=np.arange(n)//55
                base=np.column_stack((z.real,z.imag,floor))
                ref=floor.astype(float)
                m=(n+1)//2
                score=rng.uniform(-.2,1.2,(m,8))
                grid=z[::2,None]+rot*(rng.normal(size=(m,8))*4+2j*rng.normal(size=(m,8)))
                # Stable ties and exact distance boundaries under rotation.
                grid[0]=z[0]+rot*np.array([.35,.35000002,3.,3.00000002,5.,5.00000002,64.99999998,65.])
                score[0]=1.
                if n>12:
                    grid[1,2]=np.nan
                    score[2,3]=np.nan
                    base[6]=np.nan
                    ref[9]+=1
                    v[10]=np.nan
                if n>40:
                    base[22,:2]=np.nan
                    score[17:20]=0.
                data=dict(v=v,base=base,reference=ref,z=grid,score=score)
                c,e=compare(data,ask,model)
                self.assertEqual(c['ticks'],n)
                self.assertEqual(c['features'],m*13*16*28)
                for k in ('different_mask','different_feature','different_location',
                          'different_bits','different_rival','different_threshold','different_position'):
                    self.assertEqual(c[k],0,k)
                for key in LIMITS:
                    self.assertLessEqual(e[key],LIMITS[key],key)

    def test_prefix_invariance(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('Use research Python for synthetic comparisons')
        rng=np.random.default_rng(19941)
        n=60
        t=np.arange(n)
        clock=np.column_stack((.3*t,t*0.,t*0+2,t*0+.3,t*0.,t*0+2))
        shape=(n//2,8)
        z=.6*np.arange(n//2)[:,None]+rng.normal(size=shape)+1j*rng.normal(size=shape)
        score=rng.random(shape)
        with worker(read('../temporal_vote/time')) as ask:
            full=ask(True,clock,z,score)
            prefix=ask(True,clock[:27],z[:14],score[:14])
            for j,(x,y) in enumerate(zip(full,prefix,strict=True)):
                np.testing.assert_array_equal(x[:27 if j==0 else 14],y)


if __name__=='__main__':
    unittest.main()
