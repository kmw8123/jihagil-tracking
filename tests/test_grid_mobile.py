"""No survey, user measurements or private model archive is needed."""
from types import SimpleNamespace
import unittest
import shutil
import subprocess
from grid_mobile import HERE,read
from grid_mobile.verify import verify,MISMATCH
from grid_mobile.parity import worker,compare


class ReportTests(unittest.TestCase):
    def test_replay_counts(self):
        result=verify()
        self.assertEqual((result['walks'],result['ticks'],result['windows']),(72,71272,35653))
        self.assertEqual(result['features'],31*result['slots'])
        self.assertTrue(all(result[key]==0 for key in MISMATCH))

    def test_bad_report_rejected(self):
        for k in ('source','windows','features','empty','valid',*MISMATCH):
            with self.subTest(k=k):
                doc=read('parity')
                if k=='source':
                    doc['source'].pop('joint.json')
                else:
                    doc['groups']['external']['counts'][k]+=10**7
                with self.assertRaises(ValueError):
                    verify(doc)


@unittest.skipUnless(shutil.which('node'),'Node required for JS replay')
class RuntimeTests(unittest.TestCase):
    def test_javascript(self):
        result=subprocess.run(['node','--test',str(HERE/'grid.test.mjs')],
                              timeout=45,capture_output=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_synthetic_floor_matrices(self):
        try:
            import numpy as np
            from route_transfer import field
        except ImportError:
            self.skipTest('Use the numerical environment for generated floors')
        doc=read('joint')
        model=doc['model']
        rng=np.random.default_rng(111872)

        def predict(x):
            scores=[]
            for a in x.astype(float).tolist():
                s=model['bias']
                for tree in model['trees']:
                    v=tree[0]
                    while isinstance(v,list):
                        f,t,l,r=v
                        v=tree[l if a[f]<=t else r]
                    s+=v
                scores.append(s)
            return np.array(scores)

        with worker(doc) as ask:
            for n in (1,4,8,127,128,129,601):
                ids=np.arange(n)
                z=field.STEP*((ids%24)+1j*(ids//24))
                bank=SimpleNamespace(n=n,z=z,ok=ids%2==0,count=ids+1)
                mats=[rng.normal(size=(5,n)) for _ in range(8)]
                mats[0][0]=.25
                mats[0][1]=rng.integers(-4,4,n)
                mats[0][2,:min(n,4)]=12.
                mats[0][3]=0.
                mats[2][4]=.00025
                aux=[np.arange(1,6) for _ in range(5)]
                aux[1][3]=0
                c,error,all_rows=compare(bank,mats,aux,SimpleNamespace(predict=predict),ask)
                self.assertTrue(all(c[k]==0 for k in MISMATCH),c)
                self.assertEqual(error,dict(feature=0.,raw=0.))
                self.assertFalse(all_rows[3,:,2].any())
                prefix=ask(bank,[a[:2] for a in mats],[a[:2] for a in aux])
                np.testing.assert_array_equal(prefix,all_rows[:2])


if __name__=='__main__':
    unittest.main()
