"""Reference-free integration and synthetic sparse geometry."""
import json,unittest
from hashlib import sha256
from pathlib import Path
import numpy as np
from inertial_shift.stats import trajectory,grade,compare,group


def synthetic(increments,measurements,clock=None):
    v=np.asarray(increments,complex)
    q=np.asarray(measurements,complex)
    n=len(v)
    t=np.arange(1,n+1)*.5
    positions=np.column_stack([v.cumsum().real,v.cumsum().imag,np.zeros(n)])
    y=np.zeros((len(q),4))
    y[:,0]=clock if clock is not None else np.r_[0.,t]
    paths=dict(raw=trajectory(v),active=trajectory(v))
    return grade(t,positions,positions,positions,paths,y,q,q[0])


class InertialShift(unittest.TestCase):
    def test_accumulation_no_reset(self):
        d=synthetic([4,4,5j],[0,10,14,14+5j])
        np.testing.assert_array_equal(d['active_cumulative'],[4.,8.,8+5j])
        np.testing.assert_array_equal(d['active_segment'],[4.,4.,5j])
        np.testing.assert_allclose(d['turn'],[-1,0,90])
        r=group([d],True)
        self.assertEqual(r['active']['cumulative']['pass5'],0)
        self.assertEqual(r['active']['segment']['pass5'],2)
        self.assertEqual(r['angle']['middle']['n'],1)

    def test_one_way_only_prefix_and_sparse_clocks(self):
        x=synthetic([1,2,3,4],[0,1,6],[0,.99,1.51])
        z=synthetic([1,2,3,50],[0,1,6],[0,.99,1.51])
        for k in x:
            np.testing.assert_array_equal(x[k],z[k])
        np.testing.assert_array_equal(x['active_segment'],[1.,5.])
        with self.assertRaises(ValueError):
            synthetic([1,2,3,4],[0,1,6],[0,.4,1.51])

    def test_degree_and_distance_bins(self):
        q=np.asarray([0.,5.,20.,-10.,21.])
        r=group([synthetic(np.diff(q),q)],True)
        self.assertEqual([b['n'] for b in r['distance'].values()],[1,1,1,1])
        self.assertEqual(r['angle']['large']['n'],2)
        self.assertEqual(r['active']['segment']['pass3'],4)

    def test_heading_exclusion_and_nonfinite_steps(self):
        d=compare(np.asarray([0j,1j,-1+0j]),np.asarray([5.,1.,1.]))
        self.assertEqual((d['angle_n'],d['angle_mae_deg'],d['angle_over45']),(2,135.,2))
        self.assertIsNone(compare(np.zeros(0),np.zeros(0))['median_m'])
        with self.assertRaises(ValueError):
            trajectory(np.array([np.nan+0j]))

    def test_public_counts(self):
        root=Path(__file__).resolve().parents[1]/'inertial_shift'
        doc=json.loads((root/'aggregate.json').read_text('utf8'))
        for key,value in doc['source'].items():
            self.assertFalse(Path(key).is_absolute())
            self.assertEqual(sha256((root/key).read_bytes()).hexdigest(),value)
        for split,n,t,p in [('train',311,139021,4032),('validation',63,56533,691)]:
            summary=doc['results'][split]
            r,counts=summary['all'],doc['counts'][split]
            self.assertEqual((r['walks'],r['marks'],counts['ticks'],counts['prefix']),(n,p,t,5))
            self.assertEqual(counts['exact'],t)
            expected=(2976,2976,1509,1509) if split=='train' else (446,459,522,584)
            for stage,total in zip(('baseline','filtered','common','actual'),expected,strict=True):
                self.assertEqual(r[stage]['joint5'],total)
                self.assertEqual(sum(s[stage]['joint5'] for s in summary['sites'].values()),total)
            self.assertEqual(r['active']['cumulative']['pass5'],1252 if split=='train' else 135)
            self.assertEqual(r['active']['segment']['pass5'],3132 if split=='train' else 394)
            self.assertEqual(sum(a['marks'] for a in summary['sites'].values()),p)
            for key in ('angle','distance','interval','elevation','since_start'):
                self.assertEqual(sum(a['n'] for a in r[key].values()),p)
            for key,data in r['by_distance_turn'].items():
                self.assertEqual(sum(a['n'] for a in data.values()),r['distance'][key]['n'])
            for key in ('segment','cumulative'):
                for model in ('raw','active'):
                    a=r[model][key]
                    self.assertEqual(a['n'],p)
                    self.assertLessEqual(a['angle_n'],p)
                    self.assertLessEqual(a['pass3'],a['pass5'])
            if split=='train':
                self.assertEqual(r['actual'],r['common'])
                self.assertEqual(r['actual']['joint5'],1509)


if __name__=='__main__':
    unittest.main()
