"""Synthetic checks and saved aggregate validation. Uses no raw measurements."""
import json
import unittest
import numpy as np

from carry_accumulation import sensors as s,checkpoints as c,report as r


def uniform(n=15,hz=1):
    return (np.ones(n*hz,dtype=complex)/hz,np.arange(n*hz+1,dtype=complex)/hz,
            np.ones(n*hz,bool))


class AccumulationTest(unittest.TestCase):
    def test_stationary_bias_applies_to_next_sample_only(self):
        t = np.arange(301)/100.
        z = t*0
        a = np.c_[t,z,z,z+9.81]
        g = np.c_[t,z,z,z+.02]
        fixed,quiet = s.zero_rate(a,g)
        self.assertEqual(quiet,3)
        np.testing.assert_allclose(fixed[:101,3],.02)
        np.testing.assert_allclose(fixed[101:201,3],.015)
        np.testing.assert_allclose(fixed[201:,3],.01125)
        g[201:,3] += .6
        later,quiet = s.zero_rate(a,g)
        self.assertEqual(quiet,2)
        np.testing.assert_array_equal(later[:201],fixed[:201])
        g[:,3] = .079
        clipped,_ = s.zero_rate(a,g)
        np.testing.assert_allclose(clipped[101:201,3],.069)

    def test_magnetic_suppression_and_direction(self):
        axes = np.zeros((32,100,3),complex)
        axes[:,:,0] = 1.
        axes[:,:,1] = 1j
        t = np.arange(3201)/100.
        field = np.c_[t,30.*(t<=3),30.*(t>3),t*0.]
        result = s.magnetic_rotation(field,axes,2,1)
        np.testing.assert_allclose(result[0],1.)
        np.testing.assert_allclose(result[-1],-1j,atol=1.e-10)
        prefix = s.magnetic_rotation(field[:1501],axes[:15],2,1)
        np.testing.assert_allclose(result[:len(prefix)],prefix)
        field[:,1:] /= 100.
        np.testing.assert_allclose(s.magnetic_rotation(field,axes,2,1),1.)

    def test_update_never_improves_current_score(self):
        for hz in (1,2):
            v,z,ok = uniform(10,hz)
            path,count = c.replay(1j*v,z,ok,hz,5,'both')
            np.testing.assert_allclose(path[:5*hz],1j*z[1:5*hz+1])
            np.testing.assert_allclose(path[5*hz:],z[5*hz+1:])
            self.assertEqual(count,dict(scheduled=1,positions=1,bearings=1))
            heading,_ = c.replay(1j*v,z,ok,hz,5,'heading')
            np.testing.assert_allclose(heading[5*hz:],z[5*hz+1:]-5+5j)
            position,_ = c.replay(1j*v,z,ok,hz,5,'position')
            np.testing.assert_allclose(position[-1],5+5j)
            blend,_ = c.replay(1j*v,z,ok,hz,5,'two_points')
            np.testing.assert_allclose(blend[-1],5+5j*np.exp(-1j*np.pi/12))

    def test_missing_observations_and_stationary_fix(self):
        v,z,ok = uniform()
        z[5] = np.nan
        ok[9] = False
        out,n = c.replay(1.2*v,z,ok,1,5,'both')
        self.assertEqual(n,dict(scheduled=2,positions=1,bearings=0))
        np.testing.assert_allclose(out[[4,9,14]],[6.,12.,16.])
        for p in ('heading','both','two_points'):
            _,n = c.replay(v,z*0.,ok,1,5,p)
            self.assertEqual(n['bearings'],0)
        with self.assertRaises(ValueError):
            c.replay(v,z,ok,1,1,'both')

    def test_elapsed_bins_and_boundaries(self):
        v,z,ok = uniform(123,2)
        z[31] = np.nan
        mask = np.isfinite(z[1:])
        error = abs(z[1:])
        examples = [dict(valid=mask,errors={'corrected':error},
                         simulation=c.all_errors(v,z,ok,2))]
        primary,diag = r.group_clock(examples,2)
        self.assertEqual(primary['n'],245)
        self.assertEqual(diag['excluded'],1)
        self.assertEqual(primary['scores']['corrected']['pass3'],6)
        self.assertEqual(primary['scores']['corrected']['pass5'],10)
        self.assertEqual([b['n'] for b in primary['elapsed'].values()],[30,29,60,120,6])
        self.assertEqual(r.mean([(1,dict(pass3=0,pass5=0,mae=7.)),
                                 (10,dict(pass3=10,pass5=10,mae=0.))])['pct5'],50.)

    def test_saved_comparison_and_provenance(self):
        primary = json.loads(r.OUTPUT.read_text('utf8'))
        diag = json.loads(r.DIAGNOSTIC.read_text('utf8'))
        r.verify(primary,diag)
        self.assertEqual(primary['macro']['half']['still']['conditions'],11)
        diag['postlaunch_truth'] = False
        with self.assertRaises(ValueError):
            r.verify(primary,diag)
        diag['postlaunch_truth'] = True
        primary['groups']['Tyrex']['pocket_running']['whole']['scores']['prior']['mae'] += .01
        with self.assertRaises(ValueError):
            r.verify(primary,diag)
        primary = json.loads(r.OUTPUT.read_text('utf8'))
        primary['source']['experiment.py'] = ''
        with self.assertRaises(ValueError):
            r.verify(primary,diag)


if __name__=='__main__':
    unittest.main()
