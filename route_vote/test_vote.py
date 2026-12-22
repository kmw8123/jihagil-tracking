"""Offline contract checks for the route-wise candidate training and the diagnostic."""
import json
import unittest
import numpy as np
from motion_bank.test_bank import fixture
from causal_audit.isolated import isolated
from .prepare import HERE,load,lock,checksum
from .validate import held,signature,lock as replay_lock,pool,NAMES,predict,decisions


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class VoteTest(unittest.TestCase):
    def test_scope(self):
        with self.assertRaises(ValueError):held(('2019','train',0))
        with self.assertRaises(ValueError):held(('2017','validation',0))
        with self.assertRaises(ValueError):held(('2022','test',0))

    def test_old_and_truncated_grid(self):
        d,c,p,index=fixture()
        z,x=pool(d,c,p,c,p,index)
        ref=isolated(d,c,p)
        np.testing.assert_allclose(z[:,NAMES.index('prior')],ref,atol=1.e-8,rtol=0)
        self.assertTrue(np.isfinite(x).all())
        for n in (18,62,110):
            limited=dict(prior=d['prior'][:n],v=d['v'][:n])
            use=np.array([n-1])
            a,b=pool(limited,c,p[:n],c,p[:n],index,use)
            np.testing.assert_allclose(z[use],a)
            np.testing.assert_allclose(x[use],b,atol=1.e-5)

    def test_absent_and_previous_floor(self):
        d,c,p,index=fixture()
        alt=p.copy()
        alt[:91]=np.roll(alt[:91],5,axis=1)
        a,b=pool(d,c,p,c,p,index)
        u,v=pool(d,c,alt,c,alt,index)
        np.testing.assert_allclose(a[91:],u[91:],atol=1.e-7)
        np.testing.assert_allclose(b[91:],v[91:],atol=1.e-5)
        blank=p*0.
        a,b=pool(d,c,blank,c,blank,index)
        np.testing.assert_allclose(a,np.repeat(a[:,:1],a.shape[1],axis=1))
        for key,z in decisions(a,predict(b,load(HERE/'model.npz'))).items():
            np.testing.assert_allclose(z,a[:,0],atol=1.e-7,err_msg=key)

    def test_coverage(self):
        r=read('audit')
        for venue,s in r.items():
            for k,d in s.items():
                keys=('wrong_level','display_hit','postprocess','base_only','with_current','with_past','absent')
                self.assertEqual(sum(d[n] for n in keys),d['n'])
                for group in ('not_present','xy_miss'):
                    self.assertLessEqual(d[group]['sampled3'],d[group]['sampled6'])
                    self.assertLessEqual(d[group]['sampled6'],d[group]['sampled10'])
            self.assertEqual(s['all']['n'],s['stable']['n']+s['changed']['n'])

    def test_locks(self):
        self.assertEqual(lock(),read('prepare_lock'))
        self.assertEqual(signature(),read('fit_lock'))
        self.assertEqual(replay_lock(),read('validation_lock'))
        self.assertEqual(checksum(HERE/'model.npz'),read('fit')['weight_hash'])
        self.assertEqual(read('fit')['markers']*len(NAMES),read('fit')['rows'])
        for g in read('crossfit').values():
            self.assertEqual(sum(f['held'] for f in g['folds']),g['records'])
            for h in g['folds']:self.assertEqual(h['fit']+h['held'],g['records'])

    def test_comparison(self):
        r=read('validation')
        for key,m in r['scores']['all'].items():
            self.assertEqual(m['references'],691)
            self.assertEqual(m['floor_count'],675)
            self.assertEqual(m['pass5']-m['gain']+m['loss'],579)
            self.assertEqual(m['jumps_over_3m'],0)
