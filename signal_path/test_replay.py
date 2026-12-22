"""Regression checks on the residual model, floor gate and streaming equivalence."""
import unittest
import numpy as np
from .test_path import fixtures,read
from . import residual,sequence,correct,live,replay,sample,transfer,diagnose,reduced
from .prepare import load,HERE,checksum
from .texture import DELTAS
from .validate import corrections
from .survey import encode
from .prepare import display


class PathChecks(unittest.TestCase):
    def test_training_labels(self):
        rng=np.random.default_rng(19)
        y=rng.normal(size=21)+1j*rng.normal(size=21)
        e=abs(DELTAS[None]-y[:,None])
        np.testing.assert_allclose(residual.label(e),y,rtol=0.,atol=1.e-8)

    def test_gradient(self):
        rng=np.random.default_rng(731)
        x=rng.normal(size=(4,8,3))
        y=rng.normal(size=4)+1j*rng.normal(size=4)
        net=dict(kernel=rng.normal(size=(3,4)),weight=rng.normal(size=4),bias=rng.normal(size=4))
        _,g=residual.gradient(x,y,net)
        for k,v in net.items():
            for i in np.ndindex(v.shape):
                value=v[i]
                v[i]=value+1.e-5
                a=residual.gradient(x,y,net)[0]
                v[i]=value-1.e-5
                b=residual.gradient(x,y,net)[0]
                v[i]=value
                self.assertAlmostEqual((a-b)/2.e-5,g[k][i],places=6)

    def test_clears_after_change(self):
        s=sequence.Shift()
        for _ in range(21):s.step(1.,1.,1j,False)
        self.assertEqual(len(s.rows),8)
        self.assertEqual(s.step(2.,0.,0.,False),(0j,0j,0j))
        self.assertEqual(len(s.rows),1)
        s.step(2.,1.,1.,True)
        self.assertFalse(s.rows)
        s.step(np.nan,0.,0.,False)
        self.assertFalse(s.rows)

    def test_live(self):
        a,o,d,raw,n=fixtures()
        rng=np.random.default_rng(108)
        a.data['keys']=np.arange(8)
        packet=rng.uniform(0,22,(len(raw),8)).astype('f4')
        packet[43:52]=0.
        o['wifi'],o['radio']=encode(packet)
        d['take'][9:15]=True
        d['prior'][74,:2]=np.nan
        d.update(t=np.arange(1,len(raw)+1)/2.,start=np.array([0.]),ref=np.array(0j),
                 active=d['delta'],pressure=True)
        c=corrections(d,raw,o,a,n)
        z=sequence.select(d,raw,c)['slight']
        view=sequence.delay(d,display(d,z))
        m=live.PathDisplay(0.,0j,True,d['pts'],a,n,'slight')
        args=lambda j:(d['t'][j],raw[j],d['delta'][j],d['active'][j],d['prior'][j],
                 d['p'][j],d['take'][j],packet[j],o['field'][j],o['mag'][j])
        with self.assertRaises(ValueError):m.push(*args(2))
        self.assertFalse(m.frames)
        y=np.stack([m.push(*args(i)) for i in range(len(raw))])
        np.testing.assert_allclose(view,y,atol=1.e-4,rtol=0.)
        self.assertEqual(len(m.frames),25)
        self.assertEqual(len(m.packets),4)
        self.assertTrue(np.isnan(y[74]).all())

    def test_fixed_weights(self):
        for key,val in read('residual').items():
            path=HERE/(key+'.npz')
            self.assertEqual(checksum(path),val['sha256'])
            weights=load(path)
            self.assertEqual(set(weights),{'mean','std','kernel','bias','weight'})
            self.assertTrue(all(a.dtype.kind=='f' and np.isfinite(a).all() for a in weights.values()))
        for key,fn in [('sequence',sequence.lock),('residual',residual.lock),('correct',correct.lock),
            ('replay',replay.lock),('sample',sample.lock),('diagnose',diagnose.lock),
            ('transfer',transfer.lock),('reduced',reduced.lock)]:
            self.assertEqual(read(key+'_lock'),fn())

    def test_full_and_partial(self):
        stream=read('replay')
        self.assertEqual(stream['clock']['ticks'],56533)
        self.assertEqual(stream['clock']['records'],63)
        self.assertLessEqual(stream['clock']['max_error_m'],.001)
        self.assertEqual(stream['clock']['policy'],'slight')
        replayed=read('sample')
        self.assertGreaterEqual(replayed['records'],5)
        self.assertLessEqual(replayed['max_error_m'],.001)
        self.assertEqual(sum(row['ticks'] for row in replayed['walks']),replayed['ticks'])
        for yr,s in stream['scores'].items():
            prev=read('sequence')['scores'][yr]['slight']
            for key in ('pass5','pass3','gain','loss','wrong_xy_only','floor_count','changes_joint'):
                self.assertEqual(prev[key],s['live'][key])
        self.assertLessEqual(stream['motion']['live']['reverse_pct'],2.)
        self.assertLessEqual(stream['motion']['live']['ratio'],1.25)
        self.assertEqual(stream['scores']['all']['live']['jumps_over_3m'],0)

    def test_audit(self):
        diag=read('diagnostic')
        for yr,r in diag.items():
            s=read('replay')['scores'][yr]['live']
            self.assertEqual(s['pass5'],r['all']['pass5'])
            self.assertEqual(s['wrong_xy_only'],r['all']['only_xy'])
            for k in ('all','change','same','hand','backup','unseen_pair','previous_xy_miss'):
                v=r[k]
                self.assertEqual(v['pass5']+v['only_xy']+v['only_floor']+v['both'],v['n'])
                self.assertEqual(v['pass5']-v['gain']+v['loss'],v['before'])
        self.assertEqual(diag['all']['change']['n'],98)
        self.assertEqual(diag['all']['unseen_pair']['n'],419)

    def test_other_sites(self):
        data=read('transfer_fit')
        for yr,info in data.items():
            self.assertEqual(set(info['included']),set(data)-{yr})
            self.assertEqual(info['marks'],sum(read('examples')[k]['marks'] for k in data if k!=yr))
            self.assertEqual(info['direct']['samples'],info['marks'])
            self.assertEqual(info['augmented']['samples'],2*info['marks'])
        self.assertEqual(read('transfer')['scores']['all']['held']['references'],691)

    def test_masked_comparison(self):
        import json
        prev=json.loads((HERE.parent/'sparse_recovery/validation.json').read_text('utf8'))
        for yr,s in read('reduced')['scores'].items():
            for condition in ('sparse','none'):
                for k in ('pass5','pass3','p90_m','floor_count','changes_joint'):
                    self.assertEqual(prev['scores'][yr][condition][k],s[condition][k])
                self.assertEqual(s[condition+'_new']['references'],s[condition]['references'])

    def test_switching_profile(self):
        from . import probe
        self.assertEqual(probe.lock(),read('probe_lock'))
        rows=read('probe')
        self.assertGreaterEqual(len(rows),5)
        self.assertTrue(all(x['error_m']<=.001 and x['before_m']<=.001 for x in rows))
        self.assertGreater(sum(x['switches'] for x in rows),0)
        self.assertGreater(sum(x['with_wifi'] for x in rows),0)
        self.assertGreater(sum(x['ticks']-x['with_wifi'] for x in rows),0)
