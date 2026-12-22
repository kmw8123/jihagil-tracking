"""No external measurement files, internet or phone required."""
import json
import unittest
import numpy as np
from .model import evidence, predict, admissible, apply
from .phase import pending, phase
from .validate import HERE, configure, lock, update
from .phase_validate import update as restricted
from .timing import counts, delayed, update as timed, lock as timing_lock
from .fit import checksum


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


class EvidenceTest(unittest.TestCase):
    def test_frozen_inputs_and_policies(self):
        selected, configs = configure()
        self.assertEqual(selected,'motion')
        self.assertEqual(configs[selected][1],[.4,6])
        self.assertEqual(lock(), read('validation_lock'))
        data = read('training')
        self.assertEqual(sum(data['folds']),data['records'])
        self.assertEqual((data['points'],data['transitions']),(1249,192))
        for key in configs:
            grid = data[key]['all']
            pick = min(range(len(grid)),key=lambda i:(grid[i]['wrong'],grid[i]['lost'],
                                                       grid[i]['switches'],i))
            self.assertEqual(data[key]['selected'],pick)
            for entry in grid:
                self.assertEqual(entry['wrong'],grid[0]['wrong']-entry['recovered']+entry['lost'])

    def test_prefix_and_pressure_exclusion(self):
        rng = np.random.default_rng(9191)
        n = 99
        o = dict(X=rng.normal(size=(n,88)),turn=rng.normal(size=n),valid=rng.random(n)>.05)
        level = rng.integers(0,3,size=n).astype(float)
        selected,configs = configure()
        width = len(configs['combined'][0]['columns']) - len(configs['motion'][0]['columns'])
        signals = rng.normal(size=(n,width))
        full,p,v = evidence(o,level,signals)
        ref = phase(level,o,signals,configs)
        o['X'][:,86:] = np.nan
        for end in (1,7,29,68,n):
            short = {k:q[:end] for k,q in o.items()}
            x,ps,vs = evidence(short,level[:end],signals[:end])
            out = phase(level[:end],short,signals[:end],configs)
            np.testing.assert_allclose(p[:end],ps,atol=1e-12)
            np.testing.assert_array_equal(v[:end],vs)
            for k,(w,_) in configs.items():
                np.testing.assert_allclose(full[k][:end],x[k],atol=1e-12)
                np.testing.assert_allclose(predict(full[k],w)[:end],predict(x[k],w),atol=1e-12)
                np.testing.assert_array_equal(out[k],ref[k][:end])

    def test_no_correction_without_motion_or_outside_map(self):
        n = 80
        level = np.full(n,2.)
        ok = np.ones(n,bool)
        up = np.tile([0.,0.,1.],(n,1))
        flat = np.tile([0.,1.,0.],(n,1))
        for q,p in [(level,up),(level-1,flat)]:
            gate = admissible(q,p,ok,up)
            np.testing.assert_array_equal(apply(q,gate,ok,(.4,2)),q)
        with self.assertRaises(ValueError):
            admissible(level,up,ok,up*2)

    def test_single_use_and_midflight_radio_update(self):
        n = 88
        valid = np.ones(n,bool)
        level = np.zeros(n)
        up = np.tile([0.,0.,1.],(n,1))
        np.testing.assert_array_equal(pending(up,valid,level),np.r_[np.ones(25),np.zeros(n-25)])
        level[15:] = 1.
        np.testing.assert_array_equal(pending(up,valid,level),np.r_[np.ones(15),np.zeros(n-15)])
        up[40:55] = [0.,1.,0.]
        self.assertEqual(pending(up,valid,level)[55],1)
        valid[56] = False
        self.assertEqual(pending(up,valid,level)[56],0)
        up[57:] = [1.,0.,0.]
        self.assertEqual(pending(up,valid,level)[57],-1)

    def test_baseline_bypass(self):
        base = np.array([0.,1.,np.nan,2.])
        for func in (update,restricted,timed):
            for year,pressure in [('2022',True),('2025',False)]:
                out = func(year,pressure,base,None,None,{'motion':None})
                np.testing.assert_array_equal(out['motion'],base)

    def test_temporal_price_and_minimum(self):
        for name in ('phase_lock','timing_replay_lock'):
            for f,h in read(name).items():
                self.assertEqual(checksum(HERE/f),h)
        self.assertEqual(timing_lock(),read('timing_lock'))
        meta = read('timing')
        selected = min(meta['grid'],key=lambda g:(g['objective'],g['wrong'],g['switches'],-g['minimum']))
        self.assertEqual(meta['selected'],selected)
        self.assertEqual(selected['minimum'],16)
        valid = np.ones(80,bool)
        level = np.zeros(80)
        up = np.tile([0.,0.,1.],(80,1))
        n = counts(up,valid,level)
        observed = delayed(level,level+1,n,16)
        np.testing.assert_array_equal(observed,np.r_[np.zeros(15),np.ones(10),np.zeros(55)])
        for i in (1,16,25,26,65):
            np.testing.assert_array_equal(counts(up[:i],valid[:i],level[:i]),n[:i])

    def test_results(self):
        for file in ('validation','phase','timing_validation'):
            data = read(file)
            self.assertEqual((data['records'],data['routes']),(63,25))
            scores = data['scores']
            base = scores['step_align']
            self.assertEqual((base['all']['pass5'],base['all']['floor_count']),(581,675))
            for key,row in scores.items():
                self.assertEqual(row['pressure'],base['pressure'])
                self.assertEqual(row['all']['references'],691)
                self.assertEqual(row['change']['references'],98)
                self.assertEqual(row['absent_change']['references'],32)
                if key.endswith('_fixed'):
                    self.assertEqual(row['all']['xy_count'],base['all']['xy_count'])
                for group in ('all','change','stable','absent_change','absent_stable'):
                    q = row[group]
                    self.assertEqual(q['floor_count'],base[group]['floor_count']+q['recovered']-q['lost'])
                    self.assertEqual(q['pass5'],base[group]['pass5']+q['joint_gain']-q['joint_loss'])
                    self.assertEqual(q['floor_count'],q['pass5']+q['wrong_xy_only'])
                    self.assertEqual(q['references'],q['floor_count']+q['wrong_both']+q['wrong_floor_only'])


if __name__=='__main__':unittest.main()
