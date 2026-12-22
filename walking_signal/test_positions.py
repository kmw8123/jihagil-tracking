"""Offline invariants for training-only targets, display physics and portable inference."""
import json
import unittest
import numpy as np
from motion_bank.test_bank import fixture
from motion_bank.model import candidates,NAMES
from signal_match.tree import infer
from .fit import HERE,CONFIG,YEARS,load,file,signature,checksum,causal,bins,targets
from .local import local
from .validate import lock,predfile
from .join import signature as join_lock
from .online_check import lock as online_lock
from .view import lock as screen_lock
from .stream import Grid,Walker
from .screen import Screen


def read(key):
    return json.loads((HERE/(key+'.json')).read_text('utf8'))


class Walking(unittest.TestCase):
    def test_hashes(self):
        for f,k in [(signature,'train_lock'),(lock,'validation_lock'),(join_lock,'join_lock'),
                    (online_lock,'online_check'),(screen_lock,'view_lock')]:
            expected=read(k)
            if k=='online_check':expected=expected['hashes']
            self.assertEqual(f(),expected)
        report=read('training')
        for yr in YEARS:
            for key in CONFIG:
                self.assertEqual(checksum(file(yr,key)),report[yr][key]['hash'])

    def test_partition(self):
        with self.assertRaises(ValueError):predfile(('2025','test',0))
        with self.assertRaises(ValueError):predfile(('2017','validation',0))
        with self.assertRaises(ValueError):file('2018','other')

    def test_no_future(self):
        d,pts,p,idx=fixture()
        z=local(d,pts,p)
        np.testing.assert_allclose(candidates(d,pts,p,idx)[0][:,NAMES.index('local')],z)
        v=causal(p,d['v'],'field')
        for n in (3,59,66,107):
            a=dict(prior=d['prior'][:n],v=d['v'][:n])
            np.testing.assert_array_equal(local(a,pts,p[:n]),z[:n])
            np.testing.assert_array_equal(causal(p[:n],a['v'],'field'),v[:n])

    def test_weak_locations(self):
        t=np.arange(1,83)*.5
        d=dict(t=t,origin=np.zeros(2),v=np.full(len(t),.5j),
               prior=np.zeros((len(t),3)))
        y=np.array([[0.,0.,0.,0.],[40.,40./111320,0.,0.]])
        d['prior'][10:14,2]=1
        z,keep,w,dt=targets(d,y)
        self.assertTrue(keep[2])
        self.assertFalse(keep[10] or keep[14] or keep[28] or keep[-1])
        self.assertTrue(keep[60])
        np.testing.assert_allclose(z[:,1],t)
        self.assertGreater(w[0],w[3])
        self.assertLessEqual(dt[keep].max(),10.)

    def test_cells(self):
        pts=np.array([[1.,0.,1.],[2.,0.,1.],[1.,0.,2.]])
        cells,y=bins(pts,np.array([2.,1.,1.]))
        self.assertEqual(y[0],y[1])
        self.assertNotEqual(y[1],y[2])
        self.assertAlmostEqual(cells[y[0],0],4./3)

    def test_sparse_inference(self):
        r=np.random.default_rng(1801)
        for yr in YEARS:
            for key in CONFIG:
                w=load(file(yr,key))
                grid=Grid((w,np.zeros((w['shape'][1],3))))
                x=r.normal(size=(4,len(w['keep'])))
                p=infer(w,x[:,w['keep']])
                np.testing.assert_allclose([grid.probability(row,True) for row in x],p,atol=1.e-12)
                self.assertFalse(grid.probability(x[0],False).any())

    def test_missing_survey(self):
        w=load(file('2018','combined'))
        grid=np.full((w['shape'][1],3),72.)
        grid[:,2]=0.
        walker=Walker(t0=0.,ref=0j,model=(w,grid))
        x=np.zeros(len(w['keep'])-12)
        for i in range(1,16):
            state=np.array([i*.25,0.,0.])
            out=walker.step(i*.5,state,.25+0j,x,True,registered=False)
            for v in out.values():np.testing.assert_allclose(v,state)
        with self.assertRaises(ValueError):walker.step(10.,state,0j,x,True)

    def test_display(self):
        viewer=Screen(0.,0j)
        for i,v in enumerate([1.,1j,-1j,-1.],1):
            target=viewer.pos+v
            viewer.step(i*.5,v,[target.real,target.imag,0.])
            self.assertAlmostEqual(target,viewer.pos)
        self.assertTrue(np.isnan(viewer.step(2.5,0j,[np.nan]*3)).all())
        pos=viewer.step(3.,0j,[100.,0.,-1.])
        np.testing.assert_array_equal(pos,[1.5,0.,-1.])
        with self.assertRaises(ValueError):viewer.step(3.,0j,pos)

    def test_route_metrics(self):
        for k in ('join_field','join_combined','view'):
            r=read(k)
            for n,score in r['scores']['all'].items():
                routes=r['routes'][n]
                self.assertEqual(sum(routes[x] for x in ('improved','lost','unchanged')),25)
                self.assertEqual(score['references'],691)
                self.assertEqual(score['pass5']-score['gain']+score['loss'],
                                 r['scores']['all']['prior']['pass5'])
                self.assertEqual(score['jumps_over_3m'],0)
                self.assertEqual(score['pass5'],score['floor_count']-score['wrong_xy_only'])
        report=read('online_check')['sites']
        for y,c in report.items():
            self.assertEqual(c['ticks'],read('view')['stream'][y]['ticks'])
            for q in c['variants'].values():self.assertLess(q['max_abs'],1e-5)

    def test_split_legacy_correction(self):
        from .factor import lock
        self.assertEqual(lock(),read('factor_lock'))
        stats=read('factor')['scores']
        for group,m in stats.items():
            self.assertEqual(m['legacy'],read('view')['scores'][group]['learned_view'])
            self.assertEqual(m['floor_output']['floor_count'],m['legacy']['floor_count'])
            self.assertEqual(m['floor_input']['floor_count'],m['legacy']['floor_count'])
            self.assertEqual(m['floor_output']['xy_count'],m['no_legacy']['xy_count'])
            if group in ('2018','2019','2020','2025'):
                self.assertEqual(m['legacy'],m['no_legacy'])

    def test_replay_all_sessions(self):
        from .realtime import lock
        self.assertEqual(lock(),read('live_lock'))
        report=read('realtime')
        factor=read('factor')['scores']
        self.assertEqual(report['all']['ticks'],sum(report[y]['ticks'] for y in YEARS))
        self.assertEqual(report['all']['ticks'],read('radio')['counts']['full']['ticks'])
        self.assertEqual(report['all']['records'],63)
        for group,data in report.items():
            self.assertLess(data['max_abs_delta'],1e-5)
            for key in ('pass5','pass3','floor_count','median_m','p90_m','jumps_over_3m'):
                self.assertEqual(data[key],factor[group]['floor_input'][key])

    def test_separate_floor_correction(self):
        from .navigator import Navigator
        w=load(file('2022','combined'))
        points=np.zeros((w['shape'][1],3))
        live=Navigator(t0=0.,ref=0j,model=(w,points))
        x=np.zeros(len(w['keep'])-12)
        with self.assertRaises(ValueError):live.step(.5,[0,0,0],1.,.2j,x,False)
        for i in range(1,72):
            v=.2j if i<24 else -.2j
            f=1. if i<24 else 0.
            r=live.step(.5*i,[0.,min(i,46-i)*.2],f,v,x,False)
            self.assertEqual(r[2],f)
            if i>1:self.assertLessEqual(np.linalg.norm(r[:2]-last[:2]),1.5000001)
            last=r
        self.assertEqual(len(live.track.rows),61)

    def test_residual_classes(self):
        from .residual import lock
        r=read('residual')
        self.assertEqual(lock(),r['hashes'])
        for venue,slices in r['stats'].items():
            for row in slices.values():
                self.assertEqual(row['marks'],row['hit']+row['wrong_xy_only']+row['wrong_floor'])
                self.assertEqual(row['wrong_xy_only'],row['just_over_5_to_7']+row['over_7_to_15']+row['over_15'])
                self.assertEqual(row['same_level_raw_hit'],row['hit']+row['could_gain_before_cap']-row['could_lose_before_cap'])
            for a,b in [('seen','new_pair'),('stable','change'),('previous_hit','previous_miss')]:
                for k,v in slices['all'].items():self.assertEqual(slices[a][k]+slices[b][k],v)
