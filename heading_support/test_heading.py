"""Offline regression. Synthetic tracks and public aggregate totals only."""
import json
from pathlib import Path
import unittest
import numpy as np
from .model import evidence,adjust,basis
from .guard import project
from .stream import Calibrator


HERE = Path(__file__).resolve().parent


def read(path):return json.loads(path.read_text('utf8'))


def scenario(n=80):
    v = np.ones(n,dtype=complex)*.6
    z = np.cumsum(v)*1.12*np.exp(.30j)
    level = np.ones(n)
    pts = np.c_[z.real,z.imag,level]
    return pts,np.eye(n),level,v,np.zeros(n,bool)


class Calibration(unittest.TestCase):
    def test_positive_signs(self):
        d = scenario()
        x = evidence(*d)
        np.testing.assert_array_equal(x[:8],0.)
        self.assertTrue(np.all(x[-1]>0.))
        result = adjust(d[3],x,np.ones(16))
        self.assertGreater(np.angle(result['yaw'][-1]),0.)
        self.assertGreater(abs(result['stride'][-1]),abs(d[3][-1]))
        np.testing.assert_allclose(abs(result['yaw']),.6)
        np.testing.assert_allclose(np.angle(result['stride']),0.)
        self.assertLessEqual(abs(result['joint'][-1]),.6*1.2+1.e-10)
        self.assertLessEqual(np.angle(result['joint'][-1]),np.pi/9+1.e-10)
        np.testing.assert_allclose(basis(d[3],x).shape,(len(d[3]),16))

    def test_no_observations(self):
        pts,p,level,v,blocked = scenario()
        p[:]=0.
        x = evidence(pts,p,level,v,blocked)
        self.assertTrue((x==0.).all())
        for z in adjust(v,x,np.ones(16)).values():np.testing.assert_array_equal(z,v)

    def test_reject_spurious_displacements(self):
        for scale in (1j,-1.,10.):
            points,p,level,v,blocked = scenario()
            z = (points[:,0]+1j*points[:,1])*scale
            points[:,0],points[:,1]=z.real,z.imag
            np.testing.assert_array_equal(evidence(points,p,level,v,blocked),0.)

    def test_rotation_and_translation(self):
        pts,p,level,v,blocked = scenario()
        original = evidence(pts,p,level,v,blocked)
        turn = np.exp(1.7j)
        other = (pts[:,0]+1j*pts[:,1])*turn+37.-51.j
        rotated = np.c_[other.real,other.imag,level]
        x = evidence(rotated,p,level,v*turn,blocked)
        np.testing.assert_allclose(x,original,atol=1.e-10)

    def test_past_only(self):
        pts,p,level,v,blocked = scenario()
        original = evidence(pts,p,level,v,blocked)
        for i in (1,8,17,37,73):
            before = evidence(pts,p[:i],level[:i],v[:i],blocked[:i])
            np.testing.assert_allclose(original[:i],before)

    def test_reset(self):
        pts,p,level,v,blocked = scenario()
        level[28:]=2.
        pts[:,2]=level
        blocked[51]=True
        level[67]=np.nan
        x = evidence(pts,p,level,v,blocked)
        for k in (28,52,68):
            np.testing.assert_allclose(x[k:k+8],0.,atol=1.e-12)
            self.assertGreater(abs(x[k+8,0,0]),.05)

    def test_sanity_checks(self):
        d = scenario()
        x = evidence(*d)
        with self.assertRaises(ValueError):adjust(d[3],x,np.zeros(15))
        d[1][0,0]=np.nan
        with self.assertRaises(ValueError):evidence(*d)

    def test_stream_resets_and_prefixes(self):
        pts,p,level,v,blocked = scenario(210)
        level[77:]=2.
        pts[:,2]=level
        blocked[91]=True
        level[175]=np.nan
        beta=np.asarray(read(HERE/'training.json')['beta'])
        model=Calibrator(pts,beta)
        batch=adjust(v,evidence(pts,p,level,v,blocked),beta)
        for i in range(len(v)):
            output=model.step(i*.5,level[i],v[i],blocked[i],p[i])
            for key in batch:self.assertAlmostEqual(output[key],batch[key][i],places=9)
        with self.assertRaises(ValueError):model.step(111.,1.,v[0],False,p[0])
        self.assertLessEqual(len(model.chords),49)
        self.assertLessEqual(len(model.residuals),24)


class HeadingGuard(unittest.TestCase):
    def test_perpendicular_jump_and_age(self):
        pts,p,level,v,blocked = scenario()
        z = np.cumsum(v)
        z[8:]+=15.j
        q = np.zeros(len(v))
        q[:8]=.5
        radio = np.zeros(len(v),bool)
        radio[20]=True
        bounded = project(z,q,v,level,blocked,radio)
        self.assertLess(bounded[15].imag,3.)
        np.testing.assert_allclose(z.real,bounded.real)
        self.assertEqual(bounded[20],z[20])
        np.testing.assert_allclose(bounded[32:],z[32:])
        blocked[9]=True
        np.testing.assert_allclose(project(z,q,v,level,blocked,radio),z)

    def test_no_anchor(self):
        pts,p,level,v,blocked = scenario()
        z = np.cumsum(v)
        z[9:]+=15.j
        np.testing.assert_allclose(project(z,np.zeros(len(v)),v,level,blocked,blocked),z)


class Aggregates(unittest.TestCase):
    def test_development_and_stream_totals(self):
        d = read(HERE/'validation.json')
        online = read(HERE/'sample.json')
        for mode,n5,n3,changed,segments in (
                ('full',618,533,83,327),('sparse',558,496,75,312),('none',535,477,73,310)):
            y=d[mode]['scores']['all']['yaw']
            self.assertEqual((y['pass5'],y['pass3'],y['changes_joint']),(n5,n3,changed))
            self.assertEqual((y['gain'],y['loss']),(0,0))
            self.assertEqual(d[mode]['chords']['yaw']['within_5m'],segments)
            self.assertEqual(online[mode]['ticks'],2400)
            self.assertLessEqual(online[mode]['maximum_m'],1.e-5)

    def test_frozen_training(self):
        d = read(HERE/'training.json')
        self.assertEqual((d['records'],d['routes'],sum(d['segments'].values())),(311,79,2340))
        self.assertEqual(len(d['beta']),16)
        self.assertTrue(np.isfinite(d['beta']).all())
        self.assertEqual(d['development_on_train']['joint']['within_5m'],1707)

    def test_reference_scores(self):
        d = read(HERE/'validation.json')
        old = read(HERE.parent/'gap_control'/'online.json')
        self.assertEqual(set(d),{'full','sparse','none'})
        for mode,row in d.items():
            for year,table in row['scores'].items():
                ref = old[mode]['scores'][year]['selective']
                for k in ('pass5','pass3','p90_m','wrong_xy_only','floor_count'):
                    self.assertEqual(table['prior'][k],ref[k])
                for name,s in table.items():
                    self.assertEqual(s['floor_count'],ref['floor_count'])
                    self.assertEqual(s['pass5'],ref['pass5']+s['gain']-s['loss'])
                    self.assertEqual(s['jumps_over_3m'],0)
            self.assertEqual(row['scores']['all']['prior']['references'],691)
            self.assertEqual(row['target_edits']['joint'],0)
            self.assertEqual(len({r['n'] for r in row['chords'].values()}),1)


if __name__=='__main__':unittest.main()
