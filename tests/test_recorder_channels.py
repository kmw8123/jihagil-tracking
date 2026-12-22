"""Synthetic sensor isolation, chronology, branch and denominator checks."""
import unittest
from unittest.mock import patch
import numpy as np
from recorder_channels import replay,evaluate


def data():
    t=np.arange(-2.,8.01,.02)
    return dict(ACCE=np.c_[t,0*t,0*t,9.80665+np.sin(12*t)],
        GYRO=np.c_[t,0*t,0*t,.2*np.cos(t)],
        PRES=np.c_[t,1000.+0*t],GNSS=np.array([[1.,0.,0.,8.],[2.,0.,0.,35.]]),
        AHRS=np.c_[t,0*t,0*t,np.sin(t/4.)])


def chart():
    return dict(levels=np.array([0.,1.]),height=4.,origin=np.zeros(2),
                xyz=np.array([[0.,0.,0.],[0.,20.,0.],[0.,20.,4.],[0.,30.,4.]]))


class Scope(unittest.TestCase):
    def test_roster(self):
        self.assertEqual(sum(replay.N.values()),63)
        for year,n in replay.N.items():
            self.assertEqual(replay.source(year,n-1).parent.name,'validation')
            for invalid in (-1,n,True,'0'):
                self.assertRaises(ValueError,replay.source,year,invalid)
        self.assertRaises(ValueError,replay.source,'2017',0)

    def test_block_unexpected_inputs(self):
        for bad in ('WIFI','MAGN','BLE4','POSI','base','prior','goal','screen'):
            self.assertRaises(ValueError,replay.sensors,dict(data(),**{bad:np.zeros((40,4))}),True,True)

    def test_channel_combinations(self):
        for gps,rot in replay.MODES.values():
            raw,a=replay.sensors(data(),gps,rot)
            self.assertEqual(set(raw),{'ACCE','GYRO','PRES','GNSS'})
            self.assertEqual(len(raw['GNSS'])>0,gps)
            self.assertEqual(len(a)>0,rot)

    def test_block_future_labels(self):
        raw,a=replay.sensors(data(),True,True)
        self.assertRaises(ValueError,replay.trace,'2018',np.zeros((2,4)),raw,a)

    def test_impossible_recovery(self):
        raw,a=replay.sensors(data(),False,False)
        self.assertEqual(raw['GNSS'].shape,(0,4))
        self.assertEqual(a.shape,(0,4))
        raw['PRES']=np.empty((0,2))
        with patch.object(replay,'geo',return_value=(chart(),{})),patch.object(replay,'atlas',return_value=None):
            o,d,p,s=replay.trace('2022',np.zeros(4),raw,a)
        self.assertTrue(np.isnan(o['p']).all())
        self.assertTrue(np.isnan(d['gps']).all())
        self.assertFalse(d['az'].any())
        self.assertTrue(np.isfinite(s).all())
        np.testing.assert_array_equal(s[:,2],p[:,2])

    def test_all_four_replay_and_prefix(self):
        with patch.object(replay,'geo',return_value=(chart(),{})),patch.object(replay,'atlas',return_value=None):
            t,v,c=replay.run('2020',np.zeros(4),data(),True)
        self.assertEqual(c['checks'],4)
        self.assertEqual(c['gps_ticks'],2)
        self.assertEqual(c['pressure'],1)
        self.assertGreater(c['ahrs_ticks'],0)
        for mode in replay.MODES:
            self.assertEqual(v[mode].shape,(len(t),3))
            np.testing.assert_array_equal(v[mode][:,2],v['default'][:,2])
            self.assertLessEqual(np.linalg.norm(np.diff(v[mode][:,:2],axis=0),axis=1).max(),1.5+1.e-8)

    def test_hidden_callbacks_cannot_change_outputs(self):
        a=data()
        b=data()
        b['GNSS'][:,1:3]=8.
        b['AHRS'][:,1:]=.5
        with patch.object(replay,'geo',return_value=(chart(),{})),patch.object(replay,'atlas',return_value=None):
            x,y=(replay.trace('2020',np.zeros(4),*replay.sensors(r,False,False)) for r in (a,b))
        for i in (2,3):
            np.testing.assert_array_equal(x[i],y[i])


class Scoring(unittest.TestCase):
    def test_line_endings_and_binary_artifacts(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from magnetic_visits.verify import digest
        with TemporaryDirectory() as folder:
            for ext in ('.py','.json','.md','.npz'):
                a=Path(folder)/('a'+ext)
                b=Path(folder)/('b'+ext)
                a.write_bytes(b'row1\r\nrow2\r\n')
                b.write_bytes(b'row1\nrow2\n')
                self.assertEqual(replay.content_hash(a),digest(a))
                self.assertEqual(replay.content_hash(a)==replay.content_hash(b),ext!='.npz')
                b.write_bytes(b'row1\nrow3\n')
                self.assertNotEqual(replay.content_hash(a),replay.content_hash(b))

    def test_failures_remain(self):
        clock=np.array([.5,1.,1.5,2.])
        trail=np.array([[3.,4.,0.],[0.,0.,1.],[np.nan,np.nan,np.nan],[0.,0.,0.]])
        y=np.zeros((5,4))
        y[1:,0]=[.5,1.,1.5,3.]
        result=evaluate.tables(evaluate.evaluate(clock,trail,y,np.zeros(2)))
        self.assertEqual((result['references'],result['pass5'],result['missing']),(4,1,2))
        self.assertEqual((result['wrong_floor_only'],result['pass3']),(1,0))

    def test_paired_improvement(self):
        a=np.array([[5.,1.,0.],[7.,1.,0.],[4.,0.,1.]])
        b=np.array([[6.,1.,0.],[3.,1.,0.],[4.,1.,1.]])
        m=evaluate.paired(a,b,np.array([0,1,1]))['5']
        self.assertEqual((m['gain'],m['loss']),(2,1))
        self.assertEqual((m['better_routes'],m['worse_routes']),(1,1))
