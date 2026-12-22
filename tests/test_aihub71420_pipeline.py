"""These tests require no AI Hub data. All input matrices are synthetic."""
import unittest
from pathlib import Path
import tempfile
import zipfile
import json

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from aihub71420 import importer
from aihub71420.model import Signals, predict, train, frozen_position, encode, peak
from aihub71420.split import partition
from aihub71420.run import center_only, select, diagnostics


def fake():
    n = 12*20
    pid = np.arange(n) % 20
    days = np.arange(n) // 20
    return dict(day=days, device=days%3, sig=np.arange(n), pid=pid,
                points=np.array([[p//10,p%10,0] for p in range(20)],float))


class Pipeline(unittest.TestCase):
    def test_chronology_and_duplicates(self):
        d = fake()
        d['sig'][0] = d['sig'][-1]
        tr, va, te, info = partition(d)
        self.assertLess(d['day'][tr].max(), d['day'][va].min())
        self.assertLess(d['day'][va].max(), d['day'][te].min())
        self.assertEqual(info['excluded_duplicate_train'], 1)
        self.assertNotIn(0, tr)
        self.assertIn(239,te)

    def test_unseen_points_and_devices(self):
        d = fake()
        for protocol,field in [('space','pid'),('device','device')]:
            tr, va, te, _ = partition(d,protocol)
            for a,b in [(tr,va),(va,te),(tr,te)]:
                self.assertEqual(len(np.intersect1d(d[field][a],d[field][b])),0)

    def test_missing_measurements(self):
        q = csr_matrix(np.array([[7,0,0],[5,2,9],[9,7,5]],'f4'))
        out = encode(q).toarray()
        np.testing.assert_equal(out[:2],0.)
        self.assertAlmostEqual(float(np.linalg.norm(out[2])),1.,places=5)

    def test_no_zero_cosine_votes(self):
        xy = np.array([[[0,0,0],[0,1,0],[1,1,0]],[[0,0,0],[0,1,0],[1,1,0]]],float)
        z = frozen_position(np.array([[.15,0.,0.],[0.,0.,0.]]),xy)
        np.testing.assert_equal(z[0], [0,0,0])
        self.assertTrue(np.isnan(z[1]).all())

    def test_age_zero_encoding(self):
        from slot_signal.features import events
        from signal_path.survey import encode as old
        sig = dict(source=np.arange(4),time=np.zeros(4),db=np.array([-50,-66,-96,-98.]),
                   age=np.zeros(4))
        event = events(sig,np.array([0.]),np.arange(4))
        d = dict(mag=np.zeros((1,3)),width=4,rss_val=sig['db'].astype('f4'),
                 rss_ix=sig['source'],rss_ptr=[0,4],rtt_val=np.array([]),
                 rtt_ix=[],rtt_ptr=[0,0],rtt_sd=np.array([]))
        data = Signals.read(d)
        np.testing.assert_allclose(encode(data.rssi).toarray(),old(event)[0],atol=1.e-6)

    def test_zone_boundaries(self):
        xy = np.array([[[0,0,0],[1,1,0],[1,2,0]]],float)
        result = peak(np.array([[.7,.5,.4]]),xy)
        self.assertEqual(result[0,0],1)
        self.assertGreater(result[0,1],1)
        np.testing.assert_equal(center_only(xy[0],1),[[1,1.5,0]])
        self.assertEqual(diagnostics(xy[:,0],{'x':xy[:,1]})['x']['within_1m_pct'],0.)

    def test_model_no_hidden_inputs(self):
        d = fake()
        tr,va,te,_ = partition(d)
        rng=np.random.default_rng(1000)
        n=len(d['pid'])
        x=rng.uniform(10,35,(n,8)).astype('f4')
        x[tr,-1]=0
        x[te[0],:-1]=0
        signals=Signals(csr_matrix(x),csr_matrix((n,8),dtype='f4'),np.full(n,44.))
        with threadpool_limits(limits=1):
            model,a=train(signals,d,tr)
            self.assertNotIn(7,a['slots'])
            pred=predict(model,a,signals.take(te))
            self.assertTrue(np.isnan(pred['fusion'][0]).all())
            # Batch order and the other samples must not affect individual predictions.
            order=rng.permutation(len(te))
            pred2=predict(model,a,signals.take(te[order]))
            for name in pred:
                np.testing.assert_allclose(pred[name][order],pred2[name],atol=1.e-6,
                                           equal_nan=True)
            d['pid'][te] = 0
            pred3=predict(model,a,signals.take(te))
            np.testing.assert_equal(pred3['fusion'],pred['fusion'])

    def test_station_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'tiny.zip'
            with zipfile.ZipFile(path,'w') as z:
                for code in ['A201','AF01','D101','D801','D802','D901']:
                    z.writestr(code+'_00_01_train.json',json.dumps({'USC_CD':code}))
            for name,n in [('gangnam',2),('ddp',1)]:
                points=list(importer.entries([path],name))
                self.assertEqual(len(points),n)

    def test_select_ties(self):
        summary = {'models':{k:{'5m':{'hits':9},'3m':{'hits':v}}
                             for k,v in [('local',5),('sharp',7),('fusion',6)]}}
        self.assertEqual(select(summary),'sharp')


if __name__=='__main__':
    unittest.main()
