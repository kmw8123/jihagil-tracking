"""Synthetic input and saved statistics only."""
import json
import unittest
import numpy as np
from floor_response import evidence,fit,controller,replay,study


class Radio:
    classes_ = np.array([0,1])

    def predict_proba(self,x):
        return np.tile([.25,.75],(len(x),1))


def scene():
    t = np.arange(1,41)*.5
    a = np.arange(401)/20.
    z = a*0.
    raw = dict(ACCE=np.c_[a,z,z,z+9.81],GYRO=np.c_[a,z,z,z+.01],
               PRES=np.c_[a,1000.*np.exp(-a/84345.)])
    obs = dict(t=t,time=np.repeat(t[::4],3),age=np.zeros(30),db=np.full(30,-65.),
               kind=np.zeros(30),source=np.tile([0,1,2],10),valid=np.ones(len(t),bool),
               mag=np.c_[41.+t,-10.+t,23.-t])
    keys = np.arange(3)
    net = dict(keys=keys,levels=np.arange(2),matrix=np.array([[.99,.01],[.01,.99]]),classifier=Radio())
    signals = (*evidence.patterns(obs,keys,np.arange(6)),np.arange(6)%2,np.array([0,0,1,1,0,0],bool))
    return obs,raw,dict(net=net,profile=(net['levels'],np.array([0.,4.]),1),
                        links=[(0,1,0j,1j),(1,0,1j,0j)],signals=signals)


class TestResponse(unittest.TestCase):
    def test_future_content_and_scope(self):
        obs,raw,book = scene()
        x,live = evidence.features(obs,raw,0,book)
        early = evidence.restrict(obs,raw,20)
        first,online = evidence.features(*early,0,book)
        self.assertEqual(x.shape,(40,2,106))
        np.testing.assert_array_equal(online,live[:20])
        np.testing.assert_allclose(first,x[:20],atol=2.e-6)
        obs['mag'][20:] = 0.
        obs['db'][obs['time']>10.] = -90.
        raw['PRES'][201:,1] += 3.
        raw['GYRO'][201:,1] += 2.
        later,_ = evidence.features(obs,raw,0,book)
        np.testing.assert_array_equal(x[:20],later[:20])
        self.assertFalse(np.array_equal(x,later))
        with self.assertRaises(ValueError):
            evidence.features(dict(obs,mark=1),raw,0,book)
        with self.assertRaises(ValueError):
            evidence.restrict(obs,dict(raw,POSI=1),12)

    def test_absent_pres_and_gaps(self):
        obs,raw,book = scene()
        raw.update(PRES=np.empty((0,2)),GYRO=np.empty((0,4)))
        x,live = evidence.features(obs,raw,0,book)
        np.testing.assert_array_equal(x[:,:,16],0.)
        self.assertTrue(np.isfinite(x).all())
        b = np.zeros((len(live),3))
        b[19] = np.nan
        weights = dict(arrival=fit.load(),online=fit.previous.load()['online'])
        views,_,_ = controller.run(b,0,book,x,live,weights)
        for v in views.values():
            np.testing.assert_array_equal(v[:,:2],b[:,:2])
            np.testing.assert_array_equal(np.isfinite(v),np.isfinite(b))

    def test_confirmation_and_pressure(self):
        b = np.zeros((12,3))
        response = np.array([0,0,1,0,1,1,1,0,0,0,0,0])
        b[:,2] = response
        q = np.c_[1.-response,response]
        x = np.zeros((len(b),2,106))
        levels = np.arange(2)
        links = [(0,1,0j,1j),(1,0,1j,0j)]
        p = controller.proposals(b,0,levels,q,q,x,np.zeros(len(b),bool))
        actual = controller.control(b,0,levels,p,links)
        np.testing.assert_array_equal(actual,[0,0,0,0,0,1,1,1,1,1,0,0])
        # Known connection shortens dwell compared with an unobserved pair.
        no_link = controller.control(b,0,levels,p,[])
        self.assertFalse(no_link.any())
        p['keep'][:] = True
        p['near'][:] = response
        p['pressure'][:] = True
        p['error'][:] = 3.*(1.-q)
        p['slope'][:] = 2.*response-1.
        fast = controller.control(b,0,levels,p,[],True)
        np.testing.assert_array_equal(fast,response)

    def test_training_times_and_weights(self):
        x = np.arange(6*3*5).reshape(6,3,5)
        y = np.zeros((3,4))
        y[:,0] = [0.,.9,2.2]
        y[-1,3] = 1.
        a,b,c = fit.rows(x,np.arange(3),np.arange(1,7)/2.,y)
        np.testing.assert_array_equal(a,x[[0,3]].reshape(-1,5))
        np.testing.assert_array_equal(c[b],[1.,4.])
        self.assertEqual(c[b].sum(),c[~b].sum())
        self.assertEqual(len(fit.load()['trees']),64)

    def test_saved(self):
        doc = json.loads(study.OUTPUT.read_text('utf8'))
        study.verify(doc)
        doc['groups']['all']['response']['floor']['loss'] += 1
        with self.assertRaises(ValueError):
            study.verify(doc)
        f = json.loads(replay.FREEZE.read_text('utf8'))
        replay.verify(f)
        f['source']['controller.py'] = ''
        with self.assertRaises(ValueError):
            replay.verify(f)

    def test_missing_xy_remains_unscored(self):
        b = np.zeros((5,3))
        b[2] = np.nan
        x = np.zeros((len(b),2,106))
        scores = np.tile([.01,.98],(len(b),1))
        live = np.ones(len(b),bool)
        signals = controller.proposals(b,0,np.arange(2),scores,scores,x,live)
        self.assertEqual(signals['auxiliary'][2],1.)
        result = controller.control(b,0,np.arange(2),signals,[])
        self.assertTrue(np.isnan(result[2]))
        live[2] = False
        signals = controller.proposals(b,0,np.arange(2),scores,scores,x,live)
        self.assertTrue(np.isnan(signals['auxiliary'][2]))

    def test_tradeoffs(self):
        doc = json.loads(study.OUTPUT.read_text('utf8'))
        g = doc['groups']
        v = doc['activity']
        self.assertEqual([v[k]['returns10'] for k in controller.ARMS],[53,58,47,13,3])
        self.assertEqual([g['first'][k]['floor']['new'] for k in controller.ARMS],[28,34,32,32,30])
        r = g['all']['response']
        floor = r['floor']['new']
        joint = r['joint5']['new']
        xy = doc['upper']['all']['xy5']
        self.assertEqual((floor-joint,xy-joint,r['n']-r['missing']-floor-xy+joint),(85,11,1))
        self.assertEqual(doc['auxiliary'],dict(available=2,correct=2,missing=2))
