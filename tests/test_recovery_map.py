"""No observations beyond numeric mock streams and anonymous audit documents."""
import json
import unittest
import numpy as np
from recovery_map import replay,align,controller,study,coast,response,ablation


def sample(n=120):
    t = np.arange(1,n+1)*.5
    radio = t[::4]
    w = dict(t=t,v=np.full(n,.45+.1j),mag=np.c_[40.+np.sin(t),-.5*t,15.+t*.1],valid=t>0.,
             source=np.arange(len(radio))%4,time=radio,kind=np.zeros(len(radio),int),
             age=radio*0.,db=-50.+np.cos(radio))
    b = np.c_[.9*t,.2*t,np.zeros(n)]
    return w,b


def training():
    w,b = sample()
    w['z'] = np.array([0j,15.+4j,25.+4j,35.+6j,50.+10j])
    w['mark'] = np.c_[np.arange(0,61,15),np.zeros((5,3))]
    w['f'] = np.zeros(len(b))
    return w


class TestRecoveryMap(unittest.TestCase):
    def test_anchors(self):
        w = training()
        w['mark'][2:,3] = 1.
        w['f'][59:] = 1.
        z,f = align.locations(w)
        self.assertTrue(np.isnan(f[30:59]).all())
        np.testing.assert_array_equal(z[29::30],w['z'][1:])
        np.testing.assert_array_equal(f[29::30],w['mark'][1:,3])

    def test_support_and_shift(self):
        q = np.array([.5j,1.+.5j,22.+4j])
        p,r = align.consensus(q,np.zeros(3))
        self.assertGreater(r,0.)
        self.assertAlmostEqual(p,.5+.5j)
        x,y = align.consensus(q*1j+5.,np.zeros(3))
        self.assertAlmostEqual(x,1j*p+5.)
        self.assertAlmostEqual(y,r)
        self.assertEqual(align.consensus(q[:1],np.zeros(1))[1],0.)
        self.assertEqual(align.consensus(np.array([],complex),np.zeros(0))[1],0.)

    def test_no_duplicate_votes(self):
        w,b = sample()
        bank = align.train([training()])
        self.assertEqual(len(bank['cuts']),2)
        self.assertEqual(np.count_nonzero(bank['back']==0),2)
        _,s = align.match(w,b,bank)
        np.testing.assert_array_equal(s,np.zeros(len(s)))

    def test_no_future(self):
        w,b = sample()
        old = training()
        other = training()
        other['z'] += .4
        bank = align.train([old,other])
        p,r = align.match(w,b,bank)
        cutoff = 69
        a = align.local.inputs(w,cutoff)
        short,part = align.match(a,b[:cutoff],bank)
        np.testing.assert_allclose(p[:len(short)],short,equal_nan=True)
        np.testing.assert_allclose(r[:len(short)],part)
        w['mag'][cutoff:,1] += 10.
        w['db'][w['time']>w['t'][cutoff-1]] -= 20.
        w['v'][cutoff:] *= -1.
        near,future = align.match(w,b,bank)
        np.testing.assert_allclose(p[:len(short)],near[:len(short)],equal_nan=True)
        np.testing.assert_allclose(r[:len(short)],future[:len(short)])
        with self.assertRaises(ValueError):
            align.match(old,b,bank)

    def test_screen_constraints(self):
        w,b = sample()
        b[35] = np.nan
        b[65:,2] = 1.
        p = b[::2,0]+1j*b[::2,1]+18.
        trust = np.ones(len(p))
        out = controller.predict(b,w['v'],b,p,trust)
        early = controller.predict(b[:63],w['v'][:63],b[:63],p[:32],trust[:32])
        for k,q in out.items():
            replay.old.validate_display(b,q)
            np.testing.assert_array_equal(q[:63],early[k])
        np.testing.assert_allclose(out['paired'],b,atol=1.e-8,equal_nan=True)
        self.assertGreater(out['remote'][30,0]-b[30,0],5.)
        self.assertGreater(out['consistent'][30,0]-b[30,0],5.)

    def test_fixed_levels_and_long_error_counts(self):
        a = np.array([[13.,1,0],[12.,1,1],[19.,1,0],[4.,1,1],[11.,0,1],[np.inf,0,0]])
        b = a.copy()
        b[:4,0] = [3.,7.,11.,13.]
        r = study.compare(a,b)
        self.assertEqual([r[k] for k in ('old_far','recovered','reduced','stayed','introduced','over10')],
                         [3,1,1,1,1,2])
        self.assertEqual(r['gain5'],1)
        self.assertEqual(r['loss5'],1)
        b[0,1] = 0
        with self.assertRaises(AssertionError):
            study.compare(a,b)

    def test_saved_sources(self):
        d = json.loads(replay.FREEZE.read_text('utf8'))
        replay.verify(d)
        d['source']['align.py'] = ''
        with self.assertRaises(ValueError):
            replay.verify(d)
        results = json.loads(study.OUTPUT.read_text('utf8'))
        study.verify(results)
        results['groups']['all']['consistent']['recovered'] += 1
        with self.assertRaises(ValueError):
            study.verify(results)

    def test_coast_gaps_levels_and_motion(self):
        w,b = sample()
        for arr in coast.predict(b,w['v']).values():
            np.testing.assert_allclose(arr,b,atol=1.e-9)
        b[24:56,:2] = b[23,:2]
        b[56] = np.nan
        b[57:,:2] = b[23,:2]
        b[70:,2] = 1.
        short = coast.predict(b[:63],w['v'][:63])
        full = coast.predict(b,w['v'])
        for k,arr in full.items():
            replay.old.validate_display(b,arr)
            np.testing.assert_allclose(arr[:63],short[k],atol=1.e-9,equal_nan=True)
            self.assertTrue(np.isnan(arr[56]).all())
            self.assertEqual(arr[70,2],1.)
        self.assertGreater(full['stalled'][52,0]-b[52,0],1.)

    def test_coast_accounting(self):
        doc = json.loads(coast.OUTPUT.read_text('utf8'))
        coast.verify(doc)
        doc['groups']['all']['stalled']['loss5'] += 1
        with self.assertRaises(ValueError):
            coast.verify(doc)

    def test_response_time_and_direction(self):
        w,b = sample()
        w['age'] = np.linspace(0.,3.,len(w['age']))
        x = response.features(w)
        prefix = align.local.inputs(w,57)
        np.testing.assert_array_equal(x[:57],response.features(prefix))
        w['v'] *= 1j
        np.testing.assert_allclose(response.features(w),1j*x)
        w['t'][20] += .01
        with self.assertRaises(ValueError):
            response.features(w)

    def test_response_displacement(self):
        w = training()
        w['mark'][2:,3] = 2.
        x,y,c = response.samples([w])
        self.assertEqual(c['same'],3)
        np.testing.assert_array_equal(y,np.diff(w['z'])[[0,2,3]])
        np.testing.assert_allclose(x[:,0],30*w['v'][0])
        a = response.solve(x,x[:,0],np.ones(len(x)))
        np.testing.assert_array_equal(a,np.eye(len(a))[0])
        with self.assertRaises(ValueError):
            response.predict(sample()[1],w,{})

    def test_response_replay(self):
        doc = json.loads(response.OUTPUT.read_text('utf8'))
        response.verify(doc)
        p = json.loads(response.WEIGHTS.read_text('utf8'))
        w,b = sample()
        _,paths = response.predict(b,w,p['coefficients'])
        np.testing.assert_allclose(paths['light'],b)
        self.assertEqual(set(paths),set(response.SIZES)|{'light'})
        doc['groups']['all']['light']['pass5'] += 1
        with self.assertRaises(ValueError):
            response.verify(doc)

    def test_age_ablation(self):
        doc = json.loads(ablation.OUTPUT.read_text('utf8'))
        ablation.verify(doc)
        w,_ = sample()
        a = ablation.predict(w,doc['coefficients'])
        w['age'][:] = 1.
        b = ablation.predict(w,doc['coefficients'])
        for k in ('imu','mag','fresh'):
            np.testing.assert_array_equal(a[k],b[k])
        self.assertGreater(np.max(abs(a['adaptive']-b['adaptive'])),1.e-6)
