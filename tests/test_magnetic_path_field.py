"""Synthetic-only tests of spatial profiles, surveyed references and online queries."""
import unittest
import numpy as np
from magnetic_path import field


def walk(x, *, origin=0j, level=-2):
    """An invented corridor, with a sensor reading and a known step at each tick."""
    x = np.asarray(x, float)
    t = .5*np.arange(1, len(x)+1)
    z = origin + x.astype(complex)
    mag = np.column_stack([20+x*.6, 15+np.sin(.4*x)*4, 40+np.cos(.17*x)*3])
    # The two synthetic survey marks are used exclusively by field.routes.
    marks = np.zeros((2,4))
    marks[1,0] = t[-1]
    marks[:,3] = level
    return dict(t=t, v=np.diff(z, prepend=z[0]), f=np.full(len(x),float(level)),
                mag=mag, valid=np.ones(len(x),bool), mark=marks, z=z[[0,-1]])


def query(w):
    return field.profile(*(w[k] for k in ('t','v','f','mag','valid')))


def atlas_of(x, **kwargs):
    return field.Atlas([field.routes(walk(x,**kwargs))])


class Profile(unittest.TestCase):
    def test_short_and_piecewise_speed(self):
        # Only 5 m of initial evidence. One more metre unlocks the 6 m profile.
        x = np.array([0.,.5,1.,2.5,3.,4.,5.,6.,7.5,9.,10.,12.])
        w = walk(x)
        r = query(w)
        np.testing.assert_array_equal(r['depth'], [0]*7+[6]*4+[12])
        self.assertEqual(r['field'].shape,(len(x),13,3))
        np.testing.assert_allclose(r['field'][:,0],w['mag'])
        np.testing.assert_allclose(r['back'][-1],np.arange(13))
        for j in range(3):
            np.testing.assert_allclose(r['field'][-1,:,j],
                                       np.interp(x[-1]-np.arange(13),x,w['mag'][:,j]))
        short = query(walk([0.]))
        self.assertEqual(short['depth'].tolist(),[0])
        self.assertTrue(np.isfinite(short['field']).all())

    def test_curved_trajectory_is_indexed_by_distance_not_displacement(self):
        w = walk(np.arange(13))
        w['v'][7:]=-1
        p = query(w)
        self.assertEqual(p['depth'][-1],12)
        self.assertAlmostEqual(p['back'][-1,12],0j)
        self.assertAlmostEqual(p['back'][-1,6],-6+0j)
        w['v'][7:]=1j
        p = query(w)
        self.assertAlmostEqual(p['back'][-1,12],6+6j)
        self.assertAlmostEqual(p['back'][-1,6],6j)

    def test_signal_and_motion_gaps_reset_history(self):
        for key,bad in [('valid',False),('mag',np.nan),('mag',np.inf),
                        ('f',np.nan),('v',complex(np.nan,1))]:
            with self.subTest(key=key,bad=bad):
                w = walk(np.arange(32))
                w[key][13] = bad
                p = query(w)
                self.assertEqual(p['depth'][12],12)
                self.assertEqual(p['depth'][13:20].tolist(),[0]*7)
                self.assertEqual(p['depth'][20],6)
                self.assertEqual(p['depth'][26],12)
                self.assertTrue(np.isfinite(p['field']).all())
                self.assertTrue(np.isfinite(p['back']).all())
                np.testing.assert_allclose(p['field'][20,6],w['mag'][14])

    def test_changed_floor_irregular_tick_and_jump(self):
        for cause in ('floor','gap','jump'):
            with self.subTest(cause=cause):
                w = walk(np.arange(29))
                if cause=='floor':
                    w['f'][13:]=-1
                elif cause=='gap':
                    w['t'][13:]+=.5
                else:
                    w['v'][13]=2.01j
                p = query(w)
                np.testing.assert_array_equal(p['depth'][12:20],[12,0,0,0,0,0,0,6])
                self.assertEqual(p['back'][19,6],6+0j)
                np.testing.assert_allclose(p['field'][19,6],w['mag'][13])
        w = walk(np.arange(15))
        w['v'][13]=2.
        self.assertEqual(query(w)['depth'][13],12)

    def test_exactly_24_seconds_does_not_age_out_at_the_next_tick(self):
        # The left interpolation neighbour has zero weight at an exact sample.
        for step,depth in ((.125,6),(.25,12)):
            with self.subTest(step=step):
                p = query(walk(np.arange(56)*step))
                np.testing.assert_array_equal(p['back'][48:,depth],np.full(8,depth))
                np.testing.assert_array_equal(p['depth'][48:],np.full(8,depth))
        slow = query(walk(np.arange(70)*.1))
        self.assertEqual(slow['depth'].max(),0)

    def test_stationary_pause_and_malformed_clock(self):
        x = np.r_[np.arange(13), np.full(55,12.), np.arange(13,27)]
        p = query(walk(x))
        self.assertEqual(p['depth'][12],12)
        self.assertEqual(p['depth'][67],0)
        self.assertEqual(p['depth'][-1],12)
        for cause in ('duplicate','reversed','missing','width'):
            w = walk(np.arange(13))
            if cause=='width':
                w['mag'] = w['mag'][:,:2]
            else:
                w['t'][3] = {'duplicate':w['t'][2], 'reversed':0., 'missing':np.nan}[cause]
            with self.subTest(cause=cause), self.assertRaises(ValueError):
                query(w)


class SurveyAndSearch(unittest.TestCase):
    def test_short_and_stationary_surveys_return_no_locations(self):
        for x in (np.arange(6),np.zeros(19)):
            w = walk(x)
            r = field.routes(w)
            self.assertEqual(len(r['z']),0)
            bank = field.Atlas([r])
            p,meta = bank.search(query(w),x.astype(complex))
            self.assertTrue(np.isnan(p).all())
            self.assertFalse(meta.any())
        with self.assertRaises(ValueError):
            field.Atlas([])

    def test_both_survey_directions_and_no_jump_over_gap(self):
        x = np.arange(31)
        w = walk(x)
        r = field.routes(w)
        self.assertEqual(len(r['z']),50)
        for reverse in (False,True):
            selected = r['reverse']==reverse
            expected = x[::-1] if reverse else x
            np.testing.assert_array_equal(r['z'][selected],expected[6:])
            np.testing.assert_array_equal(r['back'][selected,6],-6 if reverse else 6)
            np.testing.assert_allclose(r['field'][selected,0],w['mag'][expected[6:]])
        w['valid'][14]=False
        r = field.routes(w)
        for reverse in (False,True):
            selected = r['reverse']==reverse
            z = r['z'][selected].real
            self.assertFalse(((z>=8)&(z<=14)).any() if reverse else ((z>=14)&(z<=20)).any())
        # Marking the endpoint on a different floor prevents surveying the whole chord.
        w = walk(x)
        w['mark'][1,3] = -1
        w['f'][16:] = -1
        self.assertEqual(len(field.routes(w)['z']),0)

    def test_match_forward_reverse_and_different_speeds(self):
        bank = atlas_of(np.arange(40))
        for reverse in (False,True):
            for step in (.5,1.,2.):
                with self.subTest(reverse=reverse,step=step):
                    x = 19+(-1 if reverse else 1)*np.arange(-12.,.01,step)
                    p,meta = bank.search(query(walk(x)),x.astype(complex))
                    self.assertAlmostEqual(p[-1,0],19+0j)
                    self.assertEqual(meta[-1,0,21],float(reverse))
                    self.assertEqual(meta[-1,0,22],12.)
                    # Spatial displacements coincide at every speed. At 2 m per
                    # tick, odd metres of this nonlinear field are interpolated.
                    self.assertAlmostEqual(meta[-1,0,15],0.,places=6)
                    if step<=1:
                        self.assertAlmostEqual(meta[-1,0,19],0.,places=6)
                    else:
                        self.assertGreater(meta[-1,0,19],0.)
                        self.assertGreater(meta[-1,0,4],0.)
                    self.assertTrue(np.isnan(p[x.size-1-round(12/step)]).all())
                    self.assertEqual(p.shape,(len(x),4))
                    self.assertEqual(meta.shape,(len(x),4,29))
                    self.assertEqual(meta.dtype,np.float32)
                    self.assertTrue(np.isfinite(meta).all())

    def test_floor_filter_depth_fallback_and_range(self):
        bank = field.Atlas([field.routes(walk(np.arange(7),level=-2)),
                            field.routes(walk(np.arange(14),origin=10j,level=-1))])
        x = np.arange(13)
        p,meta = bank.search(query(walk(x)),x.astype(complex))
        self.assertEqual(meta[-1,0,22],6)
        self.assertTrue((p[np.isfinite(p)].imag==0).all())
        pts,_ = bank.search(query(walk(x,level=-1)),x.astype(complex))
        self.assertTrue(np.isfinite(pts[-1,0]))
        self.assertTrue((pts[np.isfinite(pts)].imag==10).all())
        pts,_ = bank.search(query(walk(x,level=-4)),x.astype(complex))
        self.assertTrue(np.isnan(pts).all())
        loc = np.full(len(x),54+0j)
        loc[-2:] = [54.01,np.nan]
        pts,_ = bank.search(query(walk(x)),loc)
        self.assertEqual(pts[-3,0],6+0j)
        self.assertTrue(np.isnan(pts[-2:]).all())

    def test_translation_and_separation(self):
        x=np.arange(30.)
        p,m=atlas_of(x).search(query(walk(x)),x.astype(complex))
        shift=49-73j
        q,h=atlas_of(x,origin=shift).search(query(walk(x,origin=shift)),x+shift)
        np.testing.assert_allclose(q-shift,p,atol=1e-8,equal_nan=True)
        np.testing.assert_allclose(h,m,rtol=1e-5,atol=1e-5)
        self.assertTrue(np.any(np.isfinite(p).sum(axis=1)>1))
        for row in p:
            z=row[np.isfinite(row)]
            for j in range(len(z)):
                self.assertTrue((np.abs(z[j+1:]-z[j])>=field.SEP).all())

    def test_future_changes_and_batch_cut_do_not_change_prior_search(self):
        # 550 eligible rows cross the search implementation's 512-row batch.
        x = np.arange(590)*.5
        cut = 556
        w = walk(x)
        atlas = atlas_of(np.arange(32))
        loc = (x%25).astype(complex)
        p = query(w)
        before = atlas.search(p,loc)
        self.assertTrue(np.isfinite(before[0][cut-1,0]))
        short = query(walk(x[:cut]))
        loc[cut:]=np.nan
        w['f'][cut:]=7
        w['mag'][cut:]=np.inf
        w['valid'][cut:]=False
        w['v'][cut:]=-5j
        changed = query(w)
        for key in short:
            np.testing.assert_array_equal(short[key],p[key][:cut])
            np.testing.assert_array_equal(short[key],changed[key][:cut])
        for result in (atlas.search(short,loc[:cut]),atlas.search(changed,loc)):
            for a,b in zip(before,result):
                np.testing.assert_array_equal(a[:cut],b[:cut])


if __name__=='__main__':
    unittest.main()
