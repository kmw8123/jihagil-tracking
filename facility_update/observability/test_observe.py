"""Deterministic diagnostic checks, all measurements toy examples."""
import unittest
import numpy as np
from .observe import H,HOME,TH,pressures,radio,p
from .grade import signal,radio_class,pressure_class,proxies


class Evidence(unittest.TestCase):
    def test_magnitude_stops_at_tick(self):
        from .magnitude import signed_diagnostics
        t=np.arange(6)*.5
        ps=1000*np.exp(np.arange(6)*.3/8434.5)
        hp=pressures(ps,0)
        a=signed_diagnostics(t,ps,ps,hp,4,-1)
        b=signed_diagnostics(t[:5],ps[:5],ps[:5],hp[:5],4,-1)
        np.testing.assert_array_equal(a,b)
        self.assertAlmostEqual(a[-1],1.2)

    def test_threshold(self):
        self.assertEqual(signal(np.nan),'missing')
        self.assertEqual(signal(-TH-.1),'opposite')
        self.assertEqual(signal(.01),'weak_or_unclear')
        self.assertEqual(signal(TH),'right_sign_below_threshold')
        self.assertEqual(signal(TH+.1),'right_sign_over_threshold')

    def test_two_ticks(self):
        ps=1000*np.exp(-np.array([0,H,H,H,0,0])/8434.5)
        x=pressures(ps,2)
        np.testing.assert_array_equal(x[:,2],[2,2,3,3,3,2])
        np.testing.assert_array_equal(x[:,3],[0,1,0,0,-1,0])
        np.testing.assert_array_equal(pressures(ps[:3],2),x[:3])

    def test_missing_resets_counter(self):
        ps=np.array([1000,999,np.nan,999])
        x=pressures(ps,0)
        self.assertEqual(x[-1,2],0)
        self.assertEqual(x[-1,3],1)

    def test_last_tick_not_yet_confirmed(self):
        ps=1000*np.exp(-np.array([0,H])/8434.5)
        d={'PRES':[.1,.1],'pressure':ps,'raw':ps,'on_map':[True,True],
           'state':pressures(ps,1),'pred':np.array([[0,0,1],[0,0,1]])}
        self.assertEqual(pressure_class(d,0,1,1,2),'second_tick_pending')
        d['PRES'][-1]=1.21
        self.assertEqual(pressure_class(d,0,1,1,2),'stale_or_invalid')

    def test_radio_gates(self):
        anchors={0:{'a':0j},1:{'a':0j}}
        t=np.arange(1,6)*.5
        ps=np.full(6,np.nan)
        fixes=[(0j,1,4)]*4+[(0j,0,7)]
        logs=radio(t,ps,[0,0,0,0],fixes,anchors)
        self.assertEqual([e[2] for e in logs],['first','too_soon','map_time','accepted','wide'])
        self.assertEqual(logs[:2],radio(t[:2],ps[:3],[0,0,0,0],fixes[:2],anchors))

    def test_radio_age(self):
        d={'age':[np.inf,0,3,1,0],'time':np.arange(5.),
           'fix':np.array([np.nan,np.nan,1,2,1]),'reason':['']*4+['wide']}
        self.assertEqual([radio_class(d,i,1) for i in range(5)],
            ['no_registered_observation','no_valid_fix','stale','other_floor','goal_wide'])

    def test_missing_gyro_does_not_imply_no_heading(self):
        q=np.ones(16)
        v=proxies(dict(heading=np.linspace(0,np.pi,16),ACCE=q*.1,GYRO=q*np.inf,
                       energy=q,ok=q>0,stairs=q*8,fix=q*np.nan,reason=np.array(['no_fix']*16)),15)
        self.assertEqual((v['accel'],v['gyro'],v['orientation'],v['turn90']),(1,0,1,1))
        self.assertEqual(v['strong_fix'],0)

    def test_locked_counts(self):
        a=p.read(HOME/'summary.json')
        self.assertEqual(a['seal'],p.sha(HOME/'seal.json'))
        self.assertEqual(a['all']['points'],607)
        self.assertEqual(a['all']['transition'],39)
        self.assertEqual(a['all']['transition5'],0)
        self.assertEqual(sum(sum(d.values())-d.get('correct',0) for d in a['causes'].values()),25)
        self.assertEqual(a['by_evidence']['no_pressure_wrong']['points'],17)
        self.assertEqual(a['by_evidence']['pressure_wrong']['points'],8)
        self.assertEqual(a['by_evidence']['pressure_correct']['points'],14)
        self.assertEqual(sum(d['walks'] for d in a['training_inventory'].values()),192)
        q=p.read(HOME/'magnitude.json')
        self.assertEqual(q['baseline'],p.sha(HOME/'summary.json'))
        self.assertEqual(q['correct_sign'],8)
        self.assertEqual(q['raw_over_threshold'],0)
