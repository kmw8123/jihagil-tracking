"""Sensor-only and historical consistency checks. No raw data needed."""
import unittest,json
import numpy as np
try:
    from . import positions as p
except ImportError:
    import positions as p

class TestPositions(unittest.TestCase):
    def test_projected_yaw(self):
        t=np.arange(0.,16.001,.01)
        a=np.c_[t,t*0,np.full_like(t,9.81),t*0]
        g=np.c_[t,t*0,np.full_like(t,.2),t*0]
        for rate in p.angles(a,g).values():
            np.testing.assert_allclose(rate,-t*.2,atol=1e-6)

    def test_first_anchor_only(self):
        t=np.arange(0,14,dtype=float)
        q=np.c_[t,t,t*0,t*0,np.ones_like(t),t*0,t*0,t*0]
        paths={'candidate':np.array([1j,2j,3j])}
        e=p.score(q,0.,paths,np.array([11.,12.,13.]))
        np.testing.assert_allclose(e['candidate'],0)
        q[11:,4:8]=np.array([0.,1.,0.,0.])
        changed=p.score(q,0.,paths,np.array([11.,12.,13.]))
        np.testing.assert_allclose(e['candidate'],changed['candidate'])

    def test_no_future(self):
        t=np.arange(0.,17.001,.01)
        a=np.c_[t,np.sin(t),9.8+1.3*np.cos(12*t),t*0]
        g=np.c_[t,np.cos(t),.2*np.cos(t),t*0]
        model=p.tr.CarryDistance().model
        coef={'slope':.99,'intercept':.07,'mean':.8}
        full=p.traces(a,g,np.arange(11.,18.),model,coef)
        for sec in (11.,14.,16.):
            partial=p.traces(a[t<=sec],g[t<=sec],np.arange(11.,sec+1),model,coef)
            for key,path in partial.items():np.testing.assert_allclose(path,full[key][:len(path)],atol=1e-4)

    def test_historical_record(self):
        sel=json.loads((p.HERE/'position_selection.json').read_text(encoding='utf8'))
        r=json.loads((p.HERE/'positions.json').read_text(encoding='utf8'))
        self.assertEqual(p.hashes(),sel['hashes'])
        self.assertEqual(sel['selected'],r['selected'])
        old=r['original_app_horizon']['legacy_steps']
        self.assertEqual((old['success5'],old['n']),(65,301))
        self.assertAlmostEqual(old['median_m'],9.751,places=3)
        self.assertAlmostEqual(old['p90_m'],27.669,places=3)
        for clock in ['provided_timestamps','adjusted_300ms']:
            for method in r[clock]['metro'].values():self.assertEqual(method['n'],300)

if __name__=='__main__':unittest.main()
