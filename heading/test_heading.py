"""Verification without loading any phone logs."""
from pathlib import Path
import unittest,json
import numpy as np
try:
    from . import heading as h
except ImportError:
    import heading as h

class HeadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pick=json.loads((h.HERE/'selection.json').read_text(encoding='utf8'))
        cls.weights=json.loads((h.HERE/'weights.json').read_text(encoding='utf8'))

    def test_locked(self):
        self.assertEqual(h.checks(),self.pick['checksums'])
        self.assertFalse(set(h.GROUPS['expanded'])&set(h.tr.VALID+h.tr.METRO))
        self.assertTrue(set(h.GROUPS['base'])<=set(h.GROUPS['expanded']))
        for group,selection in self.pick['winners'].items():
            row=self.pick['candidates'][selection]
            maximum=max(q['success5'] for k,q in self.pick['candidates'].items() if k.startswith(group+'/'))
            self.assertEqual(maximum,row['success5'])

    def test_no_future(self):
        t=np.arange(0,18.001,.01)
        a=np.c_[t,np.cos(t),9.8+np.sin(12*t),.2*np.sin(12*t)]
        g=np.c_[t,.05*np.sin(t),.2*np.cos(t),.1*np.sin(t)]
        ends=np.arange(11.,19.)
        x,u=h.inputs(a,g,ends)
        self.assertEqual(x.shape[1],self.pick['feature_count'])
        _,path=h.pos.step_traces(a,g,ends)
        for sec in (11.,13.,16.):
            cut=t<=sec
            n=int(sec-10)
            X,U=h.inputs(a[cut],g[cut],ends[:n])
            np.testing.assert_allclose(x[:n],X,atol=1e-7)
            np.testing.assert_allclose(u[:n],U,atol=1e-7)
            for model in self.weights.values():
                first=h.predict(X,U,path['legacy'][:n],model)
                full=h.predict(x,u,path['legacy'],model)
                for name,p in first.items():np.testing.assert_allclose(p,full[name][:n],atol=1e-6)

    def test_direction_rotates(self):
        count=self.pick['feature_count']
        x=np.zeros((4,count))
        yaw=np.exp(1j*np.arange(4))
        steps=np.cumsum(yaw*.7)
        rot=np.exp(.7j)
        for m in self.weights.values():
            prior=h.predict(x,yaw,steps,m)
            after=h.predict(x,yaw*rot,steps*rot,m)
            for k in prior:np.testing.assert_allclose(rot*prior[k],after[k],atol=1e-7)

if __name__=='__main__':unittest.main()
