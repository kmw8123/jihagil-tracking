import unittest
from .coverage import HERE,p,episodes,dynamics,np

class Groups(unittest.TestCase):
    def test_recovery(self):
        self.assertEqual(episodes([1,0,1,0,1,1,0]),{'loss':2,'recovered':1,'open_failure':1})
        self.assertEqual(episodes([0,1]),{'loss':1,'recovered':0,'open_failure':1})
        self.assertEqual(episodes([1,1,1])['loss'],0)

    def test_no_reference_inference(self):
        t=np.arange(1.,6.)
        y=np.zeros((6,4))
        y[:,0]=np.arange(6)
        y[:,3]=[0,1,1,0,1,1]
        path=np.zeros((5,3))
        path[:,2]=[1,0,0,-1,-1]
        m=np.zeros((5,4))
        m[:,1]=1
        d=dynamics(t,path,y,m)
        for k in ['up_correct','down_held','flat_changed','up_reversed','flat_correct']:
            self.assertEqual(d[k],1)
        m[3,0]=np.inf
        d=dynamics(t,path,y,m)
        self.assertEqual(d['up_missing'],1)
        self.assertEqual(d['flat_missing'],1)

    def test_pairing(self):
        path=HERE/'coverage_seal.json'
        manifest=p.read(path)
        for k,h in manifest['source'].items():self.assertEqual(p.sha(HERE/k),h)
        summary=p.read(HERE/'coverage.json')
        self.assertEqual(p.sha(path),summary['source'])
        self.assertEqual(manifest['control'],p.read(HERE/'replay_seal.json')['prediction'])
        self.assertFalse(summary['field_verified'])
        allgroups=summary['group']
        self.assertEqual(len(allgroups['all']),8)
        for name,total in allgroups['all'].items():
            m=total['scores']
            self.assertEqual(m['points'],607)
            for k in ['hit5','hit3','floor','both','floor_only','xy_only','missing','points','walks']:
                self.assertEqual(m[k],sum(v[name]['scores'][k] for g,v in allgroups.items() if g!='all'))
            e=total['events']
            self.assertEqual(e['recovered']+e['open_failure'],e['loss'])
            self.assertEqual(sum(v for k,v in e.items() if k.startswith(('up_','down_'))),m['transition'])
            self.assertEqual(sum(v for k,v in e.items() if k.startswith('flat_')),607-m['transition'])

if __name__=='__main__':unittest.main()
