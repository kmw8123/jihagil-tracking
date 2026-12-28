"""Release integrity and regression checks on counts, no local radio IDs or trajectories."""
import json
import unittest
from hashlib import sha256
from pathlib import Path
import numpy as np
from .lifespan import trace
from .radio import minimum, recover

ROOT=Path(__file__).parent
def data(name):return json.loads((ROOT/(name+'.json')).read_text('utf8'))
def pin(name):return sha256((ROOT/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()

class Checks(unittest.TestCase):
    def test_trajectory_prefix_unknown_and_age(self):
        base=np.c_[np.arange(18.),np.zeros((18,2))]
        other=base.copy()
        other[2:,1]=1.
        mask=np.arange(18)==2
        y=trace(base,other,mask,.3)
        self.assertTrue(y['fade'][4,1]>y['fade'][10,1])
        self.assertEqual(y['carry'][-1,1],1.)
        other[8]=np.nan
        z=trace(base,other,mask,.3)
        for k in y:
            np.testing.assert_array_equal(y[k][:8],z[k][:8])
            self.assertFalse(np.isfinite(z[k][8]).any())
            np.testing.assert_array_equal(z[k][9:],base[9:])

    def test_radio_never_uses_a_single_ping(self):
        t=np.arange(12.)*.5
        a={0:{'A':0j},1:{'A':0j}}
        new=np.zeros((len(t),3));p=np.full(len(t)+1,np.nan)
        ping=(0j,1,3.)
        obs=[None]*len(t);obs[6]=ping
        r=lambda x:recover(t,p,np.zeros(4),new,x,a)
        self.assertEqual(r(obs)[1],0)
        obs[7]=ping
        self.assertEqual(r(obs)[1],0)
        obs[9]=ping
        y,n=r(obs)
        self.assertEqual(n,1)
        self.assertEqual(y[8,2],0)
        self.assertEqual(y[9,2],1)
        p[0]=1000
        self.assertEqual(r(obs)[1],0)
        p[0]=np.nan
        a[1]={'B':0j}
        self.assertEqual(r(obs)[1],0)
        self.assertTrue(np.isinf(minimum(a,0,1,0j,0j)))

    def test_split(self):
        c=data('calibration')
        self.assertEqual(sum(c['train'].values()),183)
        self.assertEqual(c['validation'],{'2019':9})
        self.assertFalse(set(c['train']) & set(c['validation']))
        self.assertNotIn('2017',c['train'])
        self.assertNotIn('2020',c['train'])
        self.assertEqual(sum(x['segments'] for x in c['buildings'].values()),926)
        self.assertFalse(c['test_used'])

    def test_sources_and_controls(self):
        for name in ['audit','comparison','pc','lifespan','radio','joint',
                   'recovery-mobile','recovery-pc','history-mobile','history-pc']:
            doc=data(name)
            for path,digest in doc['source'].items():
                self.assertEqual(pin(path),digest,(name,path))
            if name in ['lifespan','radio','joint']:
                self.assertFalse(doc['field_verified'] or doc['independent'])
            else:
                self.assertFalse(doc['fieldVerified'])
                self.assertTrue(doc['synthetic'])

    def test_joint(self):
        q=data('joint')
        self.assertTrue(q['prefix'])
        allq=q['scores']['all']
        for arm in ['base','joint']:
            x=allq[arm]
            self.assertEqual(x['points'],607)
            self.assertEqual(x['walks'],9)
            self.assertEqual(x['hit5']+x['floor_only']+x['xy_only']+x['both']+x['missing'],607)
            self.assertEqual(x['hit5'],sum(q['scores'][k][arm]['hit5'] for k in ('CAR','UJITI','UJIUB')))
            self.assertEqual(x['transition'],39)
        self.assertEqual(allq['joint']['hit5'],146)
        self.assertEqual(allq['joint']['floor'],472)
        self.assertEqual(allq['joint']['transition5'],0)
        self.assertEqual(allq['base']['hit5']+allq['paired']['gain']-allq['paired']['loss'],146)
        self.assertEqual(allq['gained_floor']-allq['lost_floor'],23)

    def test_stations(self):
        stations={}
        for group,n in [('mobile',3),('pc',102)]:
            before=data('recovery-'+group)
            now=data('history-'+group)
            self.assertEqual(len(now['stations']),n)
            self.assertFalse(stations.keys() & now['stations'].keys())
            stations.update(now['stations'])
            self.assertEqual(before['trials'],now['trials'])
            self.assertEqual(now['residuals'],before['residuals'])
            self.assertEqual(sum(x['cases'] for x in now['stations'].values()),now['trials'])
            for k,v in now['conditions'].items():
                if not k.endswith('/history'):self.assertEqual(v,before['conditions'][k])
                else:
                    raw=now['conditions'][k[:-7]+'raw']
                    self.assertEqual(raw['cases'],v['cases'])
                    self.assertEqual(v['hit5'],raw['hit5']+v['fixed']-v['lost'])
                    self.assertLessEqual(v['hit3'],v['hit5'])
                    self.assertLessEqual(v['hit5'],v['floor'])
                    self.assertLessEqual(v['floor']+v['pending'],v['points'])
                    self.assertLessEqual(v['endJoint'],v['ok'])
        self.assertEqual(len(stations),105)
        for field,expected in dict(links=3515,unverified=1170,cases=21243,chains=562).items():
            self.assertEqual(sum(x[field] for x in stations.values()),expected)
        self.assertTrue(all(x['chains']>0 for x in stations.values()))
if __name__=='__main__':unittest.main()
