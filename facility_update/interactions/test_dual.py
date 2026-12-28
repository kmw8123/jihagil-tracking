import unittest
from .audit import HERE,p,partition,np
from .dual import display

class Review(unittest.TestCase):
    def test_past_only(self):
        t=np.arange(100)/2
        e=np.zeros((100,3),bool)
        e[4,1]=True
        e[7,0]=True
        e[32,2]=True
        recent,stairs=partition(t,e)
        self.assertEqual(list(recent[[0,3,4,8,24,25,31,32]]),['none','none','radio','radio','radio','older','older','stairs'])
        self.assertEqual(list(stairs[[31,32,52,53,92,93]]),['none','first','first','middle','middle','late'])
        for i in range(100):
            for a,b in zip((recent,stairs),partition(t[:i],e[:i])):
                np.testing.assert_array_equal(a[:i],b)

    def test_hold_and_blend(self):
        free=np.zeros((23,3))
        full=free.copy()
        full[:,0]=1.
        a=np.zeros_like(full,dtype=bool);b=a.copy()
        a[2,1]=True;b[1,0]=True
        raw=free.copy()
        raw[10:,0]=np.arange(13)
        d=display(raw,(free,a),(full,b),.5,{1:5.})
        self.assertTrue((d['first'][:2,0]==1.).all())
        self.assertFalse(d['first'][2:].any())
        self.assertFalse(d['distance'][2:11].any())
        self.assertAlmostEqual(d['distance'][20,0],.5)
        free[14,2]=1
        free[15]=np.nan
        for z in display(raw,(free,a),(full,b),.5,{1:5.}).values():
            self.assertTrue(np.isnan(z[14:16]).all())

    def test_locks_and_tallies(self):
        for output,lock in [('summary','seal'),('replay','replay_seal')]:
            path=HERE/(lock+'.json')
            details=p.read(path)
            for f,h in details['source'].items():self.assertEqual(p.sha(HERE/f),h)
            d=p.read(HERE/(output+'.json'))
            self.assertEqual(d['source'],p.sha(path))
            self.assertTrue(d['posthoc'] and d['development'] and not d['field_verified'])
            for table in d.get('tables',d.get('by_event')).values():
                allrows=table['all']
                self.assertEqual(allrows['markers'],607)
                parts=[r for k,r in table.items() if k!='all']
                self.assertEqual(sum(r['markers'] for r in parts),607)
                for radius in ['m3','m5']:
                    for stat,total in allrows[radius].items():
                        self.assertEqual(sum(r[radius][stat] for r in parts),total)
                    self.assertEqual(allrows[radius]['after']-allrows[radius]['before'],
                                     allrows[radius]['gain']-allrows[radius]['lost'])

if __name__=='__main__':unittest.main()
