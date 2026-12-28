"""No external records. Subsequent reports are not truth for earlier steps."""
import unittest
from .posthoc import delayed,long_lines,HOME,p,np


class PostHoc(unittest.TestCase):
    def test_no_backdating(self):
        t=np.arange(.5,20,.5)
        x=(t>=6).astype(float)
        self.assertEqual(delayed(t,x,0,1,0,5,7),('still_previous','within_2',False))
        self.assertEqual(delayed(t,x,0,1,0,5,6),('still_previous','short_window',False))
        self.assertEqual(delayed(t,x,0,1,0,6,7),('right',None,False))
        x[5]=1
        x[9]=2
        self.assertEqual(delayed(t,x,0,1,0,5,8),('other','within_2',True))
        x[9]=np.nan
        self.assertEqual(delayed(t,x,0,1,0,5,8),('missing',None,False))

    def test_ink_subsets(self):
        grid=np.ones((80,80),dtype=float)
        grid[20,10:70]=0
        grid[30,10:20]=0
        grid[40:75,40:75][np.eye(35,dtype=bool)]=0
        ink=~long_lines(({0:grid},{},{}))[0][0]
        self.assertTrue(ink[20,30])
        self.assertFalse(ink[30].any())
        self.assertTrue(ink[55,55])
        self.assertFalse(ink[grid>0].any())

    def test_report(self):
        doc=p.read(HOME/'posthoc.json')
        for key,sha in doc['sha256'].items():
            self.assertEqual(p.sha(HOME/key),sha)
        self.assertEqual(sum(v['total'] for v in doc['first'].values()),39)
        for v in doc['first'].values():
            n=sum(v.get(k,0) for k in ('still_previous','other'))
            self.assertEqual(n,sum(v.get(k,0) for k in (
                'within_2','within_5','within_12','not_within_12','short_window')))
        self.assertFalse(doc['long_lines']['settled'].get('chord_ink',0))
