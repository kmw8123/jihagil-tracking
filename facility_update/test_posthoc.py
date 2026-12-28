"""Post-hoc analysis only; cannot replace the primary measurement."""
import unittest
from .test_report import data,pin

class PostHoc(unittest.TestCase):
    def test_no_new_scores_or_omissions(self):
        q=data('posthoc')
        self.assertTrue(q['postHoc'] and q['synthetic'] and not q['fieldVerified'])
        for name,expected in q['source'].items():self.assertEqual(pin(name),expected)
        self.assertEqual(105,len(q['byStation']))
        for group in ['byStation','byProfile','byKind']:
            for key,n in q['total'].items():
                self.assertEqual(n,sum(t.get(key,0) for t in q[group].values()),(group,key))
        for t in [q['total'],*q['byKind'].values(),*q['byStation'].values(),*q['byProfile'].values()]:
            self.assertEqual(t.get('cases',0),sum(t.get(k,0) for k in ('end5','endPending','otherLoss')))
            self.assertEqual(t.get('endPending',0),sum(n for k,n in t.items() if k.startswith('cause-')))
        self.assertEqual(q['total']['end5'],800)
        self.assertEqual(q['total']['endPending'],414)
        self.assertEqual(q['total']['otherLoss'],11)
        self.assertEqual(q['total']['cases'],1225)
        controls=[data('history-'+group) for group in ('pc','mobile')]
        for kind,stats in q['byKind'].items():
            for key in ('cases','first','second','end5','endPending'):
                target=sum(r['total'].get('to-'+kind+'/history',{}).get(key,0) for r in controls)
                self.assertEqual(stats.get(key,0),target)

    def test_cabin_control(self):
        q=data('cabin')
        self.assertTrue(q['synthetic'] and q['development'] and not q['fieldVerified'])
        for name,digest in q['source'].items():self.assertEqual(pin(name),digest)
        self.assertEqual(len(q['byStation']),105)
        for arm,t in q['total'].items():
            for group in ('byKind','byProfile','byStation'):
                for k,n in t.items():
                    self.assertEqual(n,sum(v.get(arm,{}).get(k,0) for v in q[group].values()),(arm,k,group))
        a,b,d=[q['total'][k] for k in ('control','cabin','delta')]
        self.assertEqual((a['cases'],a['endJoint'],a['end5'],a['endPending']),(1225,653,800,414))
        self.assertEqual(a['cases'],b['cases'])
        self.assertEqual(a['endJoint']+d['won']-d['lost'],b['endJoint'])
        for z in (a,b):
            self.assertLessEqual(z['endJoint'],z['end5'])
            self.assertLessEqual(z['end5']+z['endPending'],z['cases'])
        self.assertLessEqual(d['wonMixed'],d['mixed'])

if __name__=='__main__':unittest.main()
