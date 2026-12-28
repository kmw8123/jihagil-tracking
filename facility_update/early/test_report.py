import unittest
from ..test_report import data,pin

class Early(unittest.TestCase):
    def test_unmodified_control(self):
        d=data('early/report')
        self.assertTrue(d['synthetic'])
        self.assertFalse(d['fieldVerified'])
        for file,digest in d['source'].items():self.assertEqual(pin(file),digest)
        old=data('consensus/pause')
        for k in ('byProfile','byKind'):
            for label,row in d[k].items():
                self.assertEqual(row['control'],old[k][label]['current'])
                self.assertEqual(row['raw'],old[k][label]['raw'])
            for mode,values in d['total'].items():
                for label,count in values.items():
                    self.assertIs(type(count),int)
                    self.assertEqual(count,sum(t[mode][label] for t in d[k].values()))
        self.assertEqual(old['excluded'],d['excluded'])

    def test_event_and_time(self):
        d=data('early/report')
        a,b,t=map(d['total'].get,['control','current','delay'])
        for k in ('cases','points','wrong','first','second','endJoint'):
            self.assertEqual(a[k],b[k])
        self.assertEqual(a['pending']-b['pending'],t['newFixes'])
        self.assertEqual(b['hit5']-a['hit5'],t['newFixes']-t['wrong5'])
        self.assertEqual((t['before'],t['wrongFloor'],t['wrong5'],t['dropped']),(0,0,18,2))
        self.assertEqual((b['hit5'],b['hit3'],b['end5'],t['new1']),(9883,9565,672,443))
        self.assertEqual(sum(r['cases'] for r in d['negative'].values()),3630)
        self.assertFalse(any(r['old'] or r['current'] for r in d['negative'].values()))

if __name__=='__main__':unittest.main()
