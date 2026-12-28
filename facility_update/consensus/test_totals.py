"""Reconcile all denominators, without confidential station maps or walk logs."""
import unittest
from ..test_report import data,pin

def doc(name):
    return data('consensus/'+name)

class Checks(unittest.TestCase):
    def check_ledger(self,tot,rows):
        rows=list(rows)
        for mode,values in tot.items():
            for k,n in values.items():
                self.assertIs(type(n),int)
                self.assertGreaterEqual(n,0)
                counts=[row[mode][k] for row in rows if row]
                self.assertTrue(all(type(i) is int and i>=0 for i in counts))
                self.assertEqual(n,sum(counts),(mode,k))
        for mode in ('control','current','raw'):
            v=tot[mode]
            self.assertTrue(v['end3']<=v['end5']<=v['endFloor']<=v['cases']-v['endPending'])
            self.assertTrue(v['hit3']<=v['hit5']<=v['floor']<=v['points']-v['pending'])

    def test_inputs(self):
        for name in ('result','city','pause','supplement'):
            d=doc(name)
            self.assertTrue(d['synthetic'])
            self.assertFalse(d['fieldVerified'])
            for file,digest in d['source'].items():self.assertEqual(pin(file),digest,file)
            if 'total' in d:
                for axis in ('byProfile','byKind'):
                    self.check_ledger(d['total'],d[axis].values())

    def test_same_old_control(self):
        d=doc('result')
        self.check_ledger(d['total'],d['byStation'].values())
        for kind,row in data('cabin')['byKind'].items():
            for k,n in row['cabin'].items():self.assertEqual(n,d['byKind'][kind]['control'][k])
        t=d['total']
        a,b=t['control'],t['current']
        self.assertEqual((b['cases'],a['end5'],b['end5'],b['endJoint']),(1225,850,1050,840))
        self.assertEqual(b['end5'],a['end5']+t['delta']['gained5']-t['delta']['lost5'])
        self.assertEqual(b['endJoint'],a['endJoint']+t['delta']['won']-t['delta']['lost'])
        self.assertEqual((b['points'],b['hit5'],t['raw']['hit5']),(23600,16537,17326))

    def test_stops(self):
        a,b=doc('city'),doc('pause')
        for key in ('byProfile','byKind'):
            for k,v in a[key].items():
                self.assertEqual(v['current'],b[key][k]['control'])
                self.assertEqual(v['raw'],b[key][k]['raw'])
        for d in (a,b):
            t=d['total']
            n=t['current']['cases']
            self.assertEqual(n+sum(d['excluded'].values()),1003)
            self.assertEqual(sum(z['used'] for z in d['stations'].values()),n)
            for m in ('raw','control','current'):
                self.assertEqual(t[m]['end5'],sum(z[m] for z in d['stations'].values()))
            for k,i in [('end5','5'),('endJoint','Joint')]:
                self.assertEqual(t['current'][k],t['control'][k]+t['delta']['added'+i]-t['delta']['lost'+i])
        t=b['total']
        self.assertEqual((t['current']['end5'],t['current']['endJoint'],t['current']['first']),(656,487,872))
        for k,n in dict(cases=3303,old=0,current=0,introduced=0).items():
            self.assertEqual(sum(v[k] for v in b['negative'].values()),n)

    def test_extra_and_uncovered(self):
        d=doc('supplement')
        for name,n,w in [('back',1585,1585),('extra',75,56),('retry',4,2)]:
            self.check_ledger(d[name],(v for k,v in d['byKind'].items() if k.startswith(name+'/')))
            self.check_ledger(d[name],(v.get(name) for v in d['stations'].values()))
            self.assertEqual((d[name]['current']['cases'],d[name]['current']['end5']),(n,w))
            self.assertEqual(w,d[name]['control']['end5']+d[name]['diff']['added']-d[name]['diff']['lost'])
        self.assertEqual((d['attempts'],d['unresolved']),(4,0))
        primary=doc('result')['byStation']
        covered={k for k,v in primary.items() if v}
        extra={k for k,v in d['stations'].items() if 'extra' in v}
        self.assertEqual((len(primary),len(covered),len(extra),len(covered|extra)),(105,96,6,102))
        self.assertFalse(extra-set(primary))

if __name__=='__main__':unittest.main()
