"""The public regression suite uses no raw motion records."""
import json,unittest
from unittest.mock import patch
import numpy as np
from tracking.score import checksum
from indoor24.ingest import HERE
from indoor24.benchmark import stats,lock
from indoor24.localize import run
from indoor24.prepare import transform
from checks.test_tracking import synthetic

def read(name):
    return json.loads((HERE/(name+'.json')).read_text())

class Bench(unittest.TestCase):
    def test_freeze(self):
        frozen=read("lock")
        self.assertEqual(lock(),frozen)
        self.assertEqual(read('test')['lock_sha256'],checksum(HERE/'lock.json'))
        self.assertEqual(read('test')['selected'],frozen['selected'])
        self.assertEqual(read('validation')['selected'],frozen['selected'])

    def test_buildings_and_totals(self):
        seen=set()
        card=read('matched')
        for key,details in read('splits')['partitions'].items():
            new=set(details['site_hashes'])
            self.assertFalse(seen&new)
            seen.update(new)
            self.assertEqual(details['nonempty_both'],card['parts'][key]['files'])
            if key!='train':
                result=read(key)
                for model,r in result['all'].items():
                    self.assertEqual(card['parts'][key]['files'],r['paths'])
                    self.assertEqual(card['parts'][key]['after_start'],r['n'])
                    for count in ['within3','within5','paths','no_fix','n']:
                        self.assertEqual(result['below_ground'][model][count]+result['other'][model][count],r[count])
        self.assertEqual(len(seen),24)
        self.assertEqual(card['unique_file_hashes'],10472)

    def test_thresholds_and_gaps(self):
        m=stats([np.array([3.,3.001,5.,5.001,np.inf])])
        self.assertEqual((m['within3'],m['within5'],m['no_fix'],m['n']),(1,3,1,5))
        o=transform(dict(ACCE=np.empty((0,4)),GYRO=np.empty((0,4)),labels=np.zeros((4,3))))
        self.assertTrue(np.isinf(run(o,{},None)['mode']).all())

    def test_no_future(self):
        labels=np.array([[0.,0,0],[3.,5,0],[4.,6,2],[5.,3,3]])
        short=transform(dict(**synthetic(6),labels=labels))
        long=transform(dict(**synthetic(13),labels=np.vstack([labels,[10.,-7,40]])))
        net=dict(np.load(HERE/'speed.npz',allow_pickle=False))
        meta=dict(site='a',floor='b')
        with patch('indoor24.localize.field',return_value=(np.ones((40,40)),-10-10j)):
            p,q=(run(row,meta,net) for row in (short,long))
        for k in p:np.testing.assert_allclose(p[k],q[k][:len(p[k])],atol=1e-7)
        self.assertTrue(np.isfinite(p['mode']).all())
if __name__=='__main__':unittest.main()
