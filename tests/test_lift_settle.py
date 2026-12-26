import unittest
import numpy as np
from lift_settle import wave,train
from lift_inertial import model,review

class TestSettle(unittest.TestCase):
    def test_prefix(self):
        a=np.zeros((45,4))
        a[:,0]=a[:,2]=model.G
        a[6:10,[0,2]]+=.6
        a[24:28,[0,2]]-=.6
        base=model.pairs(a)
        p=wave.features(a)
        self.assertGreater(len(p.index),0)
        self.assertTrue(set(p.index).issubset(set(base.index+3)))
        for n in range(len(a)):
            q=wave.features(a[:n])
            keep=p.index<n
            np.testing.assert_array_equal(q.index,p.index[keep])
            np.testing.assert_allclose(q.features,p.features[keep],rtol=0,atol=1e-10)
        a[20]=np.nan
        q=wave.features(a)
        begin=q.index-wave.LAG-3-np.rint(q.features[:,24]*4).astype(int)
        self.assertTrue(np.all((q.index<20)|(begin>20)))
        a[::8]=np.nan
        self.assertEqual(len(wave.features(a).index),0)
    def test_deadline(self):
        seq=[(1.,3,1,.9),(1.25,4,1,.9)]
        cfg=(.65,2)
        self.assertEqual(wave.replay(seq,2.999,cfg),[])
        self.assertEqual(wave.replay(seq,3.,cfg),[(3.,1)])
        self.assertEqual(wave.replay(seq,3.,cfg,[(3.,1,0)],'observed'),[])
        self.assertEqual(wave.replay(seq,3.,cfg,[(3.,1,-1)],'observed'),[(3.,-1)])
        self.assertEqual(wave.replay([(1.,3,1,.91),(1.5,5,1,.89)],4.,cfg),[])
    def test_lock(self):
        q=review.read(wave.HERE/'selection.json')
        self.assertEqual(q['source'],train.pins())
        self.assertEqual(q['selection'],max(q['grid'],key=lambda v:(v['utility'],v['streak'],v['threshold'])))
        d=review.read(wave.HERE/'report.json')
        self.assertFalse(d['replace'] or d['independent'] or d['stationAccuracy'])
        self.assertEqual(d['seal']['model'],q['model'])
        self.assertEqual(d['seal']['implementation'],review.stamp(wave.HERE/'eval.py'))
        self.assertEqual(d['seal']['checks'],943*3)
        for v in d['comparison'].values():
            r=v['candidate']
            self.assertEqual(r['correct']+r['opposite']+r['omitted'],125)
            self.assertEqual(r['quiet']+r['false_alarm'],818)
