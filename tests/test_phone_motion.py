from pathlib import Path
import unittest,json
from hashlib import sha256

HERE=Path(__file__).resolve().parents[1]/'phone_motion'


def read(path):
    return json.loads((HERE/path).read_text("utf8"))


class PacketTracking(unittest.TestCase):
    def test_independent_inputs(self):
        report=read('report.json')
        before=read('../imu_bridge/stations.json')
        self.assertEqual(report['weights'],read('../pace_transfer/portable.json')['digest'])
        self.assertNotEqual(report['weights'],before['speed'])
        self.assertEqual(report['engine'],before['engine'])
        self.assertFalse(report['fieldVerified'])
        self.assertEqual(set(report['stations']),set(before['stations']))
        self.assertEqual([k for k,v in report['stations'].items() if v['digest']!=before['stations'][k]['digest']],['st-0158'])
        for name,d in report['source'].items():
            self.assertEqual(sha256((HERE/name).read_text("utf8").encode()).hexdigest(),d)

    def test_every_outage(self):
        r=read('report.json')
        self.assertEqual(len(r['stations']),105)
        self.assertEqual(r['total']['origins'],632)
        for k,n in r['total'].items():
            self.assertEqual(n,sum(v.get(k,0) for v in r['stations'].values()))
        for item in r['stations'].values():
            n=item['origins']
            self.assertEqual(item['cleanFrames'],16*n)
            self.assertEqual(item['delayedFrames'],16*n)
            self.assertEqual(item['delayedSignal'],n)
            self.assertEqual(item['delayed_missing'],4*n)
            self.assertEqual(item['gaps'],4*n)
            self.assertEqual(item['loss'],0)
