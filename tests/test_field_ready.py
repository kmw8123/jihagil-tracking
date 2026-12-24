"""Generated recordings only. Never open a real walk in these checks."""
import contextlib
from hashlib import sha256
import io
import json
import unittest
from unittest.mock import patch

from field_eval.points import Point
from field_ready import HERE,Invalid,hashes
from field_ready.__main__ import main
from field_ready.audit import audit,compare,plan
from field_ready.demo import synthetic


class FieldReadyTests(unittest.TestCase):
    def setUp(self):
        a=Point('example-a','first','G','exit')
        b=Point('example-b','second','B1','platform')
        self.route=(a,b,a)
        self.p=plan(self.route,{1:a.node,2:b.node})

    def test_registered_revisits(self):
        self.assertEqual(self.p.visits,(1,2,1))
        with self.assertRaises(Invalid):
            plan(self.route,{1:'example-b',2:'example-a'})
        with self.assertRaises(Invalid):
            plan(self.route,{1:'example-a',2:'example-b',3:'example-a'})

    def test_multiset_and_order(self):
        route=(1,2,3,2,4)
        self.assertFalse(any(compare(route,route).values()))
        ignored=compare(route,(1,3,2,4))
        self.assertEqual((ignored['missing_visits'],ignored['displaced_visits']),(1,0))
        added=compare(route,(1,2,2,3,2,4))
        self.assertEqual((added['surplus_visits'],added['displaced_visits']),(1,0))
        swapped=compare(route,(1,2,2,3,4))
        self.assertEqual((swapped['missing_visits'],swapped['surplus_visits'],
                          swapped['displaced_visits']),(0,0,1))
        wrong=compare(route,(7,2,3,2,4))
        self.assertEqual((wrong['start_mismatch'],wrong['unknown_visits']),(1,1))

    def test_versions_and_optional_channels(self):
        for v in (1,2,3):
            report=audit([synthetic(version=v)],self.p)
            self.assertEqual(report['state'],'aligned')
            self.assertEqual(report['counts']['imu_ready'],2)
            self.assertEqual(report['counts']['checked_floor_changes'],2)
            self.assertEqual(report['channels']['MAGN']['sessions_with_data'],int(v>=3))
            self.assertEqual(report['channels']['AHRS']['sessions_with_data'],int(v>=2))
            self.assertEqual(report['channels']['GNSS']['states'],{'DISABLED':1})
            self.assertEqual(report['radio'],{'wifi':'unsupported','ble':'unsupported'})

    def test_age_threshold_and_no_denominator_loss(self):
        accepted=synthetic(delay=500_000_000)
        lost=synthetic(session='late',delay=500_000_001,baro=False)
        result=audit([accepted,lost],self.p)
        self.assertEqual(result['state'],'review_capture')
        q=result['channels']['GYRO']
        self.assertEqual((q['late'],q['samples'],q['intervals_with_data']),(201,201,2))
        c=result['counts']
        self.assertEqual((c['planned_scored'],c['imu_ready'],c['imu_missing']),(4,2,2))
        self.assertEqual(c['change_without_pressure'],2)

    def test_missing_and_duplicate_marks(self):
        for labels in ((),(1,),(1,1),(1,1,2,1),(2,1,2),(1,2,3)):
            doc=audit([synthetic(labels)],self.p)
            self.assertEqual(doc['state'],'review_plan')
            self.assertEqual(doc['counts']['pending_plan'],2)
        same=audit([synthetic(times=(1,1,2))],self.p)
        self.assertEqual(same['counts']['invalid_mark_clock'],1)

    def test_same_session_fails_closed(self):
        with self.assertRaises(Invalid):
            audit([synthetic(),synthetic()],self.p)
        with self.assertRaises(ValueError):
            audit([synthetic(complete=False)],self.p)

    def test_no_estimate_before_first_tick(self):
        c=audit([synthetic(times=(1,1.4,1.5))],self.p)['counts']
        self.assertEqual((c['imu_ready'],c['imu_missing']),(1,1))
        report=audit([synthetic(background=True)],self.p)
        self.assertEqual(report['state'],'review_capture')

    def test_identity_and_clock_not_exported(self):
        result=audit([synthetic((1,773921,1),session='do-not-echo')],self.p)
        serialized=json.dumps(result)
        for secret in ('do-not-echo','773921','example-a','second','101325','elapsedRealtimeNanos'):
            self.assertNotIn(secret,serialized)
        args=['--app','secret-app','--station','gangnam','--order','secret-order',
              '--node-map','secret-map','secret-zip']
        with patch('field_ready.__main__.run',side_effect=ValueError('secret-id')):
            for opts in (args,args+['--bad=secret-key']):
                err=io.StringIO()
                with contextlib.redirect_stderr(err):
                    self.assertEqual(main(opts),2)
                self.assertNotIn('secret',err.getvalue())

    def test_three_station_control_report(self):
        d=json.loads((HERE/'synthetic.json').read_text('utf8'))
        self.assertTrue(d['synthetic'])
        self.assertEqual(d['source'],{**hashes(),'demo.py':sha256(
            (HERE/'demo.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()})
        self.assertEqual(d['stations'],3)
        self.assertEqual(d['totals'],dict(nodes=360,scored_controls=12,missing_imu_retained=6,
                                         planned_with_omission=12,blocked_batches=3))


if __name__=='__main__':
    unittest.main()
