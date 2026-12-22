"""Checks for score denominators and strict exclusion of incomplete forecasts."""
from unittest.mock import patch
from pathlib import Path
import tempfile
import unittest
from uah_trial import verify, score, forecast


class Audit(unittest.TestCase):
    def test_frozen_development(self):
        lock = verify.verify_freeze()
        report = verify.read('validation')
        verify.totals(report,lock,False)

    def test_detect_phone_exclusion(self):
        lock = verify.verify_freeze()
        report = verify.read('validation')
        report['groups']['phone_3']['n']-=1
        with self.assertRaisesRegex(ValueError,'Paired handsets'):
            verify.totals(report,lock,False)

    def test_detect_miscount_and_reassignment(self):
        lock = verify.verify_freeze()
        for key in ('wrong_both','wrong_xy_only','missing','floor_count'):
            report = verify.read('validation')
            report['scores']['fused'][key]+=1
            with self.assertRaises(ValueError):
                verify.totals(report,lock,False)

    def test_reject_partial_before_gt_read(self):
        with tempfile.TemporaryDirectory() as base:
            home = Path(base)
            (home/'commitment.json').write_text('{"seal":"id","files":{}}')
            with patch.object(score.seal,'check',return_value=({},'id')), \
                 patch.object(forecast,'folder',return_value=home), \
                 patch.object(score.sv,'data',side_effect=AssertionError('Premature GT read')):
                with self.assertRaisesRegex(ValueError,'All recordings'):
                    score.main()

    def test_no_unregistered_file(self):
        with self.assertRaises(ValueError):
            forecast.folder('../../elsewhere')
        with self.assertRaises(ValueError):
            forecast.target(Path('.'),1)


if __name__=='__main__':
    unittest.main()
