"""Guard against errors in the published paired counts and live replay."""
import unittest
from unittest.mock import patch

from trail_vote import verify


class AuditTest(unittest.TestCase):
    def with_fault(self, filename, change, message):
        read = verify.read
        def modified(name):
            data = read(name)
            if name == filename:
                change(data)
            return data
        with patch.object(verify, 'read', modified), self.assertRaisesRegex(ValueError, message):
            verify.verify()

    def test_replay_drift_even_if_checkpoint_counts_unchanged(self):
        def drift(data):
            data['modes']['none']['deferred']['max_m'] = 0.00101
        self.with_fault('online', drift, 'Live display')

    def test_hidden_loss(self):
        def remove_loss(data):
            data['modes']['none']['vs_cross']['deferred']['all']['loss'] -= 1
        self.with_fault('regression', remove_loss, 'Paired counts')

    def test_failures_cannot_have_more_close_than_same_floor(self):
        def change(data):
            row = data['regression']['full']['failed']
            row['same'] = row['any'] - 1
        self.with_fault('breakdown', change, 'Candidate groups')

    def test_carry_counts(self):
        def change(data):
            data['WU']['scores']['pocket']['ticks'] -= 1
        self.with_fault('../carry_field/results', change, 'Placement totals')

    def test_missing_mask(self):
        def change(data):
            del data['modes']['80']
        self.with_fault('regression', change, 'Incomplete radio masks')


if __name__ == '__main__':
    unittest.main()
