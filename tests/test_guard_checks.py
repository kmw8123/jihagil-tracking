"""Offline aggregate checks and provenance failures."""
from copy import deepcopy
import unittest
from match_guard import verify


class GuardAudit(unittest.TestCase):
    def test_training_provenance(self):
        trained = verify.read('fit')
        verify.training(trained)
        trained['sites']['2022']['used_logs'] = 89
        with self.assertRaises(ValueError):
            verify.training(trained)

    def test_ignore_confidence_of_bad_control(self):
        row = verify.read('regression')['modes']['full']
        verify.relative_pairs(row, 210)
        row = deepcopy(row)
        row['vs_memory']['double']['all']['loss'] += 1
        with self.assertRaises(ValueError):
            verify.relative_pairs(row, 210)

    def test_all_files(self):
        verify.verify()

    def test_offline_scope(self):
        with self.assertRaises(ValueError):
            verify.files({'../../outside': 'x'})
