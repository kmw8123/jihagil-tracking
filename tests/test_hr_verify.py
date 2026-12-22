"""Offline integrity checks need only versioned aggregate tables."""
import json
import unittest
from history_rank import verify


class AggregateTests(unittest.TestCase):
    def test_all_sources_and_counts(self):
        verify.main()

    def test_reject_reduced_denominator_and_optimistic_delta(self):
        inputs = [verify.read(k) for k in ('survey','fit','diagnose','metrics')]
        reference = json.loads((verify.ROOT/'route_transfer/combined.json').read_text('utf-8'))
        phone = inputs[3]['modes']['phone']
        for table, k in ((phone['scores']['regular'], 'references'),
                         (phone['paired']['regular']['5'], 'gain'),
                         (phone['motion']['regular'], 'missing')):
            with self.subTest(k=k):
                table[k] += 1
                with self.assertRaises(ValueError):
                    verify.check(*inputs, reference)
                table[k] -= 1

    def test_reject_wrong_live_state_and_filtered_denominator(self):
        metrics, live, filt = (verify.read(k) for k in ('metrics', 'live', 'direction'))
        live['modes']['phone']['peak_m'] = .2
        with self.assertRaises(ValueError):
            verify.check_online(metrics, live, filt)
        live['modes']['phone']['peak_m'] = 0.
        filt['modes']['phone']['scores']['regular_filtered']['floor_count'] -= 1
        with self.assertRaises(ValueError):
            verify.check_online(metrics, live, filt)


if __name__ == '__main__':
    unittest.main()
