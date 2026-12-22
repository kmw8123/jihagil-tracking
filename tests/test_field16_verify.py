import unittest
from field16 import verify, episodes


class Aggregates(unittest.TestCase):
    def test_separate_runs_of_misses(self):
        counts,longest = episodes.summarize([False,False,True,True,False,False,False],
                                            [5.,16.,17.,5.,6.,1.,19.])
        self.assertEqual(counts['new'],2)
        self.assertEqual(counts['repeated'],3)
        self.assertEqual(counts['old_persistent'],2)
        self.assertEqual(counts['old_recovered'],1)
        self.assertEqual(counts['recovered'],1)
        self.assertEqual(counts['end'],1)
        self.assertEqual(longest,3)

    def test_public_results(self):
        verify.verify()

    def test_reject_changed_counts(self):
        v = verify.read('memory')['regression']['full']
        v['paired']['field']['stale']['gain'] += 1
        control = verify.read('../outage/transition')['regression']['full']
        with self.assertRaises(ValueError):
            verify.verify_table(v,control,210,9438,['shape','field','plan','smooth'])


if __name__=='__main__':
    unittest.main()
