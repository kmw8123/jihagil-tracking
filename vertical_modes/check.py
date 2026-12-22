"""Unit checks with fabricated timing examples only. Does not access held-out data."""
import unittest
import numpy as np
from .experiment import pair,stats,detect,facility
from .prepare import features
from .hapt import acquisitions
from .audit import check


class Verification(unittest.TestCase):
    def test_adjacent_stair_labels(self):
        rows = np.array([[1, 1, 2, 1, 50], [1, 1, 2, 70, 130],
                         [1, 1, 3, 140, 180], [1, 1, 2, 200, 250],
                         [2, 1, 2, 3, 60]])
        grouped = acquisitions(rows)
        self.assertEqual(grouped[(1, 1)], [(2, 1, 130), (3, 140, 180), (2, 200, 250)])
        self.assertEqual(grouped[(2, 1)], [(2, 3, 60)])

    def test_discrepancy_detected_without_sensor_data(self):
        report = stats([1, 3, 5, 5, 0, 0], [7, 1, 6, 0, 0, 2])
        check(report)
        report["facility_and_direction"] = [1, 4, 25.0]
        with self.assertRaises(AssertionError):
            check(report)

    def test_one_prediction_per_event(self):
        self.assertEqual(len(pair([(0,10),(1,11)],[(0,10)])),1)
        self.assertEqual(len(pair([(0,10)],[(0,10),(1,11)])),1)
        self.assertEqual(len(pair([(0,1)],[(3,7)])),0)

    def test_misses_are_errors(self):
        r=stats([1,3,5,5,0,0],[7,1,6,0,0,2])
        self.assertEqual(r["detection"][:2],[2,4])
        self.assertEqual(r["facility_with_misses"][:2],[1,4])
        self.assertEqual(r["facility_and_direction"][:2],[0,4])
        self.assertEqual(r["false_alarm"][:2],[1,2])
        self.assertEqual(r["unknown"],1)

    def test_duration_does_not_create_more_examples(self):
        t=np.arange(2000)/50
        a=np.column_stack((t,np.zeros(len(t)),np.zeros(len(t)),t*0+9.81))
        p=np.column_stack((t,t*0+1000))
        self.assertEqual(features(a,a,p).shape,(36,))
        self.assertEqual(len(detect(p)),0)
        t=np.arange(30)
        p=np.column_stack((t,1000*np.exp(-t*.2/8434.5)))
        self.assertEqual(len(detect(p)),1)


if __name__=="__main__":
    unittest.main()
