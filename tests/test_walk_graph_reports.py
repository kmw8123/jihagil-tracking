"""Verify anonymous tables, declared comparisons and model fingerprints."""
import unittest
from unittest.mock import patch
from walk_graph import verify as v,read,train


class Publication(unittest.TestCase):
    def test_tables(self):
        v.verify()

    def reject(self,doc,action):
        with patch.object(v,'read',side_effect=lambda key:doc if key==self.name else read(key)):
            with self.assertRaises(ValueError):
                action()

    def test_changed_groups(self):
        self.name='cross-phone'
        doc=read(self.name)
        doc['sites']['2020']['walks']+=1
        self.reject(doc,lambda:v.training('phone'))

    def test_inflate_pair(self):
        doc=read('results-external')
        doc['paired']['near-graph']['5']['gain']+=1
        with self.assertRaises(ValueError):
            v.comparisons(doc,doc['paired'].keys())

    def test_corrupt_export(self):
        self.name='release'
        doc=read(self.name)
        doc['weights']['phone']['bytes']+=1
        self.reject(doc,v.portable)

    def test_invalid_calibration(self):
        score=read('calibrated-phone')['calibration']['drawing']
        score['5']['bins'][0]['correct']+=1
        with self.assertRaises(ValueError):
            v.reliability(score,669)

    def test_changed_radio_schedule(self):
        self.name='radio-timed'
        doc=read(self.name)
        doc['samples']['ble']=1
        self.reject(doc,lambda:v.receiver('timed'))

    def test_unknown_training_view(self):
        for mode in ('external','test','unknown'):
            with self.assertRaises(ValueError):
                train.path(mode)
