"""Check replay through the single-observation interface on the non-station sample."""
import argparse

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .importer import entries,ROOT
from .model import Signals,predict
from .snapshot import SnapshotLocator
from .split import partition


def check(path):
    d = dict(np.load(ROOT/'eulji_sample.npz',allow_pickle=False))
    s = Signals.read(d)
    records = [r for _,p in entries([path],'eulji_sample') for r in p['DATA']]
    if len(records) != len(d['pid']):
        raise ValueError('Expected one unmodified example archive')
    for protocol in ['day','space','device']:
        # Use only the bundle created here by run.py. Never load a downloaded pickle.
        bundle = joblib.load(ROOT/f'eulji_sample-{protocol}.joblib')
        obj = SnapshotLocator(bundle)
        if obj.locate({}) is not None:
            raise AssertionError('Missing scan got a position')
        j = partition(d,protocol)[2][::13]
        x = predict(obj.model,obj.atlas,s.take(j))[obj.chosen]
        for i,loc in zip(j,x):
            row = records[i]
            actual = obj.locate(
                {a['BSSID']:a['RSSI'] for a in row['WIFI_RSSI_AP']},
                [row['GEOMAG'][k] for k in 'XYZ'],
                {a['BSSID']:(a['RTT']['DISTANCE_MM']/1000,a['RTT']['DISTANCE_STDDEV_MM']/1000)
                 for a in row['WIFI_RTT_AP']})
            if actual is None:
                np.testing.assert_equal(np.isnan(loc).all(),True)
            else:
                np.testing.assert_equal(actual['floor'],None)
                np.testing.assert_allclose([actual['zone_index'],*actual['grid_xy']],loc,atol=1.e-4)
        print(protocol,'OK',len(j))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('sample')
    with threadpool_limits(limits=1):
        check(parser.parse_args().sample)
