"""Station-only checks use synthetic data, no real transmitter information."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import tarfile
import unittest
import numpy as np
from scipy.sparse import csr_matrix

from aihub71420.coverage import retrieval
from aihub71420.regions import encode_targets,decode,design
from aihub71420.station_transfer import mean_score
from aihub71420.station_report import errors,combined
from aihub71420.station_files import archives
from aihub71420.station_check import clean,coverage


class StationChecks(unittest.TestCase):
    def test_coordinates_never_averaged_across_zones(self):
        p=np.array([[3.,1.,4.],[3.,5.,2.],[6.,-20.,7.]])
        y,meta=encode_targets(p)
        np.testing.assert_allclose(decode(y,meta),p)
        z=decode((.4*y[0]+.4*y[1]+.2*y[2])[None],meta)
        np.testing.assert_allclose(z,[[3.,3.,3.]])
        self.assertTrue(np.isnan(decode(np.zeros_like(y),meta)).all())

    def test_missing_signal(self):
        m=csr_matrix([[0.,0.],[1.,20.],[7.,14.]])
        x,ok=design(m,np.array([3.,np.nan,700.]))
        np.testing.assert_equal(ok,[False,False,True])
        np.testing.assert_allclose(x[:,-1],[3.,0.,0.])

    def test_oracle_is_same_zone_and_requires_signal(self):
        r=np.array([[0,0,0],[1,0,0],[1,10,10]])
        truth=np.array([[1,0,0],[0,0,0],[1,0,0],[1,0,0]])
        s=np.array([[1.,0.,0.],[0.,0.,0.],[.8,.5,0.],[0.,0.,.9]])
        counts=retrieval(s,r,truth)
        self.assertEqual((counts['any_match'],counts['true_zone_first'],
                          counts['true_zone_retrieved'],counts['within5_retrieved']),(3,1,2,1))

    def test_reference_coverage(self):
        data=dict(pid=np.array([0,0,1]),points=np.array([[0,1,1],[1,1,1]]),rss_ptr=np.array([0,2,2,3]))
        self.assertEqual(coverage(data,[0],[1,2]),dict(zones=2,outside_train_zones=1,without_wifi=1))

    def test_raw_single(self):
        obs={'WIFI_RSSI_AP':[dict(BSSID='a',RSSI=-63),dict(BSSID='A',RSSI=-61)],
             'WIFI_RTT_AP':[dict(BSSID='b',RTT=dict(DISTANCE_MM=2000,DISTANCE_STDDEV_MM=100))]}
        self.assertEqual(clean(obs),({'a':-61},None,{'b':(2.,.1)}))

    def test_equal_transfer(self):
        class Score:
            def __init__(self,i):self.i=i
            def predict(self,data):return data[:,self.i]
        p=mean_score([Score(0),Score(1)],np.array([[.2,.4],[.6,1.]]))
        np.testing.assert_allclose(p,[.3,.8])

    def test_nested_counts_and_micro_averaging(self):
        def metric(n,h):
            return dict(unresolved=0,**{k:dict(n=n,hits=h) for k in ['zone','3m','5m']})
        samples=[dict(test=dict(models=dict(frozen=metric(n,0),adapted=metric(n,h)))) for n,h in [(1,1),(9,2)]]
        self.assertEqual(combined(samples)['change_pp']['5m'],30.)
        with self.assertRaises(ValueError):errors(metric(2,3))

    def test_unrelated_tar_is_rejected(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'sample.tar'
            with tarfile.open(p,'w') as f:
                m=tarfile.TarInfo('unrelated.zip.part0')
                m.size=3
                f.addfile(m,io.BytesIO(b'abc'))
            with self.assertRaises(ValueError):archives([p],Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()),[p])
