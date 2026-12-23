"""Synthetic coverage, weighting, signal and public aggregate checks. No private data."""
import unittest
from types import SimpleNamespace

from station_shift import diagnose as shift
import numpy as np
from scipy.sparse import csr_matrix


class StationShiftTests(unittest.TestCase):
    def test_point_scope_and_radius(self):
        train=np.array([[1,0,0],[2,2,3]],float)
        points=np.array([[3,2,3],[1,4,4],[1,3,4],[2,2,3],[1,2,3]],float)
        np.testing.assert_array_equal(shift.proximity(points,train),[0,1,2,3,2])
        with self.assertRaises(ValueError):
            shift.proximity(points,train[:0])

    def test_equal_point_weight_and_same_test_rows(self):
        def sample(ids,keys,hits,classes):
            flags=np.repeat(np.array(hits,bool)[:,None],4,axis=1)
            return dict(pid=np.array(ids),test=np.array(keys),coverage=np.array(classes),
                        sim=np.full(len(ids),.5),old=flags,new=flags)
        left=sample([0,0,0,1,2],[1,2,3,4,5],[1,1,1,0,0],[3,3,3])
        right=sample([0,1,1],[2,4,7],[0,1,1],[3,0,0])
        stats=shift.paired(left,right)
        self.assertEqual(stats['common_test_points']['points'],2)
        for m in ('day','device'):
            self.assertEqual(stats['common_test_points'][m]['new_5m_pct'],50.)
        self.assertEqual(stats['common_test_and_train_points']['points'],1)
        self.assertEqual(stats['shared_test_scans']['all_shared'],2)
        self.assertEqual(stats['shared_test_scans']['exact_in_both'],1)
        self.assertEqual(stats['shared_test_scans']['day']['after']['hit'],1)
        self.assertEqual(stats['shared_test_scans']['device']['after']['hit'],0)

    def test_cosine_missing_and_disjoint(self):
        radio=SimpleNamespace(rssi=csr_matrix(np.array([[10,7],[7,10],[11,7],[7,7],[11,7]])))
        sims=shift.radio(radio,np.array([0,0,0,0,1]),2,np.array([0]),np.array([1,2,3,4]))
        np.testing.assert_allclose(sims,[0.,1.,np.nan,np.nan],equal_nan=True)

    def test_study_totals(self):
        report=shift.json.loads((shift.HERE/'aggregate.json').read_text('utf8'))
        self.assertEqual(report['source'],shift.sources())
        self.assertEqual(set(report['sites']),set(shift.SITES))
        for site,r in report['sites'].items():
            frozen=shift.read(site+'-comparison')['studies']
            for tag in shift.PROTOCOLS:
                rows=r['groups'][tag]
                self.assertEqual(rows['all'],frozen[tag]['table']['all'])
                self.assertEqual(rows['zone_absent'],frozen[tag]['table']['unseen'])
                for key in ('n','gained','lost'):
                    self.assertEqual(rows['all'][key],sum(rows[k][key] for k in shift.LEVELS))
                for method in ('before','after'):
                    for key,value in rows['all'][method].items():
                        self.assertEqual(value,sum(rows[k][method][key] for k in shift.LEVELS))
                    for k,g in rows.items():
                        a=g[method]
                        self.assertEqual(g['n'],sum(a[q] for q in ('missing','wrong_zone','far','hit')))
                        self.assertLessEqual(a['near'],a['hit'])
                        self.assertEqual(g['after']['hit'],g['before']['hit']+g['gained']-g['lost'])
                common=r['matched']
                self.assertLessEqual(common['same_point_training_radio']['points'],
                                     common['common_test_and_train_points']['points'])
                self.assertLessEqual(common['common_test_and_train_points']['points'],
                                     common['common_test_points']['points'])
                self.assertEqual(common['shared_test_scans']['exact_in_both'],
                                 common['shared_test_scans'][tag]['n'])
