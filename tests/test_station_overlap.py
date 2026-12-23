"""Small synthetic diagnostics plus published counts. No station measurements are read."""
import json
import unittest

from station_overlap import audit
import numpy as np
from scipy.sparse import csr_matrix


class OverlapTests(unittest.TestCase):
    def test_representation_matches_model(self):
        # Altering an unselected transmitter does not change the tree's input.
        x=np.array([[7,8,9],[7,8,0],[8,7,0],[7,8,9],[7,0,8],[7,8,9]],'f')
        s=audit.Signals(csr_matrix(x),None,np.array([0.,np.nan,0.,500.,0.,1.1]))
        ids,ok=audit.keys(s,np.array([0,1]))
        np.testing.assert_array_equal(ids,[0,0,1,0,2,3])
        np.testing.assert_array_equal(ok,[1,1,1,1,0,1])

    def test_batch_boundaries_and_zero_mask(self):
        x=np.zeros((1026,4),dtype='f')
        x[0,0]=-0.
        x[1024,[0,1]]=8.
        x[1025,[2,3]]=8.
        y=audit.Signals(csr_matrix(x),None,np.zeros(len(x)))
        ids,_=audit.keys(y,np.arange(4))
        self.assertEqual(ids[0],ids[1023])
        self.assertNotEqual(ids[1024],ids[1025])

    def test_query_counts_and_mixed_support(self):
        ids=np.array([0,0,1,2, 0,0,0,1,2,3])
        valid=ids!=2
        pid=np.array([2,2,0,1, 2,3,4,0,1,3])
        zone=np.array([0,0,1,1, 0,0,1,1,1,0])
        out=audit.overlap(np.arange(4),np.arange(4,10),ids,valid,pid,zone)
        self.assertEqual(out['same_feature'],4)
        self.assertEqual(out['distinct_matching_features'],2)
        self.assertEqual(out['same_point_possible'],2)
        self.assertEqual(out['same_zone_only_possible_without_point'],1)
        self.assertEqual(out['other_zone_required'],1)
        self.assertEqual(out['all_rows_matching_including_invalid'],5)
        self.assertEqual(out['unseen_features'],1)

    def test_disks_allow_unmeasured_centres(self):
        pos=np.array([[0.,0.],[6.,0.],[0.,7.]])
        weights=np.array([1,2,2])
        self.assertEqual(audit.disk(pos,weights,3.),3)
        self.assertEqual(audit.disk(pos,weights,5.),5)
        self.assertEqual(audit.disk(pos,weights,2.99),2)

    def test_conflict_outside_training_and_invalid(self):
        points=np.array([[0,0,0],[0,0,0],[0,9,0],[1,0,0],[1,0,0],[2,1,1],[0,0,0]])
        ids=np.array([0,0,0,0,1,2,3])
        out=audit.bound(np.arange(7),ids,ids!=3,points,[0,1])
        self.assertEqual(out['unresolved'],1)
        self.assertEqual(out['unsupported_valid'],1)
        self.assertEqual(out['valid_multi_zone_rows'],4)
        self.assertEqual(out['valid_multi_zone_keys'],1)
        self.assertEqual(out['eligible_zone_conflict_loss'],1)
        self.assertEqual(out['upper_hits'],{'zone':4,'5m':4,'3m':3})

    def test_public_aggregate(self):
        report=json.loads((audit.HERE/'aggregate.json').read_text('utf8'))
        for file,expected in report['source'].items():
            root=audit.HERE if file=='audit.py' else audit.APP
            self.assertEqual(audit.digest(root/file),expected)
        stations=json.loads((audit.APP/'station_metrics.json').read_text('utf8'))['stations']
        totals=np.zeros(3,dtype=int)
        for name in ('gangnam','ddp'):
            item=report['day'][name]
            ref=stations[name]['studies']['day']['region_experiment']
            self.assertEqual(item['fit'],ref['fit_rows'])
            stats=item['test']
            self.assertEqual(stats['unresolved'],ref['test']['missing'])
            self.assertEqual(stats['valid']+stats['unresolved'],ref['test']['n'])
            self.assertEqual(stats['valid_keys']+stats['valid_excess_rows'],stats['valid'])
            self.assertEqual(stats['upper_hits']['zone']+stats['eligible_zone_conflict_loss']+
                             stats['unsupported_valid'],stats['valid'])
            for key,value in stats['observed_hits'].items():
                self.assertLessEqual(value,stats['upper_hits'][key])
                self.assertEqual(value,ref['test'][key])
            for pair,data in item['comparisons'].items():
                self.assertEqual(data['n'],ref[pair.split('_')[1]]['n'])
                self.assertEqual(data['same_feature']+data['unseen_features'],data['valid'])
                self.assertEqual(data['valid']+data['invalid'],data['n'])
                self.assertLessEqual(data['all_rows_matching_including_invalid'],
                                     data['same_feature']+data['invalid'])
            totals+=[stats['n'],stats['valid'],stats['observed_hits']['5m']]
        np.testing.assert_array_equal(totals,[94247,93079,30782])
