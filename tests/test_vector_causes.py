"""No Wi-Fi failure diagnostics with synthetic points and public aggregates."""
import unittest
import numpy as np

from vector_match import causes


class VectorCausesTests(unittest.TestCase):
    def test_distance_and_bearing_substitutions_are_distinct(self):
        actual = np.array([10.,10.,5.,4.,10.,10.],complex)
        estimate = np.array([10j,3.,10.,4.,10.,0.],complex)
        r = causes.vectors(actual,estimate,np.array([0,0,0,0,1,0],bool))
        np.testing.assert_array_equal(r['valid'],[1,1,1,0,0,0])
        np.testing.assert_array_equal(r['raw'][:3],[0,0,1])
        np.testing.assert_array_equal(r['exact_length'][:3],[0,1,1])
        np.testing.assert_array_equal(r['exact_angle'][:3],[1,0,1])
        self.assertAlmostEqual(r['angle'][0],90.)

    def test_reject_nan_and_incomplete_chords(self):
        with self.assertRaises(ValueError):
            causes.vectors(np.ones(2),np.ones(3),np.zeros(2,bool))
        with self.assertRaises(ValueError):
            causes.vectors(np.array([np.nan]),np.ones(1),np.zeros(1,bool))

    def test_transport_must_have_support_and_unbroken_level(self):
        k = np.array([9,10,11,12,13,14])
        path = np.arange(15,dtype=complex)
        z = path[:,None].copy()
        support = np.ones((len(path),1),bool)
        support[1] = False
        levels = np.zeros(15)
        levels[13] = 1.
        same = np.ones(len(k),bool)
        same[3] = False
        before, bank = causes.older(k,path[k],same,levels,path,[(z,support)])
        np.testing.assert_array_equal(before,[0,1,0,0,0,0])
        np.testing.assert_array_equal(bank,before)

    def test_bank_covers_fixed_angle_with_no_future_data(self):
        path = np.arange(31)*.95
        target = np.array([path[20]*np.exp(-1j*np.deg2rad(20.))])
        z = np.full((len(path),1),99.+0j)
        z[0] = 0.
        support = np.ones_like(z,bool)
        for end in (21,31):
            before,bank=causes.older(np.array([20]),target,np.ones(1,bool),
                          np.zeros(end),path[:end],[(z[:end],support[:end])])
            self.assertFalse(before[0])
            self.assertTrue(bank[0])

    def test_diagnostics_preserve_both_denominators(self):
        from json import loads
        data = loads((causes.HERE/'causes.json').read_text('utf8'))
        self.assertEqual(data['source'],causes.source())
        for name,n in [('development',314),('regression',210)]:
            table = data[name]
            self.assertEqual(set(table),set(causes.FAMILIES))
            self.assertEqual(table['all']['n'],n)
            for field in ('n','floor','survey','inherited','changed','magnetic','grid','top',
                          'older','rotated','same_level','same_inherited','change_near_core'):
                self.assertEqual(sum(table[k][field] for k in ('hit','empty','available')),
                                 table['all'][field])
            for row in table.values():
                self.assertEqual(row['same_level']+row['changed'],row['n'])
                self.assertLessEqual(row['older'],row['rotated'])
                self.assertLessEqual(row['rotated'],row['floor'])
                self.assertLessEqual(row['change_near_core'],row['changed'])
                self.assertLessEqual(row['top'],row['grid'])
                vector = row['vector']
                self.assertLessEqual(vector['n'],row['same_level'])
                for field in ('perfect_bearing','perfect_length','pass5'):
                    self.assertLessEqual(vector[field],vector['n'])
            self.assertEqual(table['empty']['grid']+table['empty']['magnetic'],0)
        self.assertEqual([data['regression'][k]['n'] for k in causes.FAMILIES],[210,90,68,52])


if __name__ == '__main__':
    unittest.main()
