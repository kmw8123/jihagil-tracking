"""Small fixtures for the 2017 adapter. No raw recordings needed."""
import unittest
from unittest.mock import patch
import numpy as np
from route_transfer import site17 as adapter


class Source2017(unittest.TestCase):
    def test_development_only(self):
        for operation in (lambda:adapter.codes('CAR','test'),
                          lambda:adapter.codes('unknown','train'),
                          lambda:adapter.file('CAR','validation-009'),
                          lambda:adapter.file('CAR','train-009'),
                          lambda:adapter.file('UJIUB','test-001')):
            with self.assertRaises(ValueError):
                operation()
        self.assertEqual(adapter.codes('UJITI','validation'),('validation-003','validation-004'))
        self.assertEqual(sum(len(adapter.codes(site,'train')) for site in adapter.SITES),25)

    def test_validation_only_exposes_start(self):
        start=b'POSI;1;0;40;1;2;\r\n'
        sensor=b'ACCE;1.1;0;0;0;10;\r\n'
        end=b'POSI;3;0;50;2;3;\r\n'
        for suffix in (end,end*2,b'POSI;invalid;\n'):
            stripped=adapter.scrub(start+sensor+suffix+sensor)
            parsed=adapter.release.parse(stripped)
            self.assertNotIn(suffix,stripped)
            np.testing.assert_array_equal(parsed['POSI'],[[1.,40.,1.,2.]])
            self.assertEqual(len(parsed['ACCE']),2)
        with self.assertRaises(ValueError):
            adapter.scrub(sensor)

    def test_no_labels_reach_query(self):
        self.assertFalse({'z','mark','event','code','name','site'} & adapter.QUERY)
        with self.assertRaises(ValueError):
            adapter.validate({k:None for k in adapter.QUERY|{'mark'}},False)
        with self.assertRaises(ValueError):
            adapter.build(b'POSI;1;0;0;0;0;\nPOSI;2;0;0;1;1;\n',False,{},None,None,None)

    def test_marker_clock_and_unknown_transitions(self):
        t=np.arange(1,7)*.5
        y=np.array([[0.,30.,1.,1.],[1.,30.,1.,1.],[2.2,30.,1.,2.],[3.,30.,1.,2.]])
        out=adapter.labels(y,t,np.asarray([30.,1.]))
        np.testing.assert_array_equal(out['f'],[1.,1.,np.nan,2.,2.,2.])
        self.assertEqual(out['z'].dtype.kind,'c')
        self.assertEqual(len(out['z']),len(y))
        for ti in (.4,1.,6.):
            bad=y.copy()
            bad[2,0]=ti
            with self.assertRaises(ValueError):
                adapter.labels(bad,t,np.asarray([30.,1.]))

    def test_cursor_rejects_missing_final_anchor(self):
        y=np.array([[0.,30.,1.,1.],[3.1,30.,1.,1.]])
        with self.assertRaises(ValueError):
            adapter.labels(y,np.array([.5,1.]),np.asarray([30.,1.]))

    def test_receiver_dictionary_does_not_grow(self):
        def scan(t,key):
            return f'WIFI;{t};0;local;{key};-45;\n'.encode()
        clock=np.zeros(4)
        index={}
        adapter.receiver(scan(2,'a'),index,True,clock)
        before=index.copy()
        r,m=adapter.receiver(scan(1,'b')+scan(8,'a')+scan(31,'a'),index,False,clock)
        self.assertEqual(index,before)
        self.assertEqual(len(index),1)
        np.testing.assert_array_equal(r['time'],[8.,31.])
        np.testing.assert_array_equal(r['selected'],[False,True])
        self.assertEqual(r['source'].dtype.kind,'i')
        self.assertEqual(m.shape,(0,5))

    def test_archive_member_guard(self):
        class FailingArchive:
            def namelist(self):
                return []
            def read(self,name):
                raise AssertionError('Opened an undeclared member')
        archive=FailingArchive()
        with patch.object(adapter.release,'split_members',return_value={'validation':['unknown']*3}):
            with self.assertRaises(ValueError):
                next(adapter.stream(archive,'CAR','validation'))
        with self.assertRaises(ValueError):
            next(adapter.stream(archive,'CAR','test'))


if __name__=='__main__':
    unittest.main()
