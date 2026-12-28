import unittest
from .development import pins,read

class Controls(unittest.TestCase):
    def test_identical_controls(self):
        old=read('dev')['group']
        new=read('device')
        lock=read('device_seal')
        self.assertTrue(new['posthoc'] and not new['field_verified'])
        self.assertEqual(lock['prefixes'],27)
        for d in [new,lock]:self.assertEqual(pins(d['source']),d['source'])
        for site,o in old.items():
            r=new['group'][site]
            m=r['scores']
            self.assertEqual(m['off'],o['scores']['facility'])
            self.assertEqual(m['learned_20'],o['scores']['facility_fix'])
            self.assertEqual(r['gnss']['off'],0)
            delta=r['reported_to_learned']
            self.assertEqual(delta['gained']-delta['lost'],m['learned_20']['hit5']-m['reported_20']['hit5'])
            self.assertEqual(len({v['floor'] for v in m.values()}),1)

if __name__=='__main__':unittest.main()
