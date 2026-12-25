from pathlib import Path
import hashlib,json,unittest

HERE=Path(__file__).resolve().parents[1]/'floor_agreement'


class FloorAgreement(unittest.TestCase):
    def load(self,name):
        doc=json.loads((HERE/name).read_text('utf8'))
        for path,stamp in doc['source'].items():
            self.assertEqual(hashlib.sha256((HERE/path).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),stamp)
        return doc

    def test_no_missing_credit_and_local_accounting(self):
        data=self.load('report.json')
        self.assertEqual(len(data['stations']),102)
        for k,v in data['total'].items():
            self.assertEqual((v['n'],v['ticks']),(1396,26194))
            self.assertEqual(v['extra'],v['approach']+v['crossed'])
            self.assertEqual(v['pairedWrong'],v['trialWrong']-v['priorWrong'])
            self.assertEqual(v['extra'],v['priorPending']-v['trialPending'])
            self.assertEqual(v['priorBadFare'],v['trialBadFare'])
            for a in ['trial','prior']:
                self.assertLessEqual(v[a+'3'],v[a+'5'])
                self.assertLessEqual(v[a+'5']+v[a+'Wrong']+v[a+'Pending'],v['ticks'])
            for name,value in v.items():
                self.assertEqual(value,sum(group[k][name] for group in data['kinds'].values()))
            for i,key in enumerate(['ticks','prior5','trial5','pairedWrong','trial']):
                self.assertEqual(sum(row['results'][k][i] for row in data['stations']),v[key])

    def test_repeat_with_new_jitter(self):
        data=self.load('check.json')
        self.assertEqual(len(data['byStation']),102)
        self.assertEqual(sum(data['byStation'].values()),1396)
        for case,rows in data['cases'].items():
            for k,row in rows.items():
                self.assertEqual(row['ticks'],26194)
                self.assertLessEqual(row['joint3'],row['joint5'])
                self.assertLessEqual(row['joint5']+row['pending']+row['wrong'],row['ticks'])
                self.assertEqual(row['wrong']-rows['prior']['wrong'],row['newWrong'])
            if case.endswith('-0'):
                self.assertEqual(rows['matched']['newWrong'],0)
                self.assertEqual(rows['wide']['joint5'],rows['matched']['joint5'])
            self.assertLessEqual(rows['matched']['newWrong'],rows['wide']['newWrong'])
        self.assertEqual(data['cases']['0.36-4']['matched']['newWrong'],59)
