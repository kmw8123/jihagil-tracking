"""The persisted weights and the audit trail are usable without the private cache."""
from unittest import TestCase
from coast_choice import verify as v,read


class Results(TestCase):
    def test_reports(self):
        v.verify()

    def test_unreachable_or_cyclic_split(self):
        m=read('weights-research')['model']
        t=m['trees'][0]
        self.assertIsInstance(t[0],list)
        t[0][2]=0
        with self.assertRaisesRegex(ValueError,'Invalid child'):
            v.validate(m)

    def test_bad_leaf(self):
        m=read('weights-phone')['model']
        m['trees'][0][-1]=float('nan')
        with self.assertRaisesRegex(ValueError,'Invalid branch'):
            v.validate(m)

    def test_simplest_on_tie(self):
        vals={k:dict(pass5=4,pass3=2,reverse=3) for k in v.CUTS}
        self.assertEqual(v.choose(vals),2.)
        vals['0.05']['pass5']=5
        vals['0.02']['pass5']=5
        vals['0.05']['loss']=1
        self.assertEqual(v.choose(vals),.02)

    def test_shifts_use_the_same_inputs(self):
        for mode in v.MODES:
            data=read('result-'+mode)['groups']
            rates=read('../coast_diagnosis/aggregate')['modes'][mode]
            for tag in ('all','single','multi'):
                control=data[tag]['scores']['previous']
                for k in ('3','5'):
                    self.assertEqual(control['pass'+k],rates[tag][k]['previous'])
