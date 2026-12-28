from math import exp, nan
import unittest

from . import compare as c


def visit(i, key=0, sign=1):
    return c.Visit(i,i+3,key,sign,2.)


def stub(x):
    return {'mean':sum(x)/len(x)} if x else None


class History(unittest.TestCase):
    def test_unseen_uses_only_survey(self):
        prior = [c.Past(visit(0,2), {'p':1.})]
        self.assertEqual(set(c.predict(prior,visit(4),'p').values()),{None})

    def test_immediate_reversal(self):
        prior = [c.Past(visit(0), {'p':1., 'q':2.})]
        corrections = c.predict(prior,visit(3,sign=-1),'p')
        self.assertEqual(corrections.pop('shared_allowed'),1.)
        self.assertEqual(set(corrections.values()),{None})
        self.assertEqual(c.predict(prior,visit(4,sign=-1),'p')['strict'],1.)

    def test_direction_device_and_other_edges(self):
        prior = [c.Past(visit(0), {'p':1., 'q':.5, 'r':1.5}),
                 c.Past(visit(4,1), {'p':2.}),
                 c.Past(visit(8,sign=-1), {'p':3., 'q':5.})]
        self.assertEqual(c.predict(prior,visit(13),'p'),
                         dict(strict=2., shared_allowed=2., same_direction=1.,
                              opposite_direction=3., other_edge=2., peer_history=3.))

    def test_no_future(self):
        with self.assertRaises(ValueError):
            c.predict([c.Past(visit(4), {'q':2.})],visit(5),'q')

    def test_prefix_and_shift_invariance(self):
        def one(v,p,t):
            return (20. if t else 3.,True) if p == 'q' else (None,None)
        def two(v,p,t):
            return (100.,True) if t or v.start >= 8 else one(v,p,t)
        steps = [visit(i) for i in (0,4,8)]
        rows = c.replay(steps,['p','q'],one)
        self.assertEqual(rows[:4], c.replay(steps[:2],['p','q'],one))
        self.assertEqual([r.prior for r in rows],
                         [r.prior for r in c.replay(steps,['p','q'],two)])
        self.assertIsNone(rows[0].prior['peer_history'])
        self.assertIsNone(rows[2].prior['strict'])
        self.assertEqual(rows[2].prior['peer_history'],1.)
        self.assertEqual(rows[3].prior['strict'],1.)
        self.assertIsNone(rows[3].prior['peer_history'])
        q = c.score(rows,stub)
        self.assertEqual((q['total'],q['missing'],q['applied'],q['won']),(6,3,2,2))
        self.assertEqual(q['adjusted']['height_pass'],2)

    def test_pressure_sign_and_stability(self):
        p = 1000
        q = p*exp(-2/8434.5)
        h,stable=c.height(1,p,[q,q,q])
        self.assertTrue(stable)
        self.assertAlmostEqual(h,2.)
        h,stable=c.height(-1,q,[q,p,p])
        self.assertFalse(stable)
        self.assertAlmostEqual(h,2.)
        self.assertEqual(c.height(1,nan,[p,p,p]),(None,None))
        self.assertEqual(c.height(1,p,[nan,p,p]),(0.,None))

    def test_missing_pairs(self):
        steps = [visit(0),visit(3,sign=-1),visit(8)]
        rows = c.replay(steps,['p','q'],lambda v,p,t:
                        (None,None) if p=='p' else (1.8,True))
        q = c.pairs(rows,stub)
        self.assertEqual(q['parallel_phones']['missing'],3)
        for key in ('same_direction','opposite_disjoint','opposite_shared'):
            self.assertEqual((q[key]['observed'],q[key]['missing']),(1,1))
        self.assertEqual(c.score([],stub)['adjusted']['height_pass'],0)

    def test_pressure_unit_sign(self):
        from .audit import directed_drop
        self.assertEqual(directed_drop(1,1000.,999.75),.25)
        self.assertEqual(directed_drop(-1,999.75,1000.),.25)
        self.assertIsNone(directed_drop(-1,nan,1000.))

    def test_summary_consistency(self):
        from . import study as s
        from . import audit
        summary=s.json.loads(s.OUTPUT.read_text('utf8'))
        extra=s.json.loads(audit.OUTPUT.read_text('utf8'))
        self.assertEqual(summary['source_sha256_lf'],s.stamp())
        for path,pin in extra['source_sha256_lf'].items():
            self.assertEqual(pin,s.base.digest(s.HERE/path))
        self.assertEqual(summary['geometry']['paired_visits']*4,
                         sum(x['total'] for k,x in summary['pair_diff'].items()
                             if k!='parallel_phones'))
        for key,counts in summary['pair_diff'].items():
            for k in ('total','observed','missing'):
                self.assertEqual(counts[k],extra['pair_diff'][key][k])
        primary=summary['conditions']['strict']['all']
        self.assertEqual(primary,summary['end_shift_ms']['0']['all'])
        self.assertEqual(primary['observed']+primary['missing'],192)
        self.assertEqual(primary['first'],32)
        self.assertEqual(primary['observed'],primary['won']+primary['lost']+primary['tied'])
        self.assertEqual(summary['strict_subsets']['first']['applied'],0)
        self.assertEqual(len({q['common']['observed'] for q in summary['end_shift_ms'].values()}),1)


if __name__ == '__main__':
    unittest.main()
