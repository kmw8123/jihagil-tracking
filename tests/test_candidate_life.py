"""Synthetic bank, clock, continuity and aggregate invariants. No private inputs."""
from pathlib import Path
from hashlib import sha256
import unittest
import json
import numpy as np
from candidate_life.kernel import bank,window,judge,summarize

HERE=Path(__file__).resolve().parents[1]/'candidate_life'


def fixture(n=70):
    k=(n+1)//2
    return dict(t=np.arange(n)*.5,v=np.zeros(n,complex),
                early=np.zeros((n,3)),view=np.zeros((n,3)),base=np.zeros((n,3)),
                z=np.zeros((k,8),complex),score=np.zeros((k,8)),target=np.zeros(n,complex),
                gain=np.full(n,-np.inf))


def rank(d,tick,point,slot=0,score=.5):
    d['z'][tick//2,slot]=point
    d['score'][tick//2,slot]=score


class TestCandidateLife(unittest.TestCase):
    def test_odd_uses_only_previous_grid_and_one_increment(self):
        d=fixture(5)
        d['v'][:]=[12j,1j,2j,2+3j,99]
        rank(d,2,20+3j)
        rank(d,4,901.)
        b=bank(**d)
        z,age,current=window(b,3)
        self.assertEqual(z[-2,0],22+6j)
        self.assertTrue(current[-2,0])
        self.assertFalse(current[-2,8])
        self.assertEqual(age[-2],1)
        self.assertTrue(judge(b,3,22+6j,5)['grid8']['current'])
        self.assertEqual(judge(b,3,901,5)['grid8']['latest'],-1)
        d['v'][4]=-100j
        d['score'][2]=0.
        d['target'][4]=11.
        d['gain'][4]=1.
        for a,c in zip(window(bank(**d),3),window(b,3),strict=True):
            np.testing.assert_array_equal(a,c)

    def test_confidence_order_and_zero_padding(self):
        d=fixture()
        rank(d,0,38.,7,.9)
        rank(d,0,20.,1,.3)
        rank(d,0,10.,2,.3)
        rank(d,0,40.,3,.1)
        b=bank(**d)
        np.testing.assert_array_equal(window(b,0)[0][0,:4],[38.,20.,10.,40.])
        self.assertFalse(judge(b,0,10.,5)['grid1']['current'])
        self.assertTrue(judge(b,0,10.,5)['grid3']['current'])
        self.assertFalse(judge(b,0,0.,5)['grid8']['current'])
        self.assertFalse(judge(b,0,0.,5)['magnetic']['any_valid'])
        rank(d,0,0.,0,.2)
        self.assertTrue(judge(bank(**d),0,0.,5)['grid8']['current'])

    def test_floor_switch_return_and_handoff(self):
        d=fixture()
        rank(d,0,20.)
        rank(d,2,20.)
        for tag in ('early','view','base'):
            d[tag][1,2]=1
        d['early'][2,2]=1
        d['early'][2,0]=20.
        b=bank(**d)
        self.assertFalse(judge(b,1,20.,5)['grid8']['any_valid'])
        self.assertFalse(judge(b,2,20.,5)['grid8']['any_valid'])
        self.assertEqual(judge(b,2,20.,5)['combined']['latest'],-1)
        self.assertEqual(b.begin[3],2)

    def test_boundaries_repeat_and_missing(self):
        d=fixture(80)
        rank(d,0,25.)
        rank(d,4,25.)
        b=bank(**d)
        ids=[0,1,4,12,13,28,29,68,69]
        cases=[(False,True,judge(b,i,20.,5)) for i in ids]
        cases.append((False,True,judge(b,4,31.,5)))
        cases.append((True,True,judge(b,4,25.,5)))
        cases.append((True,False,judge(b,4,25.,5)))
        row=summarize(cases)
        self.assertEqual([row[k] for k in ('n','horizontal','success','floor_miss')],[12,10,1,1])
        g=row['pools']['grid8']
        self.assertEqual([g[k] for k in ('now','past_4','past_4_12','past_12_32','past_older','none')],
                         [3,1,2,2,1,1])
        self.assertEqual((g['now_and_past'],g['repeat_12'],g['repeat_past_only_12']),(1,3,2))
        self.assertEqual(row['pools']['magnetic']['no_birth'],10)
        self.assertEqual(row['pools']['combined']['win_exposed_now'],1)
        self.assertEqual(g['win_exposed_now'],0)

    def test_no_backfill_and_invalid_inputs(self):
        d=fixture(5)
        d['gain'][0]=-.2
        d['target'][0]=15
        b=bank(**d)
        self.assertEqual(judge(b,1,15,3)['magnetic']['latest'],1)
        self.assertFalse(judge(b,1,15,3)['magnetic']['current'])
        for key,idx,value in [('t',2,8.),('v',1,np.nan),('score',(0,0),-.01),('view',(0,2),4.)]:
            d=fixture()
            d[key][idx]=value
            with self.assertRaises(ValueError):
                bank(**d)

    def test_published_coverage(self):
        doc=json.loads((HERE/'aggregate.json').read_text('utf8'))
        self.assertEqual((doc['walks_per_mode'],doc['ticks_per_mode'],doc['prefix_checks']),(63,56533,252))
        for path,digest in doc['source'].items():
            self.assertFalse(Path(path).is_absolute())
            self.assertEqual(sha256((HERE/path).read_bytes()).hexdigest(),digest)
        for mode,all_hits,multi_hits,wrong in [('research',658,447,22),('none',586,387,70)]:
            results=doc['modes'][mode]
            self.assertEqual(results['all_joint_5']['success'],all_hits)
            m=results['multi_joint_5']
            self.assertEqual((m['n'],m['success'],m['horizontal']),(475,multi_hits,wrong))
            for key,row in results.items():
                if not isinstance(row,dict):
                    continue
                self.assertEqual(row['n'],row['success']+row['horizontal']+row['floor_miss'])
                for p in row['pools'].values():
                    self.assertEqual(row['horizontal'],sum(p[k] for k in
                        ('now','past_4','past_4_12','past_12_32','past_older','none')))
                    self.assertEqual(p['possible_12'],p['now']+p['past_4']+p['past_4_12'])
                    self.assertLessEqual(p['repeat_12'],p['possible_12'])
                    self.assertLessEqual(p['no_birth'],p['none'])
                    self.assertLessEqual(p['win_exposed_12'],row['success'])
                for k in ('now','possible_12','repeat_12'):
                    a=[row['pools'][p][k] for p in ('grid1','grid3','grid8','combined')]
                    self.assertEqual(a,sorted(a))


if __name__=='__main__':
    unittest.main()
