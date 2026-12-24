"""Synthetic boundaries and public aggregates only."""
from pathlib import Path
from hashlib import sha256
import unittest,json
import numpy as np
from matched_prior import fixed as f,session as s


def fixture(n=40):
    t=np.arange(n)*.5
    x=np.zeros((n,3))
    x[:,0]=np.arange(n)*.5
    x[n//2:,2]=1.
    z=np.zeros(((n+1)//2,8),complex)
    q=np.zeros(z.shape)
    z[:,0]=x[::2,0]+6.
    q[:,0]=1.
    return dict(t=t,v=np.full(n,.5+0j),phone_s=x,phone_z=z,phone_q=q)


class MatchedPrior(unittest.TestCase):
    def test_replay_same_start_and_level(self):
        w=fixture()
        out,_=f.displays(*w.values())
        self.assertGreater(abs(out['phone']-out['research']).max(),.01)
        for a in out.values():
            np.testing.assert_array_equal(a[:,2],w['phone_s'][:,2])
            np.testing.assert_array_equal(a[0],w['phone_s'][0])
        f.replay(w|dict(phone_view=out['phone'],fold=1),True)
        with self.assertRaises(ValueError):
            f.replay(w|dict(phone_view=out['phone'],fold=1,time=np.ones(1)),True)
        w['phone_q'][-2:]=0.
        w['phone_z'][-2:]+=100.
        new,_=f.displays(*w.values())
        for k in out:
            np.testing.assert_array_equal(out[k][:-4],new[k][:-4])

    def test_zero_packet_schema(self):
        obs={'t':np.arange(2),'mag':np.zeros((2,3)),'valid':np.ones(2,bool)}
        clean=s.empty(obs)
        self.assertTrue(all(clean[k].size==0 for k in s.PACKET))
        for k in (*s.PACKET,'z','mark','truth','phone','research'):
            with self.assertRaises(ValueError):
                s.empty(obs|{k:np.zeros(1)})
        w=fixture()
        w['phone_q'][0,0]=1.1
        with self.assertRaises(ValueError):
            f.displays(*w.values())

    def test_held_site_and_session_exclusion(self):
        seen=[]
        for ref,query in s.groups([0,1,2,3]*2):
            self.assertFalse(set(ref)&set(query))
            self.assertEqual(set(ref)|set(query),set(range(8)))
            seen.extend(query)
        self.assertEqual(sorted(seen),list(range(8)))
        for site in f.YEARS:
            self.assertEqual(set(s.excluded(site)),set(f.YEARS)-{site})
        for site,i in [('validation',0),('test',0),('2018',-1),('2018',True)]:
            with self.assertRaises(ValueError):
                f.restricted(site,i)
        with self.assertRaises(ValueError):
            list(s.groups([0,1,2]))

    def test_sparse_position_uses_prior_tick(self):
        t=np.arange(4)*.5
        y=np.zeros((3,4))
        y[:,0]=[.49,1.,1.5]
        y[-1,3]=1.
        a=np.zeros((4,3))
        a[:,0]=[5.,10.,7.,0.]
        b=a.copy()
        b[:,0]=[6.,0.,0.,1.]
        m=f.grade(t,dict(prior=a,phone=a,held=a,research=b),y,np.zeros(3,complex))
        self.assertEqual((m['phone']['pass5'],m['phone']['wrong_floor']),(1,1))
        self.assertEqual((m['research']['gain_vs_phone'],m['research']['loss_vs_phone']),(1,1))

    def test_reports(self):
        for report in ('fixed','session'):
            data=json.loads((f.HERE/(report+'.json')).read_text('utf8'))
            for name,value in data['source'].items():
                self.assertFalse(Path(name).is_absolute())
                self.assertEqual(sha256((f.HERE/name).read_bytes()).hexdigest(),value)
            totals=data['all']
            self.assertEqual((totals['phone']['pass5'],totals['held']['pass5']),(1511,1532))
            for name,stats in totals.items():
                self.assertEqual([stats[k] for k in ('walks','ticks','marks','wrong_floor','missing')],
                                 [311,139021,4032,74,0])
                for k,x in stats.items():
                    self.assertEqual(x,sum(row[name][k] for row in data['sites'].values()))
                for base in ('phone','held'):
                    self.assertEqual(stats['pass5'],totals[base]['pass5']+
                        stats['gain_vs_'+base]-stats['loss_vs_'+base])
            if report=='session':
                self.assertEqual(sum(c['prefix_checks'] for c in data['counts'].values()),20)


if __name__=='__main__':
    unittest.main()
