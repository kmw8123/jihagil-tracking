"""No external archives or private sensor traces needed."""
import unittest
import numpy as np
from .guard import corroborate,concordant
from .model import make_bank,match,decide,recent,adjust


def trial(n=100):
    floor=np.zeros(n)
    valid=np.ones(n,bool)
    best=np.ones(n,int)
    scores=np.tile([0.,.6,.1],(n,1))
    sign=np.ones(n,int)
    support=np.ones(n)
    return floor,valid,best,scores,sign,support


def crossing():
    n=50
    bank=make_bank([(0,1,0j,4+0j,40,20,3.5)])
    screen=np.column_stack([np.arange(n)*.16,np.zeros(n),np.arange(n)>=30])
    v=np.full(n,.5)
    h=np.minimum(np.arange(n)*3.5/40.,3.5)
    return bank,screen,v,h,recent(screen[:,2]),screen[:,2]


class TestLanding(unittest.TestCase):
    def test_training_filter(self):
        b=make_bank([(0,1,0j,1j,25,20,-3.),(0,1,1j,0j,31,20,np.nan),
                     (1,1,1j,0j,22,7,0.),(1,0,1j,0j,2,20,-3.)])
        self.assertEqual(len(b.src),1)
        self.assertTrue(np.isnan(b.rise[0]))

    def test_match_requires_directed_approach(self):
        b,s,v,h,src,dst=crossing()
        anchor,m=match(b,s,v,h,src,dst)
        self.assertGreater(m[40],.7)
        self.assertEqual(anchor[40],4+0j)
        self.assertFalse(m[:32].any())
        for a,c,d,e in [(v,h,dst,src),(0*v,h,src,dst),(v,-h,src,dst)]:
            self.assertFalse(match(b,s,a,c,d,e)[1].any())
        self.assertFalse(match(make_bank([]),s,v,h,src,dst)[1].any())

    def test_no_labels_and_missing_pressure(self):
        b,s,v,h,src,dst=crossing()
        q,m=match(b,s,v,np.full_like(h,np.nan),src,dst)
        self.assertGreater(m[40],.7)
        self.assertEqual(q[40],4+0j)
        v[-1]=np.nan
        with self.assertRaises(ValueError):match(b,s,v,h,src,dst)

    def test_online_prefix(self):
        b,*sample=crossing()
        a,m=match(b,*sample)
        stop=43
        x,r=match(b,*(p[:stop] for p in sample))
        np.testing.assert_allclose(x,a[:stop])
        np.testing.assert_allclose(r,m[:stop])
        out=adjust(sample[0],a,m,0j)
        np.testing.assert_allclose(adjust(sample[0][:stop],x,r,0j),out[:stop])
        self.assertLess(np.linalg.norm(np.diff(out[:,:2],axis=0),axis=1).max(),1.500001)
        self.assertLess(out[40,0],sample[0][40,0])
        for k in ('brief','confirm','persist'):
            data=trial()
            levels=decide(*data,k)
            np.testing.assert_array_equal(decide(*(p[:stop] for p in data),k),levels[:stop])

    def test_require_evidence(self):
        for x in (1,2,3,4,5):
            data=trial()
            data[x][:]=0
            np.testing.assert_array_equal(decide(*data,'persist'),data[0])

    def test_contradiction_invalid_and_primary_reset(self):
        f,ok,b,s,p,w=trial()
        out=decide(f,ok,b,s,p,w,'brief')
        self.assertTrue(np.array_equal(np.flatnonzero(out),np.arange(27,43)))
        s[30:36,0]=1.
        b[30:36]=0
        self.assertFalse(decide(f,ok,b,s,p,w,'persist')[35:].any())
        ok[29]=False
        self.assertFalse(decide(f,ok,b,s,p,w,'persist')[29])
        f[29:]=2
        ok[29]=True
        self.assertTrue((decide(f,ok,b,s,p,w,'confirm')[29:]==2).all())


class TestCorroboration(unittest.TestCase):
    def test_direction_and_local_support(self):
        f,ok,b,s,p,w=trial()
        row=dict(pending=p,count=np.full(100,20),wifi=s.copy(),local=s.copy(),
                 motion=np.tile([0.,0.,1.],(100,1)))
        for key in ('inertia','agreement','both','evidence','sustained'):
            result=corroborate(f,ok,b,s,row,w,key)
            self.assertTrue(result[30])
            np.testing.assert_array_equal(result[:35],corroborate(
                f[:35],ok[:35],b[:35],s[:35],{k:t[:35] for k,t in row.items()},w[:35],key))
        row['wifi'][:]=0
        self.assertFalse(corroborate(f,ok,b,s,row,w,'both').any())
        self.assertTrue(corroborate(f,ok,b,s,row,w,'inertia').any())
        row['motion'][:]=0
        self.assertFalse(corroborate(f,ok,b,s,row,w,'inertia').any())

    def test_radio_does_not_mix_floors(self):
        s=np.zeros((2,3))
        a=np.full(2,4+0j)
        q=np.full(2,.8)
        points=np.array([[4,0,1],[4,0,0],[0,0,0]])
        p=np.array([[.9,.01,.09],[.1,.8,.1]])
        np.testing.assert_allclose(concordant(a,q,s,p,points),[0.,.8])


class TestFrozen(unittest.TestCase):
    def test_replay(self):
        import json
        from pathlib import Path
        here=Path(__file__).parent
        def read(name):return json.loads((here/name).read_text('utf8'))
        baseline=read('../gap_control/online.json')['full']['scores']['all']['selective']
        first=read('validation.json')
        second=read('corroborated.json')
        self.assertEqual(first['scores']['all']['prior'],baseline)
        self.assertEqual(second['scores']['all']['prior'],baseline)
        self.assertEqual(sum(s['used'] for s in first['survey'].values()),516)
        self.assertEqual(first['scores']['all']['landing']['pass5'],616)
        for trial in (first,second):
            for k,r in trial['scores']['all'].items():
                self.assertEqual(r['pass5']+r['wrong_xy_only']+r['wrong_floor_only']+
                                 r['wrong_both']+r['missing'],691)
                self.assertEqual(r['changes_joint'],trial['around'][k]['change']['pass5'])
                self.assertEqual(r['pass5']-baseline['pass5'],r['gain']-r['loss'])
                self.assertEqual(r['jumps_over_3m'],0)
        r=second['scores']['all']['evidence']
        self.assertEqual([r[k] for k in ('pass5','pass3','floor_count','changes_joint','loss')],
                         [621,530,679,86,0])
        self.assertEqual(second['motion']['evidence'],second['motion']['prior'])
        self.assertEqual(second['routes']['evidence']['improved'],3)
        self.assertEqual(second['by_group']['missing_pressure']['evidence']['pass5'],120)
        cost=second['cost']['evidence']
        self.assertEqual([cost[k] for k in ('changes','5s','10s','15s','20s','30s')],
                         [144,3,3,4,8,12])

    def test_lock(self):
        import json
        import hashlib
        from pathlib import Path
        here=Path(__file__).parent
        lock=json.loads((here/'lock.json').read_text('utf8'))
        for name,digest in lock.items():
            raw=(here.parent/name).read_bytes().replace(b'\r\n',b'\n')
            self.assertEqual(hashlib.sha256(raw).hexdigest(),digest,name)

if __name__=='__main__':unittest.main()
