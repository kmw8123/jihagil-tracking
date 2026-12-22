import unittest
import numpy as np
from signal_sequence import history as h,control,predict,evaluate
from sequence_match import samples,align,features,policy,learn,check,online,stream_eval


def make(n=44):
    t=np.arange(n)*.5
    mark=np.array([[-.3,0,0,0],[6.,0,0,0],[14.,0,0,1],[19.,0,0,1]])
    time=np.array([.45,.57,1.03,3.2,8.5,12.5,17.25,18.3])
    v=np.full(n,.6+0j)
    return dict(t=t,valid=np.ones(n,bool),mag=np.tile([44.,-33.,21.],(n,1)),v=v,
        f=(t>=10.).astype(float),mark=mark,z=np.array([0.,9.,19.,25.])+1j,
        kind=np.array([0,0,1,1,0,1,0,0]),source=np.array([1,1,2,2,1,2,1,1]),
        db=np.full(8,-55.),age=np.zeros(8),selected=np.arange(8)==0,time=time)


def report(n=44):
    w=make(n)
    s=np.c_[np.arange(n)*.6,np.zeros(n),w['f']]
    keys,bank=align.build([w,w,w],[0,1,2])
    q=samples.sequence(w,w['v'],s[:,2],keys,'full')
    return w,s,keys,bank,align.search(q,bank)


class Trace(unittest.TestCase):
    def test_anchor_points(self):
        w=make()
        a=samples.anchors(w)
        i=np.array([12,28,38])
        np.testing.assert_allclose(a['z'][i],w['z'][1:])
        self.assertFalse(a['ok'][13:28].any())
        self.assertFalse(a['ok'][39:].any())
        self.assertTrue(a['ok'][i].all())
        np.testing.assert_array_equal(a['error'][i],0.)

    def test_invalid_clock(self):
        w=make()
        w['mark'][1,0]=-.7
        with self.assertRaises(ValueError):
            samples.anchors(w)
        w['t'][8]+=.05
        with self.assertRaises(ValueError):
            samples.raw(w,[[],[]],'full')

    def test_single_packet_single_bin(self):
        w=make()
        keys=h.channels([w,w])
        q=samples.sequence(w,w['v'],w['f'],keys,'sparse')
        np.testing.assert_array_equal(np.flatnonzero(q['wifi'].any(1)),[1])
        self.assertFalse(q['ble'].any())
        q=samples.sequence(w,w['v'],w['f'],keys,'none')
        self.assertFalse(q['wifi'].any() or q['ble'].any())

    def test_future_hiding(self):
        w,s,keys,bank,a=report()
        n=17
        q=samples.sequence(predict.truncate(w,n),w['v'][:n],s[:n,2],keys,'full')
        b=align.search(q,bank)
        for k,x in b.items():
            np.testing.assert_allclose(x,a[k][:len(x)],atol=1.e-6,rtol=0)
        x,ok=features.frame(s,w['v'],a)
        y,t=features.frame(s[:n],w['v'][:n],b)
        np.testing.assert_allclose(x[:len(y)],y)
        np.testing.assert_array_equal(ok[:len(y)],t)

    def test_distinct_walks(self):
        w,s,keys,bank,r=report()
        self.assertLessEqual((r['score']>0).sum(1).max(),3)
        a=align.choose(np.ones(len(bank[0]['step1'])),bank[0])[0]
        self.assertEqual(len(np.unique(bank[0]['walk'][a])),3)

    def test_reverse_arrival_at_turn(self):
        # An eastbound survey turns north at the corner. The reverse walker enters from north.
        v=np.r_[np.ones(5)+0j,np.ones(5)*1j]
        t=np.array([4])
        reverse=samples.reverse_motion(v,np.zeros(len(v)),t)
        np.testing.assert_allclose(reverse['back'],[[0.,-1.]])
        np.testing.assert_allclose(reverse['back_speed'],[2.])
        v[5:7]=0j
        stopped=samples.reverse_motion(v,np.zeros(len(v)),t)
        np.testing.assert_array_equal(stopped['back_speed'],0.)
        blocked=samples.reverse_motion(v,np.arange(len(v))>=5,t)
        np.testing.assert_array_equal(blocked['back'],0.)

    def test_unreliable_intervals_preserve_markers(self):
        w=make()
        w['v'][:]=0.
        a=samples.anchors(w)
        np.testing.assert_array_equal(np.flatnonzero(a['ok']),[12,28,38])
        w=make()
        w['f'][5:7]=2.
        a=samples.anchors(w)
        self.assertFalse(a['ok'][:12].any())
        self.assertTrue(a['ok'][12])

    def test_restart_is_local(self):
        w,s,keys,bank,r=report()
        b=bank[0]
        n=len(b['step1'])
        out=align.step(np.zeros(n),np.ones(n),b,1.)
        np.testing.assert_array_equal(out,np.ones(n))

    def test_no_crossing_between_walks(self):
        w,s,keys,bank,r=report()
        b=bank[0]
        n=len(b['walk'])
        # Excite only immediately before a new recording, including the start of reverse tracks.
        for j in np.r_[b['split'][1:],n]:
            a=np.zeros(n*2)
            a[j-1]=20.
            out=align.step(a,np.zeros_like(a),b,1.)
            self.assertTrue((out[j:]==0.).all())

    def test_restart_after_floor_change(self):
        w,s,keys,bank,r=report()
        q=samples.sequence(w,w['v'],s[:,2],keys,'full')
        loc=np.flatnonzero(q['level']==1)[0]
        tail=align.search(h.pick(q,slice(loc,None)),bank)
        for k in tail:
            np.testing.assert_allclose(r[k][loc:],tail[k])
        self.assertTrue(q['reset'][loc])

    def test_never_offer_unknown_floor(self):
        w,s,keys,bank,r=report()
        q=samples.sequence(w,w['v'],np.full(len(s),9.),keys,'full')
        a=align.search(q,bank)
        self.assertFalse(a['score'].any())
        self.assertFalse(features.frame(s,w['v'],a)[1].any())

    def test_negative_offsets(self):
        w,s,keys,bank,r=report()
        rows,stats=learn.examples(w,s,r)
        self.assertEqual(stats['marks'],3)
        self.assertEqual(sum(len(q[0]) for q in rows),stats['pairs'])
        for x,y,g,weights in rows:
            self.assertTrue(np.isin(g,[-2.,0.,1.]).all())
            self.assertTrue(((y>=0)&(y<=1)).all())
            self.assertTrue((weights>0).all())


class Decisions(unittest.TestCase):
    def test_odd_floor(self):
        w,s,keys,bank,r=report()
        s[19:,2]=1.
        a=features.expand(s,w['v'],r,r['score'])
        self.assertFalse(a['valid'][19].any())
        self.assertFalse(a['radio'][19])

    def test_no_evidence(self):
        w,s,keys,bank,r=report()
        a=np.zeros_like(r['score'])
        _,views,d=policy.choose(s,w['v'],r,dict(score=a,gain=a))
        self.assertFalse(d['trust'].any())
        for x in views.values():
            np.testing.assert_allclose(x,s)

    def test_independent_veto(self):
        w,s,keys,bank,r=report()
        z=features.xy(s)
        r['z'][:]=z[::2,None]+7.
        r['score'][:]=10.
        k=np.full(r['z'].shape,.9)
        pred=dict(score=k,gain=k)
        valid=np.ones((len(s),1),bool)
        evidence=dict(z=z[:,None],valid=valid,score=valid.astype(float))
        a,views,d=check.solve(s,w['v'],r,pred,evidence)
        self.assertTrue(d['veto'].any())
        self.assertFalse(d['trust'].any())
        np.testing.assert_allclose(views['veto'],s)
        evidence['z']=z[:,None]+7.
        b,u,g=check.solve(s,w['v'],r,pred,evidence)
        self.assertTrue(g['trust'].any())
        self.assertTrue(g['positive'].any())
        self.assertFalse(g['trust'][1::2].any())
        np.testing.assert_allclose(u['confirm'],u['strict'])

    def test_capped_and_causal(self):
        w,s,keys,bank,r=report()
        k=np.where(r['score']>0,.91,0.)
        pred=dict(score=k,gain=k)
        _,views,d=policy.choose(s,w['v'],r,pred)
        n=19
        cut=lambda q:{k:v[:(n+1)//2] for k,v in q.items()}
        _,a,b=policy.choose(s[:n],w['v'][:n],cut(r),cut(pred))
        evaluate.prefix(views,d,a,b,n)
        for screen in views.values():
            np.testing.assert_array_equal(screen[:,2],s[:,2])
            self.assertLessEqual(np.max(abs(np.diff(features.xy(screen)))),1.50001)


class Streaming(unittest.TestCase):
    def test_bad_input(self):
        w,s,keys,bank,r=report()
        engine=online.Tracker(keys,bank,{})
        packets={k:w[k][:1] for k in (*h.PACKET,'selected')}
        with self.assertRaises(ValueError):
            engine.push(0.,.1j,s[0],w['mag'][0],True,packets)
        with self.assertRaises(ValueError):
            engine.push(np.nan,.1j,s[0],w['mag'][0],True,packets)

    def test_rolling_buffer(self):
        w=make(255)
        keys,bank=align.build([w,w],[0,1])
        s=np.c_[np.arange(255)*.4,np.zeros(255),w['f']]
        q=samples.sequence(w,w['v'],s[:,2],keys,'full')
        alignments=align.search(q,bank)
        class Score:
            def predict(self,x):
                return np.full(len(x),.9)
        models={'benefit':Score(),'quality':Score()}
        a=policy.assess(s,w['v'],alignments,models)
        expected=policy.choose(s,w['v'],alignments,a)[1]['value']
        engine=online.Tracker(keys,bank,models)
        shown,_=stream_eval.replay(w,w['v'],s,engine)
        np.testing.assert_allclose(shown,expected,atol=1.e-7,rtol=0)
        self.assertEqual(len(engine.history),201)
        self.assertEqual(len(engine.hits),101)
        self.assertGreater(np.max(abs(shown-s)),1.)


if __name__=='__main__':
    unittest.main()
