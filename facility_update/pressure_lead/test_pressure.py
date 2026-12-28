"""Stream safeguards use toy arrays. Regression checks read only anonymous summaries."""
import unittest
from .candidate import (raw_at,trajectory,lead_features,median_pressure,filter_scores,
                       HERE,read,sha,np)
from .metrics import summary,choose


class Stream(unittest.TestCase):
    def test_median_residual_reference(self):
        h=3.5
        p=1000*np.exp(-np.array([0,3,3,3,0,0])/8434.5)
        fl,ref=trajectory(p,h)
        np.testing.assert_array_equal(fl,[0,1,1,1,0])
        self.assertEqual(ref[0],1000.)
        self.assertLess(ref[1],ref[0])

    def test_only_fresh_samples(self):
        r=np.array([[.25,997],[.75,998],[3.,998.]])
        q,valid=raw_at(np.array([0.,.5,1.,1.25]),r)
        np.testing.assert_array_equal(valid,[False,True,True,False])
        np.testing.assert_array_equal(q,[np.nan,997.,998.,np.nan])

    def test_confirmation_ends_on_stale(self):
        probs=np.array([[.7,.1],[.7,.1],[.3,.1],[.6,.2],[.8,.1],[.1,.7],[.1,.9]])
        valid=np.array([True,True,True,False,True,True,True])
        out=filter_scores(np.zeros(7),probs,valid,.5)
        np.testing.assert_array_equal(out,[0,-1,-1,0,0,0,1])

    def test_level_change_resets_claim(self):
        probs=np.tile([.7,.05],(4,1))
        x=filter_scores([0,0,-1,-1],probs,np.ones(4,bool),.5)
        np.testing.assert_array_equal(x,[0,-1,0,-1])

    def test_prefix_without_future_pressure_or_movement(self):
        t=np.arange(1,41)*.5
        r=np.c_[t,990-.01*t]
        src=dict(t=t,p=median_pressure(r,np.r_[0.,t]),x=np.ones((len(t),54)),
                 turn=t*.01,valid=np.ones(len(t),bool))
        long=lead_features(src,r,3.4)
        src={k:v[:20+int(k=='p')] for k,v in src.items()}
        short=lead_features(src,r[:20],3.4)
        for a,b in zip(long,short,strict=True):np.testing.assert_array_equal(a[:20],b)

    def test_no_clock_identity_feature(self):
        t=np.arange(1,41)*.5
        r=np.c_[t,993-.1*np.sin(t)]
        src=dict(t=t,p=median_pressure(r,np.r_[0.,t]),x=np.ones((len(t),54)),
                 turn=t*.01,valid=np.ones(len(t),bool))
        a=lead_features(src,r,3.4)
        src['t']=t+1000
        r[:,0]+=1000
        b=lead_features(src,r,3.4)
        for x,y in zip(a,b,strict=True):np.testing.assert_array_equal(x,y)

    def test_missing_preserves_denominator(self):
        t=np.array([.5,1.,1.5])
        truth=np.array([[0,0,0,0],[.5,0,0,0],[1.,0,0,1],[1.5,0,0,1]])
        raw=np.array([[0,0,0],[0,0,np.nan],[0,0,1]])
        scores=summary([(t,{'base':raw,'strict':raw,'sensitive':raw},truth)])
        self.assertEqual(choose(scores),('base','strict'))
        self.assertEqual(scores['base']['metrics']['points'],3)
        self.assertEqual(scores['base']['metrics']['floor'],2)
        self.assertEqual(scores['base']['dynamics']['up_missing'],1)
        self.assertEqual(scores['base']['dynamics']['same_missing'],1)


class Frozen(unittest.TestCase):
    def test_factorial_attribution(self):
        from .factorial import audit
        data=np.array([[1,1,8,1,1],[2,1,2,0,0],[4,1,6,0,0],[9,0,3,1,1]])
        report=audit(data)
        self.assertEqual(report['all']['lost_floor'],1)
        self.assertEqual(report['all']['lost_xy'],1)
        self.assertEqual(report['all']['lost_both'],1)
        self.assertEqual(report['first']['gain_both'],1)
        doc=read(HERE/'factorial.json')
        self.assertEqual(doc['signatures']['dev_lock.json'],sha(HERE/'dev_lock.json'))
        allpts=doc['scores']['all']
        self.assertEqual(allpts['full'],allpts['base']+allpts['wins']-allpts['losses'])
        self.assertEqual(allpts['losses'],sum(allpts[k] for k in ('lost_floor','lost_xy','lost_both')))

    def test_seals(self):
        val=read(HERE/'val_lock.json')
        self.assertEqual(sum(x['walks'] for x in val['training']['training'].values()),183)
        self.assertEqual(val['training']['rows'],3480)
        self.assertEqual(val['training']['positive'],76)
        for k,h in val['source'].items():self.assertEqual(sha(HERE/k),h)
        self.assertEqual(sha(HERE/'val_lock.json'),read(HERE/'selection.json')['val_lock'])
        self.assertEqual(sha(HERE/'selection.json'),read(HERE/'dev_lock.json')['decision'])
        self.assertEqual(sha(HERE/'dev_lock.json'),read(HERE/'development.json')['dev_lock'])

    def test_dev_control(self):
        doc=read(HERE/'development.json')
        pick=doc['challenger']
        self.assertEqual(pick,read(HERE/'selection.json')['challenger'])
        main=doc['scores']['interactions']['all']
        self.assertEqual(main['base']['metrics']['hit5'],239)
        self.assertEqual(main['base']['metrics']['floor'],472)
        for arms in doc['scores'].values():
            self.assertEqual(arms['absent']['base'],arms['absent'][pick])
            for rows in arms['all'].values():
                self.assertEqual(rows['metrics']['transition'],39)
                self.assertEqual(rows['metrics']['points'],607)
                self.assertEqual(rows['dynamics']['up']+rows['dynamics']['down'],39)
