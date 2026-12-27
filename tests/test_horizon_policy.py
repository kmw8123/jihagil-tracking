"""Reproducible tests use only tiny toy corridors and anonymous totals."""
import unittest
import numpy as np
from graph_walker import beam,display,data
from corridor_consensus.rank import Option
from horizon_policy import policy,fit,trial
from horizon_policy.pace import HERE,read,stamp,NumericPace


class Action(unittest.TestCase):
    def setUp(self):
        doc=dict(nodes=[dict(id=i,position=c) for i,c in enumerate([
            [0,0],[1,0],[5,0],[1,3],[6,2],[7,2]])],
            edges=[dict(source=i,target=j) for i,j in [(0,1),(1,2),(1,3),(4,5)]])
        self.paths=display.Paths(beam.Network(doc,1.))
        self.start=(0,0.)
        self.origin=np.array([0.,0.])
        self.frames=[Option(True,True,(0,.1),[(2,1.)],np.zeros((1,28))) for i in range(8)]
        self.speed=np.full(8,1.)
        self.yaw=np.zeros(8)
        self.ranked=[((2,1.),.26)]+[(None,0.)]*7

    def play(self,name='four'):
        past,_=policy.shadow(self.paths,self.origin,self.frames)
        return policy.replay(self.paths,self.frames,past,self.ranked,self.yaw,self.speed,name)

    def test_no_future_turn_or_invented_link(self):
        e,u=policy.project(self.paths,(0,.75),0.,.5)
        self.assertEqual(e,2)
        self.assertAlmostEqual(u,.25)
        self.assertEqual(policy.project(self.paths,(0,.75),np.pi/2,.5),(3,.25))
        self.assertEqual(policy.project(self.paths,(0,.75),np.pi,.5),(0,1.))
        self.assertEqual(policy.project(self.paths,(2,3.9),0.,.5),(2,4.))
        with self.assertRaises(ValueError):
            policy.move(self.paths,(0,0.),(6,.25))

    def test_action_cannot_teleport(self):
        shown,changed,stats=self.play()
        np.testing.assert_array_equal(changed,[1,1,1,1,0,0,0,0])
        self.assertTrue(np.all(np.linalg.norm(np.diff(np.vstack([self.origin,shown]),axis=0),axis=1)<=.75+1.e-7))
        self.assertEqual((stats['starts'],stats['affected'],stats['completed']),(1,4,1))
        self.assertEqual(sum(self.play('one')[1]),1)
        self.assertFalse(self.play('base')[1].any())
        self.ranked[0]=((2,1.),.249999)
        self.assertFalse(self.play()[1].any())
        self.assertTrue(self.play('positive')[1][0])

    def test_gap_stop_and_turn_cancel(self):
        self.frames[1].moving=False
        shown,flag,stats=self.play()
        self.assertEqual(stats['aborted'],1)
        self.assertEqual(sum(flag),1)
        np.testing.assert_array_equal(shown[1],shown[0])
        self.frames[1].moving=True
        self.frames[1].valid=False
        displayed,flag,c=self.play()
        self.assertTrue(np.isnan(displayed[1]).all())
        self.assertEqual((c['missingFrames'],c['aborted']),(1,1))
        self.frames[1].valid=True
        self.yaw[2]=np.pi/2
        self.assertEqual(sum(self.play()[1]),2)

    def test_realized_training_endpoint_agrees_with_display(self):
        for yaw in (0.,np.pi/2):
            self.yaw[2]=yaw
            end=fit.outcome(self.paths,self.frames,0,(2,1.),self.yaw,self.speed,self.start)
            np.testing.assert_allclose(end,self.play()[0][3])
        self.ranked[6]=((2,1.),.5)
        self.assertEqual(self.play()[2]['truncated'],1)

    def test_previous_motion_is_bounded(self):
        self.ranked=[((2,1.),.9)]*8
        _,flags,stats=self.play()
        self.assertFalse(flags[4])
        self.assertGreater(stats['withheld'],0)
        a,g=policy.shadow(self.paths,self.origin,self.frames)
        self.assertEqual(len(a),9)
        before=policy.describe(self.paths,self.frames[3],3,self.yaw,self.speed,g)
        self.yaw[4:]=np.pi/2
        self.speed[4:]=.2
        g[4:]=4.
        after=policy.describe(self.paths,self.frames[3],3,self.yaw,self.speed,g)
        np.testing.assert_array_equal(before,after)

    def test_label_clock_ends_at_latest_available_tick(self):
        base,g=policy.shadow(self.paths,self.origin,self.frames)
        xs=[np.full((1,policy.WIDTH),i) for i in range(8)]
        t=.25*np.arange(1,9)
        truth=data.Label(np.array([.9,1.24,2.28]),np.array([[1.,0.],[1.,0.],[1.,0.]]),np.ones(3,bool))
        rows=list(fit.pairs(self.paths,(self.frames,base,xs),t,self.yaw,self.speed,truth))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0][0][0,0],0)
        self.frames[2].valid=False
        self.assertEqual(list(fit.pairs(self.paths,(self.frames,base,xs),t,self.yaw,self.speed,truth)),[])

    def test_numeric_tree(self):
        tree=np.array([[1,2,0,1.,0.],[-1,-1,-2,-2.,1.],[-1,-1,-2,-2.,2.]])
        reg=NumericPace([tree]*96)
        x=np.ones((2,24));x[1,0]=1.5
        np.testing.assert_array_equal(reg.predict(x),[1.,2.])
        x[0,0]=np.nan
        with self.assertRaises(ValueError):
            reg.predict(x)


class Magnetic(unittest.TestCase):
    def test_rotation_and_prefix(self):
        from horizon_policy.magnetic import cues
        t=np.arange(301)/100.
        def vector(x,y,z):
            return np.column_stack([t,np.tile([x,y,z],(len(t),1))])
        m,g=vector(3.,4.,-12.),vector(0.,0.,9.81)
        a=cues(m,g,[2.24])
        np.testing.assert_allclose(a,np.tile([13.,-12.,5.],(1,4,1)))
        np.testing.assert_allclose(a,cues(vector(-12.,3.,4.),vector(9.81,0.,0.),[2.24]))
        np.testing.assert_array_equal(a,cues(m[:201],g[:201],[2.24]))
        self.assertTrue(np.isnan(cues(m,g[:10],[2.24])).all())

    def test_pairing(self):
        from horizon_policy.magnetic import compare,evaluate,select
        q=np.array([0.,0.])
        r=np.array([[1.,0.],[5.,0.],[15.,0.]])
        self.assertEqual(select(q,r),(0,2))
        self.assertIsNone(select(q,r[:2]))
        self.assertEqual(compare(q,r[:2]),'correct')
        self.assertEqual(compare(q,r[[2,1]]),'wrong')
        self.assertEqual(compare(q,r[[0,0]]),'tie')
        self.assertEqual(compare(q,np.full((2,2),np.nan)),'missing')
        a=(1,r,np.ones((3,4,3)),np.ones((3,2)))
        d=evaluate([a,a])
        self.assertEqual(d['metrics'],{})
        self.assertEqual(dict(d['counts']),dict(walks=2,markers=6))

    def test_locked_totals(self):
        s=read(HERE/'cue.json')
        self.assertTrue(s['trainingOnly'] and s['usesLabelsToPair'])
        self.assertFalse(s['fieldVerified'] or s['deployable'])
        self.assertEqual(s['freeze'],stamp(HERE/'cue-lock.json'))
        for k,v in read(HERE/'cue-lock.json').items():
            self.assertEqual(v,stamp(HERE/k))
        self.assertEqual(s['counts'],dict(walks=42,markers=921,pairs=9035,eligible=908))
        for m in s['metrics'].values():
            for k in ['comparisons','correct','tie','wrong','missing']:
                self.assertEqual(sum(m[g][k] for g in ['similar','opposite','other']),m['all'][k])
            for g in m.values():
                self.assertEqual(sum(g[k] for k in ['correct','wrong','tie','missing']),g['comparisons'])
            self.assertEqual(m['all']['comparisons'],9035)
            self.assertLess(m['all']['allPercent'],m['all']['eligiblePercent'])


class Offline(unittest.TestCase):
    def test_replay_not_field(self):
        p=read(HERE/'pc.json')
        self.assertTrue(p['synthetic'])
        self.assertFalse(p['fieldVerified'] or p['deployed'])
        entry=p['entry']
        self.assertEqual([entry['fixed'][k]['missed'] for k in ['original','strict','checked']],[11,8,4])
        self.assertEqual(entry['replay']['menus'],entry['replay']['paid'])
        self.assertEqual(entry['probe']['After']['short'],0)
        self.assertEqual([r['After']['stuck'] for r in entry['random']],[0,0])
        landing=p['landing']
        self.assertEqual(landing['carriedForward']['after'],sum(landing['residual'].values()))
        self.assertEqual(landing['five']['ordinaryRides'],0)
        self.assertEqual(landing['five']['newUnconfirmedVisits'],6046)

    def test_non_counts_refused(self):
        from horizon_policy.pc import numbers
        for value in [True,-1,3.5,'4',None]:
            with self.assertRaises(ValueError):
                numbers(dict(steps=value),'steps')

    def test_reader_geometry_not_accessibility(self):
        d=read(HERE/'pc.json')['reader']
        self.assertEqual((d['verifiedAdded'],d['geometries']),(0,1))
        self.assertEqual([r['priorWithoutCollision'] for r in d['rows']],[4,0,0,0,0,0,0])
        self.assertEqual([r['arrived'] for r in d['rows']],[4,4,4,0,0,0,0])
        self.assertEqual(d['baseline']['registeredUnchanged'],15)


class Results(unittest.TestCase):
    def test_known_training_only(self):
        meta=read(HERE/'pace-lock.json')
        old=read(HERE/'../corridor_consensus/rank-lock.json')['fit']
        self.assertEqual(stamp(HERE/'pace.py'),meta['source'])
        self.assertEqual([a['forest'] for a in meta['packs']],[f['pace'] for f in old['folds']]+[old['pace']])
        self.assertEqual(sum(42-r['trainingWalks'] for r in meta['packs'][:5]),42)
        self.assertGreater(min(r['parityFrames'] for r in meta['packs']),0)
        lock=read(HERE/'lock.json')
        self.assertEqual(lock['version'],fit.version())
        n=lock['training']
        self.assertEqual((lock['features'],n['walks'],n['markers']),(38,42,921))
        self.assertEqual(n['pairs'],n['positive']+n['neutral']+n['negative'])
        self.assertLessEqual(n['usable'],n['markers'])

    def test_reference_and_pairing(self):
        d=read(HERE/'report.json')
        self.assertTrue(d['reusedDevelopment'])
        self.assertFalse(d['testOpened'] or d['fieldVerified'] or d['adopted'])
        self.assertEqual(stamp(HERE/'lock.json'),d['lock'])
        b=d['arms']['base']['display']
        self.assertEqual([b[x] for x in ('hit3','hit5','ends','episodes','recovered')],[886,1004,64,12,12])
        self.assertEqual(d['passed'],trial.eligible(d['arms']['four']['display'],b))
        for name,row in d['arms'].items():
            s=row['display']
            self.assertEqual((s['trips'],s['frames'],s['marks']),(64,11932,1034))
            self.assertEqual(s['episodes']-s['recovered'],64-s['ends'])
            self.assertEqual(s['starts'],s['completed']+s['aborted']+s['truncated'])
            self.assertEqual(s['fast']+s['missingFrames']+s['missing'],0)
            self.assertLessEqual(s['affected'],4*s['starts'])
            self.assertEqual(sum(v['marks'] for v in d['changes'][name].values()),1034)
            for k in ('3','5'):
                c=row['paired'][k]
                self.assertEqual(s['hit'+k]-b['hit'+k],c['gained']-c['lost'])
                for v in d['changes'][name].values():
                    self.assertEqual(sum(v.get(l+k,0) for l in ('kept','gain','lost','neither')),v['marks'])
