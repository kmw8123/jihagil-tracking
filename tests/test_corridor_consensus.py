"""Privacy-preserving checks, no external records needed."""
import unittest
import numpy as np
from corridor_consensus.run import HERE, read, stamp, prior_window, comparison
from corridor_consensus import rank, rank_eval


class CorridorConsensus(unittest.TestCase):
    def test_window_excludes_current_and_future(self):
        a = dict(width=0, debt=0, ess=96)
        b = dict(width=4, debt=4, ess=20)
        row = [a]*20+[b]*12
        self.assertEqual(prior_window(row,20,20,0),dict(full=1,disagree=0,debt=0,resample=0))
        self.assertEqual(prior_window(row,24,20,8),prior_window(row,20,20,0))
        self.assertEqual(prior_window(row,24,8,0),dict(full=1,disagree=1,debt=1,resample=1))
        self.assertEqual(prior_window(row,6,8,0),dict(short=1))
        row[18] = None
        self.assertEqual(prior_window(row,20,8,0),dict(gap=1))

    def test_development_only(self):
        for name,lock in [('report.json','lock.json'),('rank.json','rank-lock.json')]:
            report = read(HERE/name)
            self.assertTrue(report['reusedDevelopment'])
            self.assertFalse(report['adopted'] or report['fieldVerified'] or report['testOpened'])
            self.assertEqual(stamp(HERE/lock),report['lock'])
            for f,h in read(HERE/lock)['inputs'].items():
                self.assertEqual(stamp(HERE/f),h)
            for a in report['arms'].values():
                v = a['display']
                self.assertEqual((v['frames'],v['marks'],v['trips']), (11932,1034,64))
                self.assertEqual(v['episodes']-v['recovered'],v['trips']-v['ends'])
                self.assertEqual(v['fast']+v['missing']+v.get('missingFrames',0),0)
                self.assertLessEqual(v['hit3'],v['hit5'])

    def test_stage_coverage(self):
        report = read(HERE/'report.json')
        arms = report['arms']
        self.assertEqual(report['passed'],comparison(arms))
        groups = report['groups']
        self.assertEqual([groups[k]['marks'] for k in ('correct','uncovered','choice','display','missing')],
                         [1005,12,8,9,0])
        self.assertEqual(sum(v.get('centerHit',0) for v in groups.values()),arms['group0']['display']['hit5'])
        for group in groups.values():
            self.assertLessEqual(group.get('bothOtherHit',0),group.get('otherHit',0))
            self.assertLessEqual(group.get('otherHit',0),group['marks'])
        for w in report['signals'].values():
            nums = {k:v['gap']+v['short']+v['full'] for k,v in w.items()}
            self.assertEqual(nums,dict(onset=12,recovery=10,retained=995,continued=17))
            for v in w.values():
                self.assertLessEqual(max(v[k] for k in ('resample','debt','disagree')),v['full'])

    def test_coverage_does_not_count_more_particles_as_more_walks(self):
        arms = read(HERE/'report.json')['arms']
        self.assertEqual([arms['unit'+str(i)]['display']['hit5'] for i in range(3)],[1005,999,988])
        for i, panel in enumerate(('group0','group1','group2','nine')):
            a = arms[panel]
            b = arms['unit'+str((i%3)*3)]
            delta = a['pairedFirst']
            self.assertEqual(sum(delta[k] for k in ('improved','stable','worse')),64)
            for key in ('3','5'):
                self.assertEqual(delta[key]['gained']-delta[key]['lost'],
                                 a['display']['hit'+key]-b['display']['hit'+key])

    def test_separate_out_of_fold_pace(self):
        fit = read(HERE/'rank-lock.json')['fit']
        self.assertEqual((fit['features'],len(fit['folds'])),(rank.WIDTH,5))
        self.assertEqual(sum(v['omitted'] for v in fit['folds']),42)
        for v in fit['folds']:
            self.assertEqual(v['train']+v['omitted'],42)
            self.assertNotEqual(v['pace'],fit['pace'])
        n = fit['counts']
        self.assertEqual(n['walks'],42)
        self.assertLessEqual(n['usable'],n['marks'])
        self.assertEqual(n['pairs'],sum(n[k] for k in ('positive','neutral','negative')))

    def test_distance_to_disk_respects_parallel_corridors(self):
        from graph_walker import beam,display
        from corridor_consensus.reach import Reach
        coords = [(0,0),(10,0),(10,.5),(0,.5),(8,8),(9,8)]
        net = beam.Network(dict(nodes=[dict(id=i,position=p) for i,p in enumerate(coords)],
                                edges=[dict(source=a,target=b) for a,b in [(0,1),(1,2),(2,3),(4,5)]]),1.)
        g = display.Paths(net)
        d = Reach(g,np.array([0.,.5]),.1)
        self.assertAlmostEqual(d.minimum((0,0)),20.4)
        self.assertAlmostEqual(d.minimum((1,10)),20.4)
        self.assertAlmostEqual(d.minimum((5,0)),0)
        self.assertTrue(np.isinf(d.minimum((6,0))))
        tangent = Reach(g,np.array([4.,1.]),1.)
        self.assertAlmostEqual(tangent.minimum((0,0)),4.)
        with self.assertRaises(ValueError):
            Reach(g,np.zeros(2),-1.)

    def test_retroactive_bounds_do_not_become_a_score(self):
        study = read(HERE/'reach.json')
        self.assertTrue(study['postHoc'] and study['usesScoringLabels'])
        self.assertFalse(study['deployable'] or study['fieldVerified'])
        self.assertEqual(study['lock'],stamp(HERE/'reach-lock.json'))
        for p,h in read(HERE/'reach-lock.json')['files'].items():
            self.assertEqual(h,stamp(HERE/p))
        for r,counts in study['horizons'].items():
            self.assertEqual(counts['hit']+counts['misses']+counts['missing'],1034)
            self.assertEqual(counts['hit'],read(HERE/'rank.json')['arms']['base']['display']['hit'+r])
            cumulative = 0
            for h in ('1','4','8','20'):
                cumulative += counts['first'+h]
                self.assertEqual(cumulative,counts['reached'+h])
            self.assertEqual(cumulative+counts['over5s'],counts['misses'])
            self.assertLessEqual(counts['oneStepCandidate'],counts['reached1'])

    def test_map_entry_and_transition_are_separate(self):
        d = read(HERE/'pc.json')
        self.assertTrue(d['synthetic'])
        self.assertFalse(d['deployed'] or d['fieldVerified'] or d['motion']['passed'])
        self.assertEqual(d['disconnected'],14)
        for k in ['initial','strict']:
            m = d[k]
            self.assertEqual([m['origins'],m['fixedTests'],m['prior']],[102,408,397])
            self.assertEqual(m['trials'],144*m['positions'])
            self.assertEqual(m['short']+m['returnMm'],0)
            self.assertEqual(m['normal']['passed']+m['elevator']['passed'],68)
        self.assertGreater(d['initial']['candidateSeoul']['blocked'],d['initial']['priorSeoul']['blocked'])
        self.assertLess(d['strict']['candidateSeoul']['blocked'],d['strict']['priorSeoul']['blocked'])
        land = d['landings']
        self.assertEqual(land['audit'],sum(land['reasons'].values()))
        self.assertEqual(land['strictRemaining102'],land['both']+44)
        self.assertEqual(land['gate'],land['arrivals'])
        self.assertEqual(land['events'],1454)
        nav = read(HERE/'navigation.json')
        self.assertFalse(nav['fieldVerified'] or nav['deployable'])
        self.assertEqual(nav['after']['firstHalf'],nav['changed']*nav['commands'])
        self.assertEqual(nav['after']['attempts'],nav['before']['attempts'])
        self.assertLess(nav['after']['held'],nav['before']['held'])
        self.assertLessEqual(nav['after']['liftPeakMm'],65)
        all_controls = read(HERE/'navigation40.json')
        self.assertEqual((all_controls['changed'],all_controls['controls']),(25,15))
        self.assertEqual(all_controls['after']['firstHalf'],25*128)
        self.assertEqual(all_controls['before']['stuck']+all_controls['after']['stuck'],0)
        self.assertLessEqual(all_controls['after']['liftPeakMm'],65)
        self.assertEqual(land['both'],land['audit']-land['reasons']['terminal']-land['reasons']['surfaceRule'])

    def test_simulator_support_and_display_breakdown(self):
        motion = read(HERE/'pc.json')['motion']
        self.assertEqual(len(motion['conditions']),5)
        for arm in motion['conditions'].values():
            a = arm['candidate']
            self.assertEqual(a['n'],a['hit5']+a['missing']+a['wrongDeck']+a['far'])
            self.assertEqual(a['loss']-a['recovered'],204-a['last'])
        f = motion['failures']
        self.assertEqual(f['n'],f['noPost5']+sum(motion['supported'].values()))
        self.assertEqual(61619,f['n']+motion['conditions']['joint']['previous']['hit5'])
        for kind in motion['events'].values():
            for k,v in kind['hit'].items():
                self.assertEqual(v,kind['withSupport'][k]+kind['withoutSupport'][k])

    def test_utility_boundary(self):
        np.testing.assert_allclose(rank.loss(np.array([0.,3.,5.,7.,15.])),[0.,.3,1.5,3.7,4.])

    def test_decisions_require_persistence_and_connected_steps(self):
        class Path:
            def nearest(self,origin):
                return (0,0.)
            def position(self,e,u):
                return np.array([u,0.])
            def move(self,start,end,budget):
                dist = end[1]-start[1]
                return (0,start[1]+np.clip(dist,-budget,budget)),abs(dist)
        choice = rank.Option(True, True, (0,0.), [], None)
        stop = rank.Option(False, True, (0,0.), [], None)
        gap = rank.Option(False, False, (0,0.), [], None)
        frames = [choice,choice,stop,choice,choice,gap,choice,choice]
        goals = [((0,g),.26) for g in (5.,5.,5.,5.,8.,8.,8.,9.)]
        shown,_,active,counters = rank.screen(Path(),None,frames,goals,'stable')
        self.assertEqual(active.tolist(),[False,True,False,False,False,False,False,True])
        self.assertEqual((counters['fast'],counters['missingFrames']),(0,1))
        self.assertTrue(np.isnan(shown[5]).all())
        self.assertEqual(shown[1,0],.75)
        np.testing.assert_array_equal(shown[1],shown[2])
        with self.assertRaises(ValueError):
            rank.screen(Path(),None,frames,goals,'unknown')

    def test_ranking_preserves_actual_baseline_and_scores(self):
        report = read(HERE/'rank.json')
        b = report['arms']['base']['display']
        self.assertEqual([b[k] for k in ('hit3','hit5','ends','afterHit','episodes')],[886,1004,64,130,12])
        self.assertEqual(report['passed'],rank_eval.eligible(report['arms']['stable']['display'],b))
        for k,a in report['arms'].items():
            v = report['audit'][k]
            self.assertEqual(v['marks'],1034)
            for n in ('3','5'):
                self.assertEqual(v['success'+n],a['display']['hit'+n])
                self.assertEqual(v['gain'+n]-v['lost'+n],v['success'+n]-b['hit'+n])
                self.assertEqual(v['target'+n]+v['choiceLoss'+n],v['reachableTarget'+n])
                self.assertLessEqual(v['targetGain'+n],v['alternativeGain'+n])
