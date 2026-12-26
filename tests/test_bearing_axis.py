"""Recheck archived counts and invariants without opening any original walk."""
import unittest
from types import SimpleNamespace
import numpy as np
from bearing_axis import walks, connected
from lift_inertial.review import stamp, read
from graph_walker import dev

ROOT=walks.HERE

class Reading(unittest.TestCase):
    def test_missing_is_failure_and_future_does_not_fill(self):
        t=np.asarray([.25,.5,.75])
        gt=SimpleNamespace(time=np.asarray([.1,.25,.49,.5,.75,1.1]),points=np.zeros((6,2)),use=np.ones(6,dtype=bool))
        s=np.asarray([[1.,0.],[np.nan,np.nan],[5.,0.]])
        d,h=walks.distances(t,np.zeros(2),s,gt)
        np.testing.assert_allclose(d,[np.nan,1.,1.,np.nan,6.,np.nan])
        np.testing.assert_allclose(connected.compare(t,np.asarray([[1.,0.],[np.nan,np.nan],[6.,0.]]),gt),d)
        v=walks.report([(d,h)])
        self.assertEqual((v['marks'],v['hit5'],v['missing'],v['end5']),(6,2,3,0))
        self.assertIsNone(v['azimuthMedianDeg'])

    def test_do_not_drop_short_or_failed_walk(self):
        ok=(np.zeros(10),None)
        bad=(np.asarray([np.nan]),None)
        pair=walks.paired([ok,bad],[ok,(np.ones(1),None)])
        self.assertEqual((pair['improved'],pair['stable'],pair['worse']),(1,1,0))
        self.assertEqual(walks.paired([bad],[bad])['walkBootstrapPoints'],[0.,0.])
        with self.assertRaises(ValueError):
            walks.paired([ok,bad],[ok])

    def test_held_out_area_cannot_enter_axis_builder(self):
        with self.assertRaises((ValueError,AssertionError,RuntimeError)):
            walks.map_vectors(3)

    def test_speed_lock(self):
        freeze=read(ROOT/'freeze.json')
        self.assertEqual(freeze['version'],walks.version())
        self.assertEqual(freeze['prior'],stamp(dev.HERE/'freeze.json'))
        self.assertEqual(freeze['full'],read(dev.HERE/'freeze.json')['weights'])
        self.assertTrue(freeze['trainingOnly'])
        self.assertEqual(len(set(freeze['folds']+[freeze['full']])),6)

    def test_validation_breakdown(self):
        raw=read(ROOT/'walks.json')
        self.assertEqual(raw['frozen'],stamp(ROOT/'freeze.json'))
        group=read(ROOT/'connected.json')
        for doc in (raw,group):
            self.assertTrue(doc['reusedDevelopment'])
            self.assertFalse(doc['testOpened'] or doc['fieldVerified'] or doc['stationTracks'])
        for key,n,m in [('trainByFold',42,921),('validation',64,1034)]:
            area=raw[key]
            self.assertEqual(area['walks'],n)
            for name in ['natural','plus3','minus3']:
                s=area['scenarios'][name]
                self.assertEqual(sum(s['change'][k] for k in ['improved','stable','worse']),n)
                self.assertEqual(s['original']['missing'],s['adjusted']['missing'])
                for result in (s['original'],s['adjusted']):
                    self.assertEqual(result['marks'],m)
                    self.assertLessEqual(result['hit3'],result['hit5'])
                    self.assertLessEqual(result['hit5']+result['missing'],m)
        self.assertTrue(raw['keep'])
        natural=raw['validation']['scenarios']['natural']
        self.assertEqual([(r['hit3'],r['hit5']) for r in (natural['original'],natural['adjusted'])],
                         [(570,853),(602,874)])
        self.assertLess(natural['change']['walkBootstrapPoints'][0],0)

    def test_stronger_control_has_no_gain(self):
        g=read(ROOT/'connected.json')
        for key,path in [('script','connected.py'),('plan','CONNECTED.md'),('raw','walks.json')]:
            self.assertEqual(g[key],stamp(ROOT/path))
        self.assertEqual(g['prior'],stamp(dev.HERE/'seal.json'))
        self.assertEqual(g['choice'],read(dev.HERE/'seal.json')['choice'])
        prev=read(dev.HERE/'follow.json')['scores']['2'][g['choice']]
        for name in ['hit3','hit5','missing','marks','fast','unlinked','ends']:
            self.assertEqual(g['original'][name],prev[name])
        self.assertEqual(g['adjusted']['hit5'],g['original']['hit5'])
        self.assertLess(g['adjusted']['hit3'],g['original']['hit3'])
        self.assertFalse(g['keep'])

    def test_cross_track_is_separate_from_progress(self):
        from bearing_axis import diagnose
        label=SimpleNamespace(time=np.array([1.,10.,20.,40.,70.]),
            points=np.array([[0.,0.],[1.,0.],[2.,0.],[2.,1.],[2.,1.1]]),use=np.ones(5,dtype=bool))
        a=np.array([[0.,0.],[6.,0.],[-6.,2.],[6.,-1.],[7.,-2.]])
        b=a.copy()
        b[0]=np.nan
        b[1]=0.
        d=diagnose.tabulate([(0,label,(a,b))])['5']
        self.assertEqual(d['joint'],dict(loss=1,gain=1,both=0,neither=3))
        self.assertEqual(d['original']['errors'],dict(unclear=1,missing=0,ahead=1,behind=1,cross=1))
        self.assertEqual(d['adjusted']['errors']['missing'],1)
        self.assertEqual(d['adjusted']['walks'],1)
        self.assertEqual([v['marks'] for v in d['adjusted']['seconds']],[3,1,1])

    def test_diagnostic_does_not_change_totals(self):
        g=read(ROOT/'connected.json')
        diag=read(ROOT/'diagnosis.json')
        self.assertTrue(diag['postHoc'] and diag['reusedDevelopment'])
        for key,path in [('script','diagnose.py'),('plan','DIAGNOSIS.md'),('input','connected.json')]:
            self.assertEqual(diag[key],stamp(ROOT/path))
        for k,d in diag['counts'].items():
            for arm,change in [('original','loss'),('adjusted','gain')]:
                self.assertEqual(g[arm]['hit'+k],d['joint'][change]+d['joint']['both'])
                self.assertEqual(sum(d[arm]['errors'].values()),sum(b['fail'] for b in d[arm]['seconds']))
                self.assertEqual(sum(b['marks'] for b in d[arm]['seconds']),g[arm]['marks'])

    def test_station_stress(self):
        for report in ['station','competition']:
            sim=read(ROOT/(report+'.json'))
            self.assertTrue(sim['syntheticOnly'])
            self.assertEqual((sim['stations'],sim['menus'],sim['stationTracks']),(102,204,0))
            self.assertEqual(sim['method'],stamp(ROOT/'bias.mjs'))
            self.assertEqual(sim['script'],stamp(ROOT/(report+'.mjs')))
            if report=='competition':
                self.assertEqual(sim['plan'],stamp(ROOT/'COMPETE.md'))
                self.assertEqual(sim['guard'],stamp(ROOT/'guard.mjs'))
            res=sim['results']
            for case,values in res.items():
                self.assertEqual((values['expected'],values['total']),(167,46487))
                self.assertLessEqual(values['hit3'],values['hit5'])
                self.assertLessEqual(values['hit5']+values['miss'],values['total'])
                self.assertLessEqual(values['correct'],values['expected'])
                if case.startswith('interrupted_'):
                    self.assertGreater(values['miss'],res['zero_'+case.split('_')[-1]]['miss'])
            if report=='station':
                self.assertLess(res['zero_corrected']['correct'],res['zero_adjusted']['correct'])
                self.assertFalse(sim['keep'])
            else:
                self.assertEqual(res['zero_adjusted']['correct'],167)
                accept=True
                for name in ['zero','positive','negative','varied']:
                    old=res[name+'_adjusted']
                    new=res[name+'_guarded']
                    accept &= new['extra']<=old['extra'] and all(new[k]>=old[k]+int(name!='zero') for k in ('correct','hit5'))
                self.assertEqual(sim['keep'],accept)
