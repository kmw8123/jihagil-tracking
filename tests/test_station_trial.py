"""Artificial equatorial fixtures only. No recorded traces and no saved reports."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from station_trial import Invalid,digest,parse,evaluate,inventory
from station_trial.__main__ import main

A,B = 'st-0222','st-0208'


def pin(doc):
    survey,plan,pred,obs,review = (doc[k] for k in ('survey','plan','predictions','observations','review'))
    plan['survey_sha256'] = digest(survey)
    pred['plan_sha256'] = digest(plan)
    obs['predictions_sha256'] = digest(pred)
    review['stations_sha256'] = digest(doc['station_ids'])
    review['observations_sha256'] = digest(obs)
    return doc


def fixture(n=3):
    # Mock the field schema only inside assertions. Locations are fabricated.
    points = [dict(station=A,point='p'+str(i),latitude=0.,longitude=.0001*i,
                   floor=int(i>1),uncertainty_m=.2) for i in range(n+1)]
    survey = dict(source='independent_survey',method='total_station',crs='WGS84',
                  report_sha256=digest(111),points=points)
    marks = [dict(point=p['point'],carry='pocket' if i%2 else 'hand',motion='walk',
                  facility='stairs' if i==1 else 'walk',phase='recovered' if i==1 else 'off_route',
                  stage='landing' if i==1 else 'pass') for i,p in enumerate(points[1:])]
    sessions = [dict(session='private_'+r,participant='who_'+r,station=A,device='phone_'+r,
                     route='route_'+r,split=r,signals_sha256=digest(r))
                for r in ('train','validation','test')]
    sessions[-1].update(start='p0',marks=marks)
    plan = dict(kind='field',model_sha256=digest('model'),sessions=sessions)
    frames = [dict(available_ms=i*1000+250,sensor_ms=i*1000+245,status='confirmed',station=A,
                   floor=p['floor'],latitude=0.,longitude=p['longitude']+.00001,
                   facility='walk',phase='off_route') for i,p in enumerate(points[1:],1)]
    pred = dict(source='sealed_output',model_sha256=plan['model_sha256'],
                sessions=[dict(session='private_test',samples=frames)])
    sync = [dict(observer_ms=t,device_ms=t+250) for t in [0,n*500,n*1000]]
    obs = dict(source='independent_observer',sessions=[dict(session='private_test',sync=sync,
                visits=[dict(index=i,observer_ms=i*1000) for i in range(n+1)])])
    review = dict(source='external_review',independent=True,attestation_sha256=digest(222),
                  app_nodes=[dict(station=A,latitude=0.,longitude=.003)])
    return pin(dict(station_ids=[A],plan=plan,survey=survey,predictions=pred,observations=obs,review=review))


def run(doc):
    return evaluate(**pin(doc))['per_station'][A]


class StationTrial(unittest.TestCase):
    def test_catalogue_is_not_an_achievement(self):
        result = inventory([A,B])
        self.assertEqual(result['stations_met'],0)
        self.assertIsNone(result['per_station'][B]['joint5_pct'])
        self.assertFalse(result['all_stations_met'])
        doc = fixture()
        doc['station_ids'].append(B)
        trial = evaluate(**pin(doc))
        self.assertEqual(trial['per_station'][B]['status'],'no_test')
        self.assertEqual(trial['per_station'][A]['status'],'met')
        self.assertFalse(trial['all_stations_met'])
        for bad in ([],[A,A],['gangnam'],['l1-st-1919']):
            with self.assertRaises(Invalid):
                inventory(bad)

    def test_different_station_floor_distance_and_classes(self):
        d = fixture(5)
        x = d['predictions']['sessions'][0]['samples']
        x[0]['station'] = B
        x[1]['floor'] = 0
        x[2]['longitude'] += .00003  # about 4.45m from the independent reference
        x[3]['longitude'] += .00006  # about 7.79m
        out = run(d)
        self.assertEqual([out[k] for k in ('references','station_hits','floor_hits','joint3','joint5')],
                         [5,4,3,1,2])
        self.assertEqual([out['reasons'][k] for k in ('wrong_station','wrong_floor','over5')],[1,1,1])
        self.assertEqual([out[k] for k in ('wrong_floor_only','wrong_horizontal_only','wrong_both')],[1,1,0])
        self.assertEqual(out['distance_count'],4)
        self.assertTrue(7.7<out['horizontal_p90_m']<7.9)
        self.assertNotIn('distances',str(out))
        self.assertEqual(out['groups']['transition']['first']['references'],1)
        self.assertEqual(out['groups']['phase']['recovered']['phase_hits'],0)
        self.assertEqual(out['groups']['carry_motion']['hand/walk']['references'],3)
        self.assertEqual(out['groups']['facility_stage']['stairs/landing']['references'],1)
        self.assertEqual(out['hold_start_joint5'],0)

    def test_exact_threshold_and_no_future_read(self):
        d = fixture(20)
        x = d['predictions']['sessions'][0]['samples']
        x[0].update(available_ms=1251)
        result = run(d)
        self.assertEqual(result['reasons']['no_prediction'],1)
        self.assertEqual(result['joint5_pct'],95.)
        self.assertTrue(result['target_met'])
        x[1].update(sensor_ms=1749)
        self.assertTrue(run(d)['target_met'])
        x[1].update(sensor_ms=1748)
        self.assertFalse(run(d)['target_met'])
        x[1].update(sensor_ms=2251)
        with self.assertRaises(Invalid):
            run(d)

    def test_unknown_latest_no_earlier_fallback(self):
        d = fixture()
        x = d['predictions']['sessions'][0]['samples']
        x[0].update(available_ms=1248)
        x.insert(1,dict(available_ms=1250,status='unconfirmed'))
        x[2] = dict(available_ms=2250,status='no_fix')
        d['observations']['sessions'][0]['visits'].pop()
        out = run(d)
        self.assertEqual(out['references'],3)
        self.assertEqual(out['joint5'],0)
        self.assertEqual([out['reasons'][k] for k in ('unconfirmed','no_fix','missing_visit')],[1,1,1])
        d['observations']['sessions'] = []
        self.assertEqual(run(d)['reasons']['missing_visit'],3)
        d = fixture()
        d['predictions']['sessions'] = []
        self.assertEqual(run(d)['reasons']['no_prediction'],3)
        d = fixture()
        d['survey']['points'].pop()
        self.assertEqual(run(d)['reasons']['missing_reference'],1)

    def test_sync_drift_inside_residual_and_bracketing(self):
        doc = fixture()
        s = doc['observations']['sessions'][0]['sync']
        s[1]['device_ms'] += 101
        self.assertEqual(run(doc)['reasons']['clock_invalid'],3)
        s[1]['device_ms'] -= 101
        s[2]['device_ms'] += 4
        self.assertEqual(run(doc)['reasons']['clock_invalid'],3)
        s[2].update(observer_ms=2999,device_ms=3249)
        self.assertEqual(run(doc)['reasons']['clock_invalid'],1)
        s.pop()
        self.assertEqual(run(doc)['reasons']['clock_invalid'],3)
        doc = fixture()
        for a in doc['observations']['sessions'][0]['sync']:
            a['device_ms'] += a['observer_ms']//1000
        self.assertTrue(run(doc)['target_met'])

    def test_role_and_repeated_stream(self):
        for axis in ('session','participant','device','route','signals_sha256'):
            doc = fixture()
            sessions = doc['plan']['sessions']
            sessions[2][axis] = sessions[0][axis]
            with self.assertRaises(Invalid):
                run(doc)
        doc = fixture()
        doc['plan']['sessions'].pop(0)
        self.assertIn('split_manifest_incomplete',run(doc)['blockers'])

    def test_provenance_identity_and_copy(self):
        d = fixture()
        d['plan']['kind'] = 'synthetic'
        self.assertFalse(run(d)['target_met'])
        d = fixture()
        d.pop('review')
        self.assertFalse(evaluate(**d)['all_stations_met'])
        for source in ('map_node','gps','prediction','survey_wgs84'):
            d = fixture()
            d['survey']['source'] = source
            with self.assertRaises(Invalid):
                run(d)
        d = fixture()
        d['survey']['points'][1]['node'] = 'copied'
        with self.assertRaises(Invalid):
            run(d)
        d = fixture()
        d['review']['app_nodes'][0]['longitude'] = .0001
        d['predictions']['sessions'][0]['samples'][1]['longitude'] = .0002
        self.assertIn('copied_coordinates',run(d)['blockers'])
        d['review']['confirmations'] = [dict(station=A,point='p1',reason='node_match',evidence_sha256=digest(1))]
        self.assertFalse(run(d)['target_met'])
        d['review']['confirmations'].append(dict(station=A,point='p2',reason='prediction_match',
                                                  evidence_sha256=digest(2)))
        self.assertTrue(run(d)['target_met'])
        self.assertEqual(run(d)['warnings'],{'node_match':1,'prediction_match':1})

    def test_seals_and_no_identifiers(self):
        for name in ('plan','predictions','observations','survey'):
            doc = fixture()
            if name=='plan':
                doc[name]['kind'] = 'synthetic'
            elif name=='survey':
                doc[name]['points'][0]['longitude'] += .001
            else:
                doc[name]['sessions'].clear()
            with self.assertRaises(Invalid):
                evaluate(**doc)
        with self.assertRaises(Invalid):
            parse('{"d":1,"d":2}')
        with self.assertRaises(Invalid):
            parse('{"d":NaN}')
        text = json.dumps(evaluate(**fixture()))
        for token in ('private_test','who_test','route_test','observer_ms','latitude','longitude','sha256'):
            self.assertNotIn(token,text)

    def test_reference_identity_and_initialization(self):
        d = fixture()
        d['observations']['sessions'][0]['visits'][1]['point'] = 'p2'
        with self.assertRaises(Invalid):
            run(d)
        d = fixture()
        d['review']['app_nodes'][0]['longitude'] = .0
        self.assertIn('copied_coordinates',run(d)['blockers'])
        d = fixture()
        d['observations']['sessions'][0]['visits'].pop(0)
        self.assertEqual(run(d)['reasons']['missing_visit'],3)

    def test_cli(self):
        d = fixture()
        d['plan']['kind'] = 'synthetic'
        pin(d)
        with tempfile.TemporaryDirectory() as temp:
            args = []
            for k,v in d.items():
                path = Path(temp)/(k+'.json')
                path.write_text(json.dumps(v),encoding='utf8')
                if k!='station_ids':
                    args.append('--'+k)
                args.append(str(path))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(args),0)
            self.assertEqual(json.loads(out.getvalue()),evaluate(**d))
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(main(args[:3]),2)
            self.assertNotIn(temp,err.getvalue())
