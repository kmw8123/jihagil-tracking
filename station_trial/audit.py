"""Schema, source boundaries, fixed test denominator and split checks."""
from fractions import Fraction
import hashlib
import json
import math
import re


class Invalid(ValueError):
    """Messages deliberately omit field values, paths and identifiers."""


def check(ok,reason='Invalid record'):
    if not ok:
        raise Invalid(reason)


def parse(text):
    def pairs(items):
        out = {}
        for k,v in items:
            check(k not in out,'Duplicate JSON key')
            out[k] = v
        return out
    def reject(_):
        raise Invalid('Non-finite JSON')
    try:
        return json.loads(text,object_pairs_hook=pairs,parse_constant=reject)
    except json.JSONDecodeError:
        raise Invalid('Invalid JSON') from None


def digest(doc):
    encoded = json.dumps(doc,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(encoded.encode('utf8')).hexdigest()


def form(row,required,extra=''):
    fields = set(required.split())
    check(type(row) is dict and fields<=set(row)<=fields|set(extra.split()),'Unexpected schema')


def records(a):
    check(type(a) is list,'Expected list')
    return a


def token(x):
    check(type(x) is str and bool(re.fullmatch(r'[A-Za-z0-9_.-]{1,96}',x)),'Invalid local token')
    return x


def station(x):
    check(type(x) is str and bool(re.fullmatch(r'st-[0-9]{4}',x)),'Expected PC station id')
    return x


def catalogue(ids):
    names = [station(s) for s in ids]
    check(bool(names) and len(names)==len(set(names)),'Empty or duplicated catalogue')
    return names


def checksum(x):
    check(type(x) is str and bool(re.fullmatch(r'[0-9a-f]{64}',x)),'Invalid SHA-256 value')
    return x


def number(x):
    return type(x) in (float,int) and abs(x)<1.e12 and math.isfinite(x)


def coordinates(q):
    a,b = q['latitude'],q['longitude']
    check(number(a) and number(b) and -90.<a<90. and -180.<=b<=180.,'Invalid WGS84 coordinates')
    return a,b


def floor(q):
    check(type(q['floor']) is int,'Invalid level')
    return q['floor']


def timestamp(x):
    check(type(x) is int and 0<=x<2**53,'Expected nonnegative integer milliseconds')
    return x


FACILITIES = ('walk','hall','exit','gate','stairs','escalator','elevator','platform','restroom','other')
PHASES = ('on_route','off_route','returning','recovered')


def schedule(ids,plan):
    form(plan,'kind model_sha256 survey_sha256 sessions')
    check(plan['kind'] in ('synthetic','field'),'Experiment type')
    checksum(plan['model_sha256'])
    checksum(plan['survey_sha256'])
    users = {}
    seen = set()
    streams = set()
    splits = set()
    tests = {}
    for s in records(plan['sessions']):
        form(s,'session station participant device route split signals_sha256','start marks')
        name = token(s['session'])
        key = checksum(s['signals_sha256'])
        check(name not in seen and key not in streams,'Repeated session or sensor fingerprint')
        seen.add(name)
        streams.add(key)
        check(s['station'] in ids and s['split'] in ('train','validation','test'),'Split or station')
        role = s['split']
        splits.add(role)
        for axis in ('participant','device','route'):
            uid = (axis,token(s[axis]))
            check(users.setdefault(uid,role)==role,'Cross-split identity')
        if role!='test':
            check(not {'start','marks'}&set(s),'No labels in model manifest')
            continue
        check('marks' in s and 'start' in s and records(s['marks']),'No planned test points')
        token(s['start'])
        for q in s['marks']:
            form(q,'point carry motion facility phase','stage')
            token(q['point'])
            check(q['carry'] in ('hand','pocket','other') and q['motion'] in ('walk','run','stop','other')
                  and q['facility'] in FACILITIES and q['phase'] in PHASES and
                  q.get('stage','pass') in ('approach','entry','moving','landing','pass'),'Visit class')
        tests[name] = s
    return tests,splits


def anchors(ids,survey):
    form(survey,'source method crs report_sha256 points')
    check(survey['source']=='independent_survey' and survey['crs']=='WGS84' and
          survey['method'] in ('total_station','survey_control','surveyed_plan'),
          'Independent surveyed WGS84 landmarks required')
    checksum(survey['report_sha256'])
    out = {}
    for q in records(survey['points']):
        form(q,'station point latitude longitude floor uncertainty_m')
        sid = station(q['station'])
        k = sid,token(q['point'])
        check(sid in ids and k not in out and number(q['uncertainty_m']) and q['uncertainty_m']>0,
              'Invalid surveyed landmark')
        coordinates(q)
        floor(q)
        out[k] = q
    return out


def align(pairs):
    """Two bracketing clock pulses plus interior check(s). No extrapolation."""
    stamps = []
    for p in records(pairs):
        form(p,'observer_ms device_ms')
        stamps.append((timestamp(p['observer_ms']),timestamp(p['device_ms'])))
    if len(stamps)<3 or any(a>=b or c>=d for (a,c),(b,d) in zip(stamps,stamps[1:])):
        return None
    (a,c),(b,d) = stamps[0],stamps[-1]
    ratio = Fraction(d-c,b-a)
    if abs(ratio-1)>Fraction(1,1000):
        return None
    def project(t):
        return c+ratio*(t-a) if a<=t<=b else None
    if any(abs(project(t)-u)>100 for t,u in stamps):
        return None
    return project


def readings(tests,predictions,observations):
    frames = {}
    for page in records(predictions['sessions']):
        form(page,'session samples')
        sid = token(page['session'])
        check(sid in tests and sid not in frames,'Invalid prediction session')
        times = []
        for a in records(page['samples']):
            required = 'available_ms status'
            if type(a) is dict and a.get('status')=='confirmed':
                form(a,required+' sensor_ms station latitude longitude floor','facility phase')
                station(a['station'])
                floor(a)
                coordinates(a)
                check(timestamp(a['sensor_ms'])<=timestamp(a['available_ms']),'Future sensor measurement')
                check(a.get('facility','other') in FACILITIES and a.get('phase','on_route') in PHASES,
                      'Prediction class')
            else:
                form(a,required)
                check(a['status'] in ('no_fix','unconfirmed'),'Unknown state')
            t = timestamp(a['available_ms'])
            check(not times or t>times[-1],'Prediction time not increasing')
            times.append(t)
        frames[sid] = times,page['samples']
    visits = {}
    for page in records(observations['sessions']):
        form(page,'session sync visits')
        sid = token(page['session'])
        check(sid in tests and sid not in visits,'Invalid observation session')
        project = align(page['sync'])
        mapping = {}
        index = last = -1
        for v in records(page['visits']):
            form(v,'index observer_ms','point')
            i,t = v['index'],timestamp(v['observer_ms'])
            check(type(i) is int and index<i<=len(tests[sid]['marks']) and t>last,'Unexpected visit order')
            if 'point' in v:
                expected = tests[sid]['start'] if i==0 else tests[sid]['marks'][i-1]['point']
                check(token(v['point'])==expected,'Unexpected landmark')
            index,last = i,t
            mapping[i] = project(t) if project else None
        visits[sid] = mapping
    return frames,visits


def validate(ids,plan,survey,predictions,observations,review):
    tests,splits = schedule(ids,plan)
    points = anchors(ids,survey)
    form(predictions,'source model_sha256 plan_sha256 sessions')
    form(observations,'source predictions_sha256 sessions')
    check(plan['survey_sha256']==digest(survey) and predictions['source']=='sealed_output' and
          predictions['plan_sha256']==digest(plan) and predictions['model_sha256']==plan['model_sha256']
          and observations['source']=='independent_observer' and
          observations['predictions_sha256']==digest(predictions),'Inconsistent pinned inputs')
    frames,visits = readings(tests,predictions,observations)
    nodes,confirmations = {},set()
    if review is not None:
        form(review,'source independent attestation_sha256 observations_sha256 stations_sha256 app_nodes',
             'confirmations')
        check(review['source']=='external_review' and review['independent'] is True and
              review['observations_sha256']==digest(observations) and review['stations_sha256']==digest(ids),
              'Review not tied to this batch')
        check(checksum(review['attestation_sha256'])!=survey['report_sha256'],'Independent audit required')
        for n in records(review['app_nodes']):
            form(n,'station latitude longitude')
            check(station(n['station']) in ids,'Foreign review node')
            nodes.setdefault(n['station'],set()).add(coordinates(n))
        for c in records(review.get('confirmations',[])):
            form(c,'station point reason evidence_sha256')
            key = (station(c['station']),token(c['point']),c['reason'])
            check(key[:2] in points and key[2] in ('node_match','prediction_match') and
                  key not in confirmations and checksum(c['evidence_sha256']) not in
                  (review['attestation_sha256'],survey['report_sha256']),'Invalid match evidence')
            confirmations.add(key)
    return tests,splits,points,frames,visits,nodes,confirmations
