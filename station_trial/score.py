"""Strict post-hoc scoring. All planned test visits remain in the denominator."""
from bisect import bisect_right
from statistics import median
from math import ceil
from collections import defaultdict
from math import cos,sin,radians,sqrt,dist
from .audit import catalogue,validate,coordinates

SCHEMA = 'station_trial.v1'
REASONS = ('missing_reference','missing_visit','clock_invalid','no_prediction','stale',
           'no_fix','unconfirmed','wrong_station','wrong_floor','over5','hit5')


def horizontal(a,b):
    """WGS84 ellipsoid chord at zero height. Floor is evaluated independently."""
    def ecef(row):
        lat,lon = map(radians,coordinates(row))
        e2 = .0066943799901413165
        n = 6378137./sqrt(1.-e2*sin(lat)**2)
        return n*cos(lat)*cos(lon),n*cos(lat)*sin(lon),n*(1.-e2)*sin(lat)
    return dist(ecef(a),ecef(b))


def empty():
    return dict(distances=[],wrong_floor_only=0,wrong_horizontal_only=0,wrong_both=0,
                references=0,station_hits=0,floor_hits=0,horizontal3=0,horizontal5=0,
                joint3=0,joint5=0,facility_hits=0,phase_hits=0,facility_unknown=0,phase_unknown=0,
                reasons=dict.fromkeys(REASONS,0))


def result(x):
    n = x['references']
    distances=sorted(x['distances'])
    row={k:v for k,v in x.items() if k!='distances'}
    row['distance_count']=len(distances)
    row['horizontal_median_m']=round(median(distances),4) if distances else None
    row['horizontal_p90_m']=round(distances[ceil(.90*len(distances))-1],4) if distances else None
    return row|{k+'_pct':round(100*x[k]/n,4) if n else None for k in ('joint3','joint5')}


def inventory(station_ids):
    ids = catalogue(station_ids)
    return dict(schema=SCHEMA,station_count=len(ids),stations_met=0,all_stations_met=False,
                per_station={k:dict(**result(empty()),status='no_test',target_met=False,
                                    sessions=0,participants=0,groups={},blockers=[],warnings={},
                                    hold_start_joint5=0,max_uncertainty_m=None) for k in ids})


def frame_at(mapping,frames,index):
    if 0 not in mapping or index not in mapping:
        return None,'missing_visit'
    if mapping[0] is None or mapping[index] is None:
        return None,'clock_invalid'
    t = mapping[index]
    times,samples = frames
    j = bisect_right(times,t)-1
    if j<0 or times[j]<mapping[0]:
        return None,'no_prediction'
    frame = samples[j]
    if t-times[j]>501:
        return None,'stale'
    if frame['status']!='confirmed':
        return None,frame['status']
    if frame['sensor_ms']<mapping[0] or t-frame['sensor_ms']>501:
        return None,'stale'
    return frame,None


def count(rows,mark,sample,reason,point):
    same = right = near3 = near5 = False
    if point is None:
        sample,reason = None,'missing_reference'
    if sample is not None:
        same = sample['station']==point['station']
        right = same and sample['floor']==point['floor']
        d = horizontal(sample,point)
        near3,near5 = d<=3.,d<=5.
        reason = ('wrong_station' if not same else 'wrong_floor' if not right else
                  'over5' if not near5 else 'hit5')
    for x in rows:
        x['references'] += 1
        x['reasons'][reason] += 1
        if same:
            x['distances'].append(d)
            x['wrong_floor_only']+=int(not right and near5)
            x['wrong_horizontal_only']+=int(right and not near5)
            x['wrong_both']+=int(not right and not near5)
        x['station_hits'] += int(same)
        x['floor_hits'] += int(right)
        x['horizontal3'] += int(near3)
        x['horizontal5'] += int(near5)
        x['joint3'] += int(right and near3)
        x['joint5'] += int(right and near5)
        for key in ('phase','facility'):
            if sample is None or key not in sample:
                x[key+'_unknown'] += 1
            elif same and mark[key]==sample[key]:
                x[key+'_hits'] += 1


def evaluate(station_ids,plan,survey,predictions,observations,*,review=None):
    ids = catalogue(station_ids)
    doc = inventory(ids)
    tests,splits,points,frames,visits,nodes,confirmed = validate(ids,plan,survey,predictions,observations,review)
    by_station = defaultdict(list)
    for key,s in tests.items():
        by_station[s['station']].append(key)
    doc.update(kind=plan['kind'],target_pct=95,split_roles=sorted(splits),clock_unit='ms',
               distance_unit='m',reference_type='independent_survey')
    for sid,order in by_station.items():
        blocked = set()
        if plan['kind']!='field':
            blocked.add('synthetic')
        if splits!={'train','validation','test'}:
            blocked.add('split_manifest_incomplete')
        if review is None:
            blocked.add('missing_external_review')
        if not nodes.get(sid):
            blocked.add('missing_node_comparison')
        total = empty()
        hold = 0
        uncertainty = []
        groups = defaultdict(lambda:defaultdict(empty))
        warnings = defaultdict(set)
        seen = {coordinates(a) for name in order for a in frames.get(name,([],[]))[1]
                if a['status']=='confirmed'}
        def check_identity(point):
            for warning,pool in [('prediction_match',seen),('node_match',nodes.get(sid,set()))]:
                if coordinates(point) in pool:
                    warnings[warning].add(point['point'])
                    if (sid,point['point'],warning) not in confirmed:
                        blocked.add('copied_coordinates')
        for name in order:
            s = tests[name]
            launch = points.get((sid,s['start']))
            if launch is None:
                blocked.add('missing_launch')
            else:
                check_identity(launch)
            prior = launch
            for i,m in enumerate(s['marks'],1):
                q = points.get((sid,m['point']))
                sample,reason = frame_at(visits.get(name,{}),frames.get(name,([],[])),i)
                if reason in ('missing_visit','clock_invalid'):
                    blocked.add(reason)
                if q is None:
                    blocked.add('missing_reference')
                else:
                    uncertainty.append(q['uncertainty_m'])
                    if (launch is not None and reason not in ('clock_invalid','missing_visit') and
                            launch['floor']==q['floor'] and horizontal(launch,q)<=5.):
                        hold += 1
                    check_identity(q)
                transition = ('unknown' if prior is None or q is None else
                              'first' if q['floor']!=prior['floor'] else 'same')
                labels = dict(carry_motion=m['carry']+'/'+m['motion'],facility=m['facility'],
                              phase=m['phase'],transition=transition,
                              facility_stage=m['facility']+'/'+m.get('stage','pass'))
                rows = [total]+[groups[key][v] for key,v in labels.items()]
                count(rows,m,sample,reason,q)
                prior = q
        met = not blocked and 100*total['joint5']>=95*total['references']
        status = 'blocked' if blocked else 'met' if met else 'below_target'
        doc['per_station'][sid] = result(total)|dict(
            status=status,target_met=met,sessions=len(order),hold_start_joint5=hold,
            max_uncertainty_m=max(uncertainty,default=None),
            participants=len({tests[n]['participant'] for n in order}),
            blockers=sorted(blocked),warnings={k:len(v) for k,v in warnings.items()},
            groups={k:{key:result(g) for key,g in sub.items()} for k,sub in groups.items()})
        doc['stations_met'] += int(met)
    doc['all_stations_met'] = doc['stations_met']==len(ids)
    return doc
