"""Local recording preflight. Visit data only measures integrity and never steers inference."""
from bisect import bisect_left
from collections import Counter,defaultdict
from dataclasses import dataclass
import zipfile
from hashlib import sha256
from pathlib import Path
import numpy as np

from field_eval import points,score
from recorder import bridge,recording
from tracking import motion
from . import check,hashes

CHANNELS={'ACCE':'acc','GYRO':'gyro','PRES':'baro','GNSS':'gps','MAGN':'magnetic','AHRS':'rotation'}
PRIMARY=('ACCE','GYRO','PRES','GNSS')
STATES=('WAIT','ON','DISABLED','NO_PERMISSION','ABSENT','FAILED')


def fingerprint(path):
    if hasattr(path,'getbuffer'):
        return sha256(path.getbuffer()).digest()
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):
            h.update(block)
    return h.digest()


@dataclass(frozen=True)
class Plan:
    visits:tuple
    levels:tuple


def plan(visits,table):
    # Same numbering as field_eval.points._sheets. A return to the same node
    # must keep the original ID, even if its visit number is different.
    numbers={}
    visit=tuple(numbers.setdefault(p.node,len(numbers)+1) for p in visits)
    check(len(visit)>=2 and table=={v:k for k,v in numbers.items()},
          '방문 순번표와 기준점 대응표가 다릅니다. 같은 순번표에서 만든 파일을 선택하세요.')
    return Plan(visit,tuple(p.floor for p in visits))


def compare(expected,observed):
    # Longest common subsequence with repeated IDs. Compare counts before
    # quantifying excess disorder so a single omission does not shift every label.
    wanted,actual=Counter(expected),Counter(observed)
    common=sum((wanted&actual).values())
    in_order=0
    if tuple(expected)==tuple(observed):
        in_order=len(expected)
    else:
        where=defaultdict(list)
        for j,k in enumerate(expected):
            where[k].append(j)
        tails=[]
        for k in observed:
            for j in reversed(where.get(k,())):
                ix=bisect_left(tails,j)
                if ix==len(tails):
                    tails.append(j)
                else:
                    tails[ix]=j
        in_order=len(tails)
    return dict(missing_visits=len(expected)-common,surplus_visits=len(observed)-common,
                unknown_visits=sum(v for k,v in actual.items() if k not in wanted),
                displaced_visits=common-in_order,
                start_mismatch=int(not observed or observed[0]!=expected[0]),
                end_mismatch=int(not observed or observed[-1]!=expected[-1]))


def coverage(signals,times):
    """Match the half-second IMU test used by field_eval.score._predict before scoring."""
    t0=times[0]
    raw={k:signals[k] for k in PRIMARY}
    end=max((a[-1,0] for a in raw.values() if len(a)),default=t0)
    if end-t0<motion.DT:
        return 0
    obs=motion.encode(raw,t0)
    t=obs['t']
    q=times[1:]
    ix=t.searchsorted(q,side='right')-1
    return int(((ix>=0)&(q-t[ix]<=motion.DT+.001)&obs['valid'][ix]).sum())


def audit(files,p):
    check(files and len(p.visits)>=2 and len(p.levels)==len(p.visits),'방문 계획과 측정 ZIP이 필요합니다.')
    seen=set()
    totals=Counter()
    quality={k:Counter(samples=0,late=0,sessions_with_data=0,intervals_with_data=0) for k in CHANNELS}
    states={k:Counter() for k in CHANNELS}
    transitions=np.array([a!=b for a,b in zip(p.levels,p.levels[1:])])
    for path in files:
        stats=recording.validate(path)
        # Only compare session IDs in memory. Do not include IDs, paths, times
        # or point labels in the returned object or the error messages.
        with zipfile.ZipFile(path) as archive:
            meta=recording._metadata(archive)
            session=meta.get('session')
        check(isinstance(session,str) and session and session not in seen,
              '세션 번호가 없거나 같은 측정 기록을 여러 번 입력했습니다.')
        seen.add(session)
        signals=bridge.load_signals(path,include_rotation=True,include_magnetic=True)
        marks=recording.reference_only(path)
        rows=marks['labels']
        ids=tuple(int(r[1]) for r in rows)
        times=np.array([r[0]/1.e9 for r in rows])
        issues=compare(p.visits,ids)
        good_clock=bool((np.diff(times)>0).all())
        good_modes=bool(marks['modes'] and marks['modes'][0][0]==0)
        match=not any(issues.values()) and good_clock and good_modes
        n=len(p.visits)-1
        totals.update(issues)
        totals.update(sessions=1,matched_sessions=int(match),invalid_mark_clock=int(not good_clock),
                      missing_initial_mode=int(not good_modes),background_stop=int(stats['stop']=='background'),
                      planned_scored=n,observed_marks=len(rows),pending_plan=0 if match else n,
                      matched_scored=n if match else 0,checked_floor_changes=int(transitions.sum()) if match else 0,
                      imu_ready=coverage(signals,times) if match else 0,pressure_change_intervals=0)
        for k,channel in CHANNELS.items():
            x=signals[k][:,0]
            count=stats['events'].get(channel,0)
            meta_row=meta['channels'].get(channel)
            state='NOT_SELECTED' if meta_row is None else meta_row.get('state')
            if meta_row is not None and state not in STATES:
                state='UNSPECIFIED'
            states[k][state]+=1
            quality[k].update(samples=len(x),late=count-len(x),sessions_with_data=int(len(x)>0))
            if match:
                # Count fresh arrivals within (previous mark, current mark].
                received=np.diff(x.searchsorted(times,side='right'))>0
                quality[k].update(intervals_with_data=int(received.sum()))
                if k=='PRES':
                    totals['pressure_change_intervals']+=int((received&transitions).sum())
    totals['imu_missing']=totals['matched_scored']-totals['imu_ready']
    totals['change_without_pressure']=totals['checked_floor_changes']-totals['pressure_change_intervals']
    check(totals['planned_scored']==totals['pending_plan']+totals['imu_ready']+totals['imu_missing'],
          '계획한 평가 지점 수와 검사 결과가 다릅니다.')
    state=('review_plan' if totals['pending_plan'] else
           'review_capture' if totals['imu_missing'] or totals['change_without_pressure']
           or totals['background_stop'] else 'aligned')
    return dict(state=state,reference='map_node',source=hashes(),counts=dict(totals),
                channels={k:dict(v,states=dict(states[k])) for k,v in quality.items()},
                radio=dict(wifi='unsupported',ble='unsupported'))


def run(app,station,order,node_map,files,*,evaluate=False):
    check(station in points.NAMES,'지원하는 역을 지정하세요.')
    # This is an integrity guard across the two reads, not an exported fingerprint.
    files=tuple(files)
    paths=(order,node_map,*files)
    sealed=tuple(map(fingerprint,paths))
    nodes,_=points.catalog(app,station)
    p=plan(points.read_visits(order,station,nodes),score.read_table(node_map,station))
    report=audit(files,p)
    if evaluate:
        # A mismatched walk never silently disappears into a better score.
        if report['counts']['pending_plan']:
            report['tracking']=None
        else:
            metrics=score.run(app,station,files,node_map=node_map)['tracking']
            check(metrics['references']==report['counts']['planned_scored'],
                  '계획과 실제 채점 분모가 달라 결과를 보류했습니다.')
            report['tracking']=metrics
    check(sealed==tuple(map(fingerprint,paths)),'검사 중 파일이 바뀌었습니다. 저장이 끝난 뒤 다시 검사하세요.')
    return report
