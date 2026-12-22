"""Local-only station check. Survey files create fingerprints. Scored sessions are disjoint."""
from collections import defaultdict
import argparse
import hashlib
from io import BytesIO
import json
import zipfile
import numpy as np
import joblib
from field_eval import score as field
from recorder.bridge import load_points,load_signals
from heading_drift.model import variants
from heading_drift.stable import stable
from multifloor_heading.track import channels,locate as particles
from tracking.motion import encode
from tracking.train import xy
from tracking.evaluate import metrics
from stationmap import load_station
from visit_signal import train
from . import locate,smooth,motion as filtering


def models():
    # Only load the locally trained artifact whose digest matches the checked report.
    content=train.MODEL.read_bytes()
    frozen=json.loads((train.HERE/'training.json').read_text('utf8'))
    if hashlib.sha256(content).hexdigest()!=frozen['weights']:
        raise ValueError('Unexpected local model')
    return dict(motion=joblib.load(BytesIO(content))['motion'])


def open_session(file,station,table,survey,seen):
    session,(t,point)=field._first(file)
    raw=load_signals(file,include_rotation=True,include_magnetic=True)
    # Exclude copies even when someone edited session IDs, labels or voluntary permissions.
    stamp=hashlib.sha256()
    for k in ('ACCE','GYRO'):
        stamp.update(k.encode())
        stamp.update(raw[k].tobytes())
    if not isinstance(session,str) or not session or session in seen[0] or stamp.digest() in seen[1]:
        raise field.InputError('같은 세션 또는 관성 기록을 두 번 쓸 수 없습니다.')
    seen[0].add(session)
    seen[1].add(stamp.digest())
    return raw,field._reference(station,table,survey,t,point)


def motion(raw,start,geo):
    if start[3] not in geo['levels']:
        raise field.InputError('출발 층이 지도에 없습니다.')
    sensors={k:raw[k] for k in ('ACCE','GYRO','PRES','GNSS')}
    if max([start[0]]+[x[-1,0] for x in sensors.values() if len(x)])<start[0]+.5:
        return None
    obs=encode(sensors,start[0])
    d=channels(sensors,obs,start,geo,raw['AHRS'])
    direct=variants(obs,d,raw['AHRS'])[0]['direct']
    v=.5*direct['old']*direct['gyro']*np.exp(1j*np.angle(direct['az']))
    # Unknown orientation is not a measured absolute heading.
    oriented=abs(direct['az'])>.002
    v=np.where(oriented,v,0j)
    w=locate.signal(obs['t'],raw['ACCE'],raw['MAGN'])
    valid=obs['valid']&oriented
    w['valid']&=valid
    return d,dict(w,v=v,f=np.where(valid,d['floor'],np.nan))


def reference(files,station,table,survey,seen):
    rows=[]
    for file in files:
        raw,start=open_session(file,station,table,survey,seen)
        q=motion(raw,start,station.geo)
        if q is None:
            raise field.InputError('참조 보행의 관성 기록이 부족합니다.')
        _,w=q
        labels=load_points(file)
        if len(labels)<2 or any(a[0]>=b[0] for a,b in zip(labels,labels[1:])):
            raise field.InputError('참조 지점 수와 시간 순서를 확인하세요.')
        ref=np.asarray([field._reference(station,table,survey,t,j) for t,j in labels])
        pos=xy(ref,station.geo['origin'])
        n=w['t'].searchsorted(ref[:,0],side='right')-1
        keep=(n>=0)&(ref[:,0]-w['t'][n]<=.501)&w['valid'][n]&(ref[:,3]==w['f'][n])
        keep[0]=True
        if keep.sum()<2:
            raise field.InputError('참조 보행에서 자기장과 회전벡터가 모두 유효한 지점이 필요합니다.')
        rows.append(dict(w,z=(pos[:,0]+1j*pos[:,1])[keep],mark=ref[keep]))
    if not rows:
        raise field.InputError('참조 보행을 지정하세요.')
    return locate.survey(rows),sum(len(r['z'])-1 for r in rows)


def track(raw,start,geo,atlas,weights):
    result=motion(raw,start,geo)
    keys=('baseline','short','multi','brake','smooth')
    if result is None:
        return np.array([start[0]]),{k:np.full((1,3),np.nan) for k in keys},0
    d,w=result
    t=d['t']
    path=particles(d,geo,conf=.4,learned=False)
    base=stable(path,t,start[0],d['ref'])
    out={k:base.copy() for k in keys}
    good=np.isfinite(base).all(1)&np.isfinite(w['f'])
    # Do not turn an outage into a successful estimate or carry an anchor through an IMU gap.
    gaps=np.flatnonzero(np.diff(np.r_[False,good,False])).reshape(-1,2)
    for a,b in gaps:
        if not w['valid'][a:b].any():
            continue
        sl=slice(a,b)
        packet={k:row[sl] for k,row in w.items()}
        r=locate.positions(packet,w['v'][sl],w['f'][sl],atlas,weights)
        views=locate.compare(base[sl],w['v'][sl],r)
        views['brake']=smooth.compare(base[sl],w['v'][sl],r)['brake']
        views['smooth']=filtering.filter_view(views['brake'],w['v'][sl],.4)
        for key in keys:
            out[key][sl]=views[key]
    return t,out,int(w['valid'].sum())


def aggregate(refs,queries,station,table,survey,weights,*,compare_gps=False):
    tracker=track
    if compare_gps:
        from radio_shadow.field import track as tracker
    seen=(set(),set())
    atlas,marks=reference(refs,station,table,survey,seen)
    sums=defaultdict(list)
    by=defaultdict(lambda:defaultdict(list))
    active=0
    for file in queries:
        raw,start=open_session(file,station,table,survey,seen)
        t,views,n=tracker(raw,start,station.geo,atlas,weights)
        active+=n
        # No subsequent point, mode or session ID is visible to track().
        for k,x in views.items():
            e,_,tags=field._score(file,station,table,survey,start,t,x)
            sums[k].append(e)
            for tag,value in zip(tags,e,strict=True):
                by[tag][k].append(value)
    if not sums:
        raise field.InputError('평가 보행을 지정하세요.')
    def combine(a):
        return {k:metrics(np.vstack(rows)) for k,rows in a.items()}
    return dict(survey_points=marks,survey_sessions=len(refs),scored_sessions=len(queries),
                reference_type='survey_wgs84' if survey else 'map_node',magnetic_ticks=active,
                all=combine(sums),by_carry_motion={k:combine(a) for k,a in by.items()})


def main(argv=None):
    p=argparse.ArgumentParser(description='자기장 보정 전후 측정 ZIP을 로컬에서 비교합니다.')
    p.add_argument('--app',required=True)
    p.add_argument('--station',required=True,choices=('gangnam','ddp','wangsimni'))
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--node-map')
    g.add_argument('--survey')
    p.add_argument('--reference',action='append',required=True)
    p.add_argument('--evaluate',action='append',required=True)
    p.add_argument('--compare-gps',action='store_true',
                   help='GPS 사용·제외와 자기장에 따른 GPS 반영 비율 조절을 함께 비교합니다.')
    a=p.parse_args(argv)
    try:
        table=field.read_table(a.survey or a.node_map,a.station)
        result=aggregate(a.reference,a.evaluate,load_station(a.app,a.station),table,bool(a.survey),
                         models(),compare_gps=a.compare_gps)
    except field.InputError as e:
        p.exit(2,str(e)+'\n')
    except (ValueError,OSError,KeyError,IndexError,TypeError,ArithmeticError,zipfile.BadZipFile):
        p.exit(2,'측정 파일, 로컬 학습 가중치와 지도 자료를 확인하세요.\n')
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
