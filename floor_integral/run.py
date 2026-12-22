"""Prespecified sensor-only and map-assisted comparisons. Reads validation and training support only."""
import sys,json
from collections import Counter
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .model import HERE,decode,rates
from floorflow import v3
from floorflow.model import linear_prob,baseline
from floors.model import decode as legacy
from tracking.source import ROOT,dump
from tracking.score import checksum
from tracking.motion import predict
from tracking.evaluate import evaluate
from paired.cache import record,files,slots,load_geo
from paired.landings import connections
from paired.compare import xy_options
from paired.bridge import locate
from paired.score import tables
from paired.revision import discordance

@lru_cache(None)
def speed():
    with np.load(ROOT/'models/ipin2025/speed.npz',allow_pickle=False) as a:return dict(a)

def strip(o,d):
    # Only signals independent of the barometer survive. Do not reuse cached
    # speed, floor sequence or positions (all three can depend on it).
    m={k:o[k] for k in ('valid','turn','t')}
    m['X']=np.column_stack([o['X'][:,:86],np.zeros((len(m['t']),2))])
    m['p']=np.full(len(m['t'])+1,np.nan)
    state={k:d[k] for k in ('ref','t','valid','gps','turn','az','gyro')}
    state['old']=predict(m,speed())
    return m,state

def proposals(m,start,g):
    levels=g['levels']
    return {'linear':legacy(linear_prob(m),m['valid'],start[3],levels,**baseline()['decision']),
            'v3':v3.infer({},m,start,g,None),
            'integral':decode(rates(m),m['valid'],start[3],levels)}

def tracks(x,year):
    _,o,d,start,_,_=x
    m,state=strip(o,d)
    g=load_geo(year)
    links=connections(year)
    floors=proposals(m,start,g)
    paths={}
    for key,seq in floors.items():
        paths[key]=locate({**state,'floor':seq},g,links,start[3],**xy_options())[0]
    return paths

def score(job):
    assert job[1]=='validation'
    year=job[0]
    x=record(job)
    paths=tracks(x,year)
    y=np.load(files(job)[1],allow_pickle=False)
    pressure=np.isfinite(x[1]['p'][0])
    t=x[1]['t']
    u=y[1:,0]
    delta=np.diff(y[:,3])
    late=(u-x[3][0])>60
    valid=np.ones(len(u),bool)
    category='masked' if pressure else 'natural'
    masks={'all':valid,year:valid,category:valid,'change':delta!=0,'one':abs(delta)==1,'multiple':abs(delta)>1,
      'up':delta>0,'down':delta<0,'stable':delta==0,'later':late,'first60':~late,
      category+'_change':delta!=0,category+'_multi':abs(delta)>1,category+'_later':late,
      category+'_stable':delta==0,year+'_change':delta!=0}
    for level in np.unique(y[:,3]):masks[year+'_level_'+str(int(level))]=y[1:,3]==level
    if year!='2022':
        masks['others']=valid
        masks['others_change']=delta!=0
        masks['others_later']=late
    results={}
    for name,path in paths.items():
        e=evaluate(t,path,y,load_geo(year)['origin'])
        f=path[t.searchsorted(u,side='right')-1,2]
        f=np.where(np.isfinite(e[:,0]),f,np.nan)
        diff=np.diff(np.r_[x[3][3],f])
        ok=np.isfinite(diff)
        changes=delta!=0
        details=np.column_stack([ok&~changes&(diff!=0),ok&changes&(diff==0),
            ok&changes&(diff*delta<0),ok&changes&(diff*delta>0)&(diff!=delta),
            ok&changes&(diff==delta),~ok])
        results[name]=np.column_stack([e,details])
    return masks,results

def summary(rows):
    detail=['false_switch','missed_switch','opposite','wrong_amount','exact_delta','unscored_delta']
    report={}
    for key in sorted(set().union(*(set(m) for m,r in rows))):
        subset=[(m[key],r) for m,r in rows if key in m and m[key].any()]
        if not subset:continue
        group={}
        for k in ('linear','v3','integral'):
            a=np.vstack([r[k][s] for s,r in subset])
            group[k]=dict(tables(a[:,:3]),**dict(zip(detail,map(int,a[:,3:].sum(0)))))
        group['paired_vs_v3']=discordance(np.vstack([r['v3'][s,:3] for s,r in subset]),
                                          np.vstack([r['integral'][s,:3] for s,r in subset]))
        group['records']=len(subset)
        report[key]=group
    return report

def freeze():
    paths=[HERE/n for n in ('model.py','train.py','train.json','run.py','weights.npz','PLAN.md')]
    paths+=[ROOT/n for n in ('paired/bridge.py','paired/landings.py','floorflow/v3.py',
        'floorflow/decision_v3.json','models/ipin2025/speed.npz','paired/validation_xy.json',
        'tracking/evaluate.py','tracking/motion.py','paired/score.py','floorflow/model.py',
        'floors/model.py','floorflow/teacher_v3.json','floors/linear_2022.json')]
    return {p.relative_to(ROOT).as_posix():checksum(p) for p in paths}

def main():
    lock=HERE/'lock.json'
    if lock.exists():assert json.loads(lock.read_text())==freeze()
    else:dump(lock,freeze())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(score,slots('validation')))
    report=summary(rows)
    assert report['all']['v3']['floor_count']==385
    assert report['natural']['v3']['floor_count']==125
    for key in ('all','natural','natural_change','natural_multi','multiple','others','2019','2020','2022','2025','later'):
        r=report[key]
        print(key,r['v3']['references'],[(k,r[k]['floor_count'],r[k]['pass5'],r[k]['false_switch'],r[k]['missed_switch']) for k in ('linear','v3','integral')])
    path=HERE/'validation.json'
    if path.exists():assert json.loads(path.read_text())==report
    else:dump(path,report)
if __name__=='__main__':main()
