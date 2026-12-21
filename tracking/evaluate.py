"""Sparse real-reference scoring, with explicit freeze checks and separate ablations."""
from pathlib import Path
import json
import numpy as np
from .source import SITE,TARGET,ROOT,YEAR,archive,read_local,parse,scoring_refs,split_members,sha,dump
from .motion import DT,norm,encode
from .filter import fixes,filter_path,xy

def evaluate(t,path,y,origin):
    q=y[1:]
    ix=np.searchsorted(t,q[:,0],side="right")-1
    valid=(ix>=0)&(q[:,0]-t[ix]<=DT+.001)&np.isfinite(path[ix]).all(1)
    pred=path[ix]
    d=norm(pred[:,:2]-xy(q,origin))
    same=(pred[:,2]==q[:,3])&valid
    return np.c_[np.where(valid,d,np.inf),same,np.diff(y[:,3])!=0]

def metrics(errors):
    d,same,transition=errors.T
    close=d<=5
    both=close&(same==1)
    return dict(references=len(d),joint=int(both.sum()),joint_pct=round(100*both.mean(),2),
                joint_3m_pct=round(100*((d<=3)&(same==1)).mean(),2),
                floor_pct=round(100*same.mean(),2),horizontal_5m_pct=round(100*close.mean(),2),
                no_fix=int((~np.isfinite(d)).sum()),level_changes=int(transition.sum()),
                changes_joint=int(both[transition==1].sum()),
                median_m=round(float(np.median(d[np.isfinite(d)])),3) if np.isfinite(d).any() else None,
                p90_m=round(float(np.percentile(d[np.isfinite(d)],90)),3) if np.isfinite(d).any() else None)

def baselines(sensors,start,obs,geo):
    t=obs['t']
    held=np.tile(np.r_[xy(start[None],geo['origin'])[0],start[3]],(len(t),1))
    yield 'start',held
    p=held.copy()
    last=-np.inf
    for i,u in enumerate(fixes(sensors,t,start[0],geo["origin"])):
        if np.isfinite(u).all():
            last=t[i];loc=u[:2]
        if t[i]-last<=5:p[i,:2]=loc
        else:p[i,:2]=np.nan
    yield "gnss_5s",p

def validation(selection=None):
    for name,raw in read_local("validation"):
        if selection is not None and int(name.split("-")[1]) not in selection:continue
        y=raw.pop("POSI")
        with np.load(SITE/"features"/(name+".npz")) as f: obs=dict(f)
        yield name,raw,y,obs

def scoring():
    with archive() as z:
        for i,n in enumerate(split_members(z.namelist())['test']):
            raw=parse(z.read(n))
            raw.pop('POSI')
            y=scoring_refs(z,n)
            assert len(y)>1 and np.all(np.diff(y[:,0])>0)
            if abs(y[0,1]-np.load(SITE/"map.npz")["origin"][0])>.25:
                raise ValueError("Scoring schema: recheck order")
            yield f"test-{i:03}",raw,y,encode(raw,y[0,0])

def run(records,options,extra=True):
    all_errors={};sessions={}
    with np.load(TARGET/"speed.npz") as f:model=dict(f)
    with np.load(SITE/"map.npz") as f:geo=dict(f)
    for name,raw,y,obs in records:
        rows={}
        start=y[0].copy()
        if extra:rows.update(baselines(raw,start,obs,geo))
        for key,args in options.items():
            rows[key]=filter_path(raw,obs,start,geo,model,**args)[0]
        report=dict(samples={k:len(v) for k,v in raw.items()},metrics={})
        for key,path in rows.items():
            e=evaluate(obs["t"],path,y,geo["origin"])
            all_errors.setdefault(key,[]).append(e)
            report['metrics'][key]=metrics(e)
        sessions[name]=report
    return dict(summary={k:metrics(np.vstack(v)) for k,v in all_errors.items()},sessions=sessions)
