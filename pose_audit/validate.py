"""Evaluate the unchanged step_align replay, then audit observed motion by split."""
import json
from collections import defaultdict
import numpy as np
from tracking.evaluate import evaluate
from route_vote.follow import (record as inputs,inertial,apply_guard,load_config,observations,
                               models,likelihood,causal,isolated,jobs,tracks)
from signal_match.score import seq
from .train import HERE,ROOT,VAL,YEARS,record,lock as train_lock,verify,checksum
from .signals import DIMENSIONS,features,bands


def replay(job):
    yr,part,i=job
    if yr not in YEARS or part!='validation' or not 0<=i<VAL[yr]:
        raise ValueError('Development validation only')
    d,_,_=inputs(job)
    x,ok=observations(job,d['t'])['combined']
    pts,p=likelihood(models(yr)['align'],(causal(x,d['v'],'combined'),ok))
    q=dict(d,v=apply_guard(inertial(job,d),d['v'],*load_config()))
    out=tracks(q,{'step_align':isolated(q,pts,p)})['step_align']
    return d,out


def one(job):
    d,out=replay(job)
    keys,a,w,y=record(job,'validation')
    scores=evaluate(d['t'],out,y,d['origin'])
    idx=np.searchsorted(d['t'],y[1:,0],side='right')-1
    if (idx<0).any():raise ValueError('Missing time')
    x=features(a,w,d['t'][idx],d['start'][0])
    points=seq(y)
    pairs=[(job[0],u,v) for u,v in zip(points,points[1:])]
    return job[0],keys,scores,x,pairs


def counts(s):
    if not len(s):return dict(n=0)
    e,f,t=s.T
    xy=e<=5
    same=f==1
    return dict(n=len(s),xy5=int(xy.sum()),xy5_pct=round(float(xy.mean()*100),2),
                floor=int(same.sum()),pass5=int((same&xy).sum()),pass3=int((same&(e<=3)).sum()),
                joint5_pct=round(float((same&xy).mean()*100),2),changes=int(t.sum()),
                missed_xy_only=int((same&~xy).sum()),missing=int((~np.isfinite(e)).sum()))


def matched(scores,edges,group):
    index=defaultdict(list)
    for j,pair in enumerate(edges):
        if not group['unavailable'][j]:index[pair].append(j)
    success=np.column_stack([scores[:,0]<=5,(scores[:,0]<=5)&(scores[:,1]==1)])
    rows=[]
    n=[0,0]
    for cols in index.values():
        mask=group['upper'][cols]
        if not mask.any() or mask.all():continue
        z=success[cols]
        rows.append([z[mask].mean(0),z[~mask].mean(0)])
        n[0]+=int(mask.sum())
        n[1]+=int((~mask).sum())
    if not rows:return dict(pairs=0)
    m=np.asarray(rows)
    result=dict(pairs=len(m),upper_n=n[0],rest_n=n[1])
    for j,label in enumerate(('xy5','joint5')):
        change=m[:,0,j]-m[:,1,j]
        result[label]=dict(upper_pct=round(float(m[:,0,j].mean()*100),2),
            rest_pct=round(float(m[:,1,j].mean()*100),2),
            delta_pp=round(float(change.mean()*100),2),
            worse=int((change<0).sum()),better=int((change>0).sum()),tied=int((change==0).sum()))
    return result


def summarize(rows,cuts):
    years=np.concatenate([np.repeat(y,len(s)) for y,_,s,_,_ in rows])
    x=np.vstack([v for _,_,_,v,_ in rows])
    scores=np.vstack([s for _,_,s,_,_ in rows])
    edges=[p for *_,pairs in rows for p in pairs]
    cohorts=dict(all=np.ones(len(scores),bool),hand_protocol=np.isin(years,['2018','2019']),
            table_allowed_no_pocket=years=='2020',flexible_protocol=np.isin(years,['2022','2025']))
    by_site={yr:years==yr for yr in YEARS}
    common={**cohorts,**by_site}
    result={k:counts(scores[mask]) for k,mask in common.items()}
    locked=json.loads((ROOT/'route_vote/follow.json').read_text('utf8'))['scores']
    for site in ('all',*YEARS):
        r=locked[site]['step_align']
        q=result[site]
        for k,v in dict(n='references',xy5='xy_count',floor='floor_count',pass5='pass5',
                        pass3='pass3',missing='missing',missed_xy_only='wrong_xy_only').items():
            if r[v]!=q[k]:raise ValueError('step_align mismatch')
    levels={'same_level':scores[:,2]==0,'change_level':scores[:,2]==1}
    diagnostics={}
    for j,k in enumerate(DIMENSIONS):
        group=bands(x[:,j],cuts[k])
        by={name:{g:counts(scores[mask&h]) for g,h in group.items()}
            for name,mask in {**common,**levels}.items()}
        diagnostics[k]=dict(groups=by,matched=matched(scores,edges,group))
    info={yr:dict(records=sum(y==yr for y,*_ in rows),
            columns=sorted({k for y,keys,*_ in rows if y==yr for k in keys})) for yr in YEARS}
    return dict(cohorts=result,validation=info,diagnostics=diagnostics)


def lock():
    return {p:checksum(ROOT/p) for p in ('pose_audit/validate.py','pose_audit/train_lock.json',
        'pose_audit/thresholds.json','tracking/evaluate.py','route_vote/follow.py',
        'route_vote/follow.json','route_vote/follow_lock.json','route_vote/validate.py',
        'survey_align/validate.py','causal_audit/isolated.py','vertical_stride/stream.py',
        'vertical_stride/guard.py','vertical_stride/guard.json','vertical_stride/training.json')}


def main():
    verify(HERE/'train_lock.json',train_lock())
    verify(HERE/'validation_lock.json',lock())
    cuts=json.loads((HERE/'thresholds.json').read_text('utf8'))['cuts']
    data=[]
    for i,job in enumerate(jobs(),1):
        data.append(one(job))
        if i%10==0:print(i,flush=True)
    report=summarize(data,cuts)
    verify(HERE/'validation.json',report)
    print(report['cohorts']['all'])
    for k,v in report['diagnostics'].items():
        print(k,v['matched'])


if __name__=='__main__':main()
