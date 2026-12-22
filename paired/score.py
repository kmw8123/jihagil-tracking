"""Cross-tabs on all real references after the start. Labels are for scoring only."""
from collections import defaultdict
import numpy as np
from tracking.evaluate import metrics,evaluate
from tracking.source import dump
from .cache import HERE,slots,files,load_geo,record

def tables(e):
    m=metrics(e)
    close=e[:,0]<=5
    right=e[:,1]==1
    fresh=np.isfinite(e[:,0])
    counts=dict(pass5=int((right&close).sum()),wrong_xy_only=int((right&~close).sum()),
            wrong_floor_only=int((~right&close).sum()),wrong_both=int((~right&~close&fresh).sum()),
            missing=int((~fresh).sum()))
    assert sum(counts.values())==len(e)
    return dict(**m,**counts,floor_count=int(right.sum()),xy_count=int(close.sum()),
            pass3=int(((e[:,0]<=3)&right).sum()))

def groups(job,observations,tracks):
    year,part,i=job
    raw,o,d,start,a,b=observations
    g=load_geo(year)
    y=np.load(files(job)[1])
    t=d['t'];events=y[1:,0];ix=np.searchsorted(t,events,side='right')-1
    assert ix.min()>=0
    changed=np.diff(y[:,3])!=0
    first=np.cumsum(changed)
    seconds=events-start[0]
    age=events-np.maximum.accumulate(np.where(changed,events,-np.inf))
    labels={'all':np.ones(len(ix),bool),year:np.ones(len(ix),bool),
        'change':changed,'stable':~changed,'before_first':first==0,
        'after_first':(first>0)&~changed,'post_30':(age>0)&(age<=30),
        'first60':seconds<=60,'later':seconds>60,
        'long_no_change':(seconds>60)&(first==0),
        'long_after_change':(seconds>60)&(first>0)&~changed}
    key='pressure' if np.isfinite(o['p'][0]) else 'no_pressure'
    labels[key]=labels['all'];labels[key+'_change']=changed
    labels[key+'_stable']=~changed
    for name,path in tracks.items():
        e=evaluate(t,path,y,g['origin'])
        for group,mask in labels.items():
            if mask.any():yield name,group,e[mask]

def collect(rows):
    out=defaultdict(lambda:defaultdict(list))
    for chunk in rows:
        for method,key,v in chunk:out[method][key].append(v)
    return {method:{k:tables(np.vstack(v)) for k,v in fields.items()} for method,fields in out.items()}

def baseline(part):
    for job in slots(part):
        obs=record(job)
        yield groups(job,obs,{'base':obs[-1]})
if __name__=='__main__':
    for part in ('test','validation'):
        out=collect(baseline(part))['base']
        for k,v in out.items():print(part,k,*[v[key] for key in ('references','pass5','wrong_xy_only','wrong_floor_only','wrong_both','median_m')])
        dump(HERE/(part+'_baseline.json'),out)
