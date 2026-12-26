"""Post-hoc observation coverage. Only reference times, never classifier inputs."""
import json
from collections import Counter
import numpy as np
from .samples import HERE,read,milestones,require
from lift_inertial import run,review

def availability(table,dy):
    t,h=table.T
    start,arrive=milestones(t,h,dy)
    if not np.isfinite(start):
        return 'noOnset',None
    if not np.isfinite(arrive):
        eligible=t>=start+1.
        close=eligible&(abs(h-dy)<=.9)
        return ('shortTail' if close.any() else 'neverClose'),None
    # Even perfect phase prediction cannot generate a scored event after a trace ends.
    close=(abs(h-dy)<=.9)&(t>=arrive)
    require(close.any(),'No possible observation at the milestone')
    return 'observed',float(t[close][-1]-arrive)

def summarize(tables,dy,people):
    selected=np.flatnonzero(np.isfinite(dy))
    states=Counter()
    span=[]
    for i in selected:
        state,length=availability(tables[i],dy[i])
        states[state]+=1
        if length is not None:
            span.append(length)
    _,counts=np.unique(people[selected],return_counts=True)
    require(len(span)==states['observed'],'Count')
    return dict(references=len(selected),people=len(counts),largestContribution=int(counts.max()),
                observations=dict(states),medianLastOpportunitySec=round(float(np.median(span)),3),
                observableAtOrAfter=[dict(seconds=s,records=int(np.sum(np.array(span)>=s)))
                                     for s in (0,1,2,3,5)])

if __name__=='__main__':
    out=dict(frozenDevelopment=review.stamp(HERE/'development.json'),script=review.stamp(HERE/'horizon.py'),
             postHoc=True,fieldVerified=False)
    for part in ('train','validation'):
        tables,_,dy,_,people,_=read(part)
        out[part]=summarize(tables,dy,people)
    run.save(HERE/'horizon.json',out)
    print(json.dumps(out))
