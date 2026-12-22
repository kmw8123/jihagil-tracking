"""Map-verified stairs-only benchmark for the frozen facility classifier on sparse labels."""
from .model import HERE
from paired.cache import slots,record,files
from tracking.source import dump
from multifloor_heading.replay import forest,labels
import numpy as np
from collections import Counter

def count(t,p,y):
    # Only the scorer knows these intervals. A positive requires adjacent votes.
    summary=Counter()
    for a,b,df in zip(y[:-1,0],y[1:,0],np.diff(y[:,3])):
        v=p[(t>a)&(t<=b)]
        sustained=v[1:][(v[1:]==v[:-1])&(v[1:]>0)]
        act=0
        if len(sustained):
            counts=np.bincount(sustained,minlength=7)
            if (counts==counts.max()).sum()==1:act=int(counts.argmax())
        if not df:
            summary['stable']+=1
            summary['stable_alarm']+=int(act>0)
            continue
        target=1 if df>0 else 2
        summary['changed']+=1
        summary['up' if df>0 else 'down']+=1
        summary['up_ok' if df>0 else 'down_ok']+=int(act==target)
        summary['detected']+=int(act>0)
        summary['stairs']+=int(act in (1,2))
        summary['type_direction']+=int(act==target)
        summary['unresolved']+=int(act==0)
    return summary

def main():
    clf=forest()
    total={}
    for job in slots('validation'):
        if job[0] not in ('2019','2020'):continue
        raw,o,*_=record(job)
        t=o['t'][3::4]
        masks={'measured':raw,'removed':{**raw,'PRES':np.empty((0,2))}}
        pred={k:labels(v,t,clf) for k,v in masks.items()}
        y=np.load(files(job)[1],allow_pickle=False)
        for k,p in pred.items():
            for year in [job[0],'all']:
                total.setdefault(year,{}).setdefault(k,Counter()).update(count(t,p,y))
    print(total['all'])
    assert total['all']['measured']['changed']==20
    dump(HERE/'stairs.json',total)
if __name__=='__main__':main()
