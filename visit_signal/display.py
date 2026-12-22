"""Compare learned place rankings using the same display dynamics."""
import numpy as np
from cross_support import control
from signal_sequence.control import follow


def series(rec,key):
    return dict(z=rec['z'],valid=rec['valid'],score=rec[key])


def agree(a,b,n):
    x,u=control.top(a,n)
    y,v=control.top(b,n)
    valid=(abs(x-y)<=3.)&(u>0)&(v>0)
    return dict(z=((x+y)*.5)[:,None],valid=valid[:,None],score=((u+v)*.5)[:,None])


def compare(s,v,old,rec,path):
    views=dict(baseline=s)
    diag={}
    arms=dict(legacy=series(old,'score'),single=series(rec,'single'),multi=series(rec,'multi'))
    arms['agree']=agree(arms['legacy'],arms['multi'],len(v))
    for key,bank in arms.items():
        d=control.evidence(s,v,bank,path)
        for stage,use in [('guard','trust'),('now','now'),('history','history')]:
            if key=='agree' and stage!='guard':
                continue
            views[key if stage=='guard' else key+'_'+stage]=follow(s,v,d['goal'],d[use],blend=.7,limit=8.,hold=4)
        for name in ('goal','conf','history','now','trust'):
            diag[key+'_'+name]=d[name]
    return views,diag,arms


def prefix(s,v,old,rec,path,whole,d):
    from signal_sequence.evaluate import prefix as check
    n=len(v)//2
    def cut(x):
        return {k:y[:n] for k,y in x.items()}
    x,a,_=compare(s[:n],v[:n],cut(old),cut(rec),cut(path))
    check(whole,d,x,a,n)
