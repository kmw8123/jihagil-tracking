"""Retrospective source coverage. Labels here cannot be used as tracking inputs."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import base as b,control,predict


def inspect(s,v,r,d,truth,t):
    """Carry all valid reference hypotheses from recent seconds and evaluate at one marker."""
    st=b.before(s[:,2])[t]
    k=r['ticks']
    j=np.flatnonzero((k>=st)&(k<=t)&(k>t-120))
    if not len(j):
        return Counter(total=1)
    u=v.cumsum()
    lag=t-k[j]
    p=r['z'][j]+(u[t]-u[k[j]])[:,None]
    near=(abs(p-truth)<=5.)&(r['score'][j]>0)
    base=b.xy(s)
    transferred=base[k[j]]+u[t]-u[k[j]]
    match=near.any(1)
    screen=abs(transferred-truth)<=5.
    touched=match&r['fresh'][j]
    # All transmissions within the same 10 s block count as one block.
    m=Counter(total=1,any=int(match.any()),first=int(near[:,0].any()),screen=int(screen.any()),
              two_bins=int(len(np.unique(lag[touched]//20))>=2))
    chosen=(abs(d['goal'][k[j]]+(u[t]-u[k[j]])-truth)<=5.)&d['valid'][k[j]]
    possible=(abs(base[k[j]]-truth)<=5.+1.5*lag)
    allowed=(abs(d['z'][k[j]]+(u[t]-u[k[j]])[:,None]-truth)<=5.)&d['ok'][k[j]]
    m.update(chosen=int(chosen.any()),offered=int(allowed.any()),
             reach=int((chosen&possible).any()),strong=int((chosen&possible&d['once'][k[j]]).any()),
             confirmed=int((chosen&possible&d['accept'][k[j]]).any()))
    return m


def main():
    data=b.Archive()
    meta=predict.ready()
    stats={}
    for job in b.p.pm.jobs():
        w=data.raw(job)
        s,v,r=data.screen(job,w,'fast')
        rec=predict.load(job,'fast',meta)
        views,d=control.choose(s,v,rec)
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,z=b.p.pm.clock(w,y)
        tags=b.tags(w['fast'],s,v,z,i,y[1:,3])
        for k,t,truth in zip(tags,i,z,strict=True):
            if k in ('hit','floor'):
                continue
            stats.setdefault(str(k),Counter()).update(inspect(s,v,r,d,truth,t))
    print(stats)
    out=dict(source=b.p.hashfile(b.HERE/'bound.py'),prediction=meta['source'],stats=stats)
    b.dump('coverage',out)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
