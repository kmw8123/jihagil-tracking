"""Post hoc decomposition. Never called to select online positions."""
from collections import Counter,defaultdict
import numpy as np
from route_transfer import evaluate as ev
from tracking.train import xy
from history_rank.diagnose import motion
from . import inputs,ALL,read,save,stamp,check


def version():
    return inputs.version()|stamp('inputs.json audit.py ../tracking/train.py ../tracking/evaluate.py '
        '../history_rank/diagnose.py ../route_transfer/evaluate.py')


def ranges(d):
    t,v,b=d['t'],d['v'],d['base']
    good=np.isfinite(b).all(1)&np.isfinite(v)&(b[:,2]==d['reference'])
    edge=np.r_[True,~good[1:]|~good[:-1]|(b[1:,2]!=b[:-1,2])|(np.diff(t)>.501)]
    return good,np.maximum.accumulate(np.where(edge,np.arange(len(b)),0))


def coverage(d,valid,last,u,k,target):
    if k<0 or not valid[k]:
        return Counter(no_input=1,unavailable=1)
    j=k//2
    a=np.arange(j,max(-1,j-20),-1)
    ok=(2*a>=last[k])[:,None]&(d['score'][a]>0)&np.isfinite(d['z'][a])
    q=np.where(ok,d['score'][a],0.)
    pts=d['z'][a]+(u[k]-u[2*a])[:,None]
    close=ok&(abs(pts-target)<=5.)
    rank=close[np.arange(len(a)),q.argmax(1)]
    out=Counter(no_input=int(not ok.any()),top_now=int(rank[0]),top8=int(rank[:8].any()),
        top20=int(rank.any()),latest=int(close[0].any()),eight=int(close[:8].any()),
        twenty=int(close.any()),persistent=int(close[:8].any(1).sum()>=3))
    label=('best' if rank[0] else 'other' if close[0].any() else 'recent' if close[:8].any()
           else 'older' if close.any() else 'unavailable')
    out[label]+=1
    return out


def measure(d,y):
    b=d['base']
    z=b[:,0]+1j*b[:,1]
    v=d['v']
    e=ev.evaluate(d['t'],b,y,d['origin'])
    ix=d['t'].searchsorted(y[1:,0],side='right')-1
    pts=xy(y[1:],d['origin'])
    u=np.cumsum(np.where(np.isfinite(v),v,0j))
    ok,start=ranges(d)
    total=Counter(walks=1,points=len(e),floor=int(e[:,1].sum()),
        pass5=int(((e[:,0]<=5.)&(e[:,1]==1)).sum()),pass3=int(((e[:,0]<=3.)&(e[:,1]==1)).sum()),
        missing=int((~np.isfinite(e[:,0])).sum()))
    bad,hit,groups=Counter(),Counter(),Counter()
    for k,(dist,same,change),target in zip(ix,e,pts[:,0]+1j*pts[:,1],strict=True):
        if not same:
            continue
        counts=coverage(d,ok,start,u,k,target)
        if dist<=5.:
            hit.update(counts)
            continue
        bad.update(counts)
        on=bool(d['missing'][k])
        groups.update(misses=1,after_change=int(change),dropout=int(on),
                      near=int(dist<=7.),far=int(dist>12.))
        m=motion(v,z,k,target-z[k])
        groups.update([('unknown' if on or not ok[k] else m['group'])])
    return dict(summary=total,misses=bad,correct=hit,motion=groups)


def main():
    src=version()
    idx=inputs.ready()
    report={}
    for key in ALL:
        stats=defaultdict(lambda:defaultdict(Counter))
        for s,i,d in inputs.rows(key,idx):
            y=ev.truth(s,i)
            m=measure(d,y)
            for g in ('all',('multi' if np.any(np.diff(y[:,3])) else 'single'),
                      ('other' if s!='CAR' else 'reversed') if key=='external' else s):
                for name,r in m.items():
                    stats[g][name].update(r)
        main=stats['all']
        print(key,*(dict(main[k]) for k in ('summary','misses','motion')),flush=True)
        check(main['summary']['pass5']==dict(none=592,sparse=605,research=661,full=658,external=349)[key],
              'Previous tracker not reproduced')
        report[key]=stats
    check(src==version(),'Version')
    save('audit',dict(source=src,groups=report))


if __name__=='__main__':
    main()
