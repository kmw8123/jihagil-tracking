"""Scoring-only counterfactual. Uses future motion and truth to diagnose missed markers."""
from collections import Counter
import numpy as np
from . import reach as r,check,read,save,stamp

HORIZONS=(1,2,4,8,16,24,40)


def version():
    return r.version()|stamp('reach.json lead.py')


def simulate(screen,base,v,ok,start,oracle,near,truth,h):
    # Freeze the previous displayed position, reset residual, seed the confirmation
    # from the previous proposal. The next h ticks are the only ticks we may change.
    last=screen[-h-1]
    residual=0j
    acted=False
    for j in range(len(screen)-h,len(screen)):
        if not ok[j] or j==start[j]:
            residual=0j
        elif near[j-1] and near[j] and abs(oracle[j-1]+v[j]-oracle[j])<=3.:
            req=r.est.cap(oracle[j]-base[j],32.)
            prev=last-base[j-1]
            residual=prev+r.est.cap(req-prev,.85)
            acted=True
        else:
            residual*=.85
        last+=r.est.cap(base[j]+residual-last,1.5)
    reached=abs(last-truth)<=5.
    return int(acted),int(reached and acted)


def replay(w,k,truth):
    s=w['early'][:k+1]
    view=w['grid'][:k+1]
    v=w['rv'][:k+1]
    n=k//2+1
    ticks=np.arange(k-max(HORIZONS),k+1)
    check(ticks[0]>=0,'History length')
    opt,_,valid=r.est.evidence(s,view,v,w['z'][:n],w['score'][:n],True,ticks)
    ok,start=r.est.segments(s,view,v)
    u=v.cumsum()
    # These targets may ONLY be computed after prediction.
    back=truth-(u[k]-u[ticks])
    distance=np.where(valid,abs(opt-back[:,None]),np.inf)
    chosen=distance.argmin(1)
    oracle=opt[np.arange(len(ticks)),chosen]
    near=(distance.min(1)<=5.)&(ticks>=start[k])
    screen=r.est.coord(w['ranked'])[ticks]
    base=r.est.coord(view)[ticks]
    output={}
    for h in HORIZONS:
        act,restored=simulate(screen,base,v[ticks],ok[ticks],start[ticks]-ticks[0],oracle,near,truth,h)
        possible=int(abs(screen[-h-1]-truth)<=5.+1.5*h)
        check(restored<=possible,'Exceeded speed bound')
        output[str(h)]=Counter(n=1,possible=possible,acted=act,restored=restored)
    return output


def main():
    src=version()
    index=r.p.ready()
    out={str(h):Counter() for h in HORIZONS}
    for s in r.SITES:
        for i in range(r.p.c.j.g.rec.N[s]):
            y=r.ev.truth(s,i)
            if not np.any(np.diff(y[:,3])):
                continue
            w=r.p.load(s,i,index)
            target=r.xy(y[1:],w['origin'])
            ix=w['t'].searchsorted(y[1:,0],side='right')-1
            z=target[:,0]+1j*target[:,1]
            wrong=(abs(z-r.est.coord(w['ranked'])[ix])>5.)&(w['ranked'][ix,2]==y[1:,3])
            for k,truth in zip(ix[wrong],z[wrong],strict=True):
                for h,d in replay(w,k,truth).items():
                    out[h].update(d)
    ref=read('reach')['groups']['multi']
    for h,a in out.items():
        check(a['n']==ref['n'] and a['possible']==ref['within_'+h],'Denominator')
    check(src==version() and index==r.p.ready(),'Source changed')
    print(out)
    save('lead',dict(source=src,groups=out))


if __name__=='__main__':
    main()
