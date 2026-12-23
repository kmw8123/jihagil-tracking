"""Post-hoc reachability at failed development markers, never used for ranking."""
from collections import Counter,defaultdict
import numpy as np
from segment_motion import prepare as p
from history_rank import estimator as est
from route_transfer import evaluate as ev
from tracking.train import xy
from . import read,save,stamp,SITES,check

HORIZONS=(1,2,4,8,16,24,40)


def version():
    return stamp('reach.py PLAN.md ../history_rank/estimator.py ../route_transfer/online.py '
          '../route_transfer/evaluate.py ../segment_motion/prepare.py ../segment_motion/streams.json '
          '../reception_path/floors.json ../history_rank/metrics.json ../tracking/train.py')


def possible(screen,index,target):
    # Necessary speed bound, not a claim about the unobserved true route.
    return {str(h):int(abs(screen[index-h]-target)<=5.+1.5*h)
            for h in HORIZONS if index>=h}


def alternatives(options,valid,step,base,oldbase,last,truth):
    # Oracle could set arbitrary gain on the last pair, keeping previous output frozen.
    # It cannot alter how that previous output was actually computed.
    recent=options[1][valid[1]]
    good=recent[abs(recent-truth)<=5.]
    past=options[0][valid[0]]
    ok=[z for z in good if np.any(abs(past+step-z)<=3.)]
    prior=last-oldbase
    def reachable(z):
        residual=prior+est.cap(est.cap(z-base,32.)-prior,.85)
        current=last+est.cap(base+residual-last,1.5)
        return abs(current-truth)<=5.
    return Counter(option=int(len(good)>0),consistent=int(bool(ok)),
                   immediate=int(any(reachable(z) for z in ok)),base=int(abs(base-truth)<=5.))


def explain(w,y):
    actual=xy(y[1:],w['origin'])
    ix=w['t'].searchsorted(y[1:,0],side='right')-1
    check((ix>=0).all() and (y[1:,0]-w['t'][ix]<=.501).all(),'Marker clock')
    screen=est.coord(w['ranked'])
    view=est.coord(w['grid'])
    changed=np.diff(y[:,3])!=0
    group='multi' if changed.any() else 'single'
    result=defaultdict(Counter)
    for j,k in enumerate(ix):
        a=actual[j]
        truth=complex(*a)
        if w['ranked'][k,2]!=y[j+1,3] or abs(screen[k]-truth)<=5.:
            continue
        check(k>=1,'Insufficient history')
        cand,_,mask=est.evidence(w['early'],w['grid'],w['rv'],w['z'],w['score'],True,np.array([k-1,k]))
        stats=alternatives(cand,mask,w['rv'][k],view[k],view[k-1],screen[k-1],truth)
        stats.update(n=1)
        allowed=possible(screen,k,truth)
        for lag in allowed:
            stats['enough_'+lag]+=1
            stats['within_'+lag]+=allowed[lag]
        for key in ('all',group,'change' if changed[j] else 'same'):
            result[key].update(stats)
    return result


def main():
    src=version()
    idx=p.ready()
    result=defaultdict(Counter)
    for s in SITES:
        for i in range(p.c.j.g.rec.N[s]):
            d=explain(p.load(s,i,idx),ev.truth(s,i))
            for key,c in d.items():
                result[key].update(c)
    old=read('../reception_path/floors')['groups']
    check(all(result[k]['n']==old[k]['scores']['research']['xy'] for k in ('single','multi','all'))
          and src==version() and idx==p.ready(),'Denominator changed')
    print(result['multi'],result['single'])
    save('reach',dict(source=src,groups=result))


if __name__=='__main__':
    main()
