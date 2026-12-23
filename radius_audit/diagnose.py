"""Score only the cached outputs at post-launch validation markers. No fitting or decision rule."""
import json
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial.verify import check
from . import HERE,MODES,SITES,RANKS,source
from .verify import verify_report


def align(t,base,z,q,times):
    if (t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any(np.diff(t)<=0.) or
            base.shape!=(len(t),3) or not np.isfinite(base).all() or
            z.shape!=q.shape or z.shape!=(len(t),8) or not np.isfinite(q).all() or
            np.any(q<0.) or not np.isfinite(z[q>0.]).all()):
        raise ValueError('Invalid stream')
    # peaks.Atlas.decode can leave a zero slot for an ill-conditioned centroid.
    # Verify order over available weights while preserving each original rank.
    running=np.minimum.accumulate(np.where(q>0.,q,np.inf),axis=1)
    if np.any(q>running+1.e-10):
        raise ValueError('Unordered positive candidates')
    k=t.searchsorted(times,side='right')-1
    if (times.ndim!=1 or not len(times) or not np.isfinite(times).all() or
            np.any(k<0) or np.any(times-t[k]>.501)):
        raise ValueError('Missing simultaneous prior')
    return base[k],z[k],q[k]


def classify(base,z,q,target,floor):
    if (len(target)!=len(base) or not np.isfinite(target).all() or not np.isfinite(floor).all()):
        raise ValueError('Invalid reference')
    delta=abs(base[:,0]+1j*base[:,1]-target)
    right=base[:,2]==floor
    prior=right&(delta<=5.)
    horizontal=right&~prior
    dist=abs(z-target[:,None])
    live=q>0.
    close=live&(dist<=5.)&right[:,None]
    flags=dict(n=np.ones(len(base),bool),prior5=prior,prior3=right&(delta<=3.),
               floor_only=~right&(delta<=5.),both=~right&(delta>5.),
               floor_error=~right,xy_only=horizontal,no_first=~live[:,0],
               gap_before_valid=(~live[:,:-1]&live[:,1:]).any(1),
               raw3=right&live[:,0]&(dist[:,0]<=3.))
    for k in RANKS:
        prefix='top'+str(k)+'_'
        hit=close[:,:k].any(1)
        part=dict(hit=hit,available=horizontal&hit,unavailable=horizontal&~hit,
                  empty=horizontal&~live[:,:k].any(1),lost_if_replaced=prior&~hit)
        flags.update({prefix+key:v for key,v in part.items()})
    return flags


def summarize(flags,mask):
    return {key:int(np.count_nonzero(value&mask)) for key,value in flags.items()}


def mode_report(mode):
    from radius_trail import cache
    from motion_radius.evaluate import c,ev
    from tracking.train import xy
    files=cache.ready(mode)
    pieces=defaultdict(list)
    masks=defaultdict(list)
    paths=set()
    walks=ticks=gaps=0
    for site in SITES:
        for i in range(c.infer.rec.N[site]):
            a=cache.load(site,i,mode,files)
            # Only the frozen prediction arrays enter the join. References are for grading only.
            y=ev.truth(site,i)
            aligned=align(a['t'],a['base'],a['z'],a['q'],y[1:,0])
            x,north=xy(y[1:],a['origin']).T
            flags=classify(*aligned,x+1j*north,y[1:,3])
            prior=ev.evaluate(a['t'],a['base'],y,a['origin'])
            for key,r in [('prior3',3.),('prior5',5.)]:
                np.testing.assert_array_equal(flags[key],ev.success(prior,r))
            for key,v in flags.items():
                pieces[key].append(v)
            change=np.diff(y[:,3])!=0
            for tag,value in [('all',True),('single',not change.any()),('multi',change.any()),
                              ('hand_protocol',site in ('2018','2019')),
                              *((s,site==s) for s in SITES)]:
                masks[tag].append(np.full(len(change),value,bool))
            masks['change'].append(change)
            masks['negative'].append(y[1:,3]<0)
            order=ev.points(y)
            paths.add((site,min(order,order[::-1])))
            walks+=1
            ticks+=len(a['t'])
            gaps+=int(((a['q'][:,:-1]==0.)&(a['q'][:,1:]>0.)).sum())
    data={k:np.concatenate(v) for k,v in pieces.items()}
    subsets={tag:summarize(data,np.concatenate(bits)) for tag,bits in masks.items()}
    check(files==cache.ready(mode),'Inputs changed while evaluating')
    return dict(walks=walks,routes=len(paths),ticks=ticks,gap_slots=gaps,groups=subsets)


def main():
    report=dict(source=source(),modes={})
    for mode in MODES:
        data=mode_report(mode)
        report['modes'][mode]=data
        print(mode,data['groups']['all'],flush=True)
    verify_report(report)
    with (HERE/'aggregate.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
