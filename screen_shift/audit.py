"""Read immutable training histories and development forecasts. Emit only counts."""
from collections import Counter, defaultdict
import json
import numpy as np
from threadpoolctl import threadpool_limits
from history_rank import survey as sv, diagnose, estimator as est
from signal_match.motion import motion_file
from signal_match.baseline import path
from signal_match.score import seq, undirected
from signal_match.train import train_fixes
from sequence_match.samples import anchors
from route_transfer.field import STEP
from tracking.train import xy
from corridor_bank.crossfit import destination
from corridor_bank.prepare import local
from motion_bank.prepare import cache
from causal_audit.isolated import isolated
from corridor_bank.controller import steer, smooth
from . import HERE, SITES, MODES, source, check, read


def unpack(f, *keys):
    with np.load(f,allow_pickle=False) as d:
        return tuple(d[k] for k in keys)


def aligned(t,y):
    k=t.searchsorted(y[1:,0],side='right')-1
    check(len(t)>0 and np.allclose(np.diff(t),.5,rtol=0.,atol=1.e-6)
          and t[0]>y[0,0] and (k>=0).all() and (np.diff(k)>0).all(), 'Clock')
    lag=y[1:,0]-t[k]
    check((lag>=0.).all() and (lag<=.501).all(), 'Stale screen')
    return k,lag


def localxy(y,origin):
    a=xy(y,origin)
    return a[:,0]+1j*a[:,1]


def cells(w):
    # Exact support mask and quantization of route_transfer.field.support/Floor.
    a=anchors(w)
    mask=a['ok'] & (a['error']<=2.)
    mask[1::2]=False
    z=a['z'][mask]
    q=STEP*np.rint(np.c_[z.real,z.imag]/STEP)
    return set(map(tuple,np.c_[q,a['floor'][mask]]))


def near(pts,z,f):
    check(pts.ndim==2 and pts.shape[1]==3 and z.shape==f.shape,'Map format')
    dist=abs(z[:,None]-(pts[:,0]+1j*pts[:,1]))
    return ((dist<=5.) & (f[:,None]==pts[:,2])).any(1)


def edges(markers):
    points,legs,whole=set(),set(),set()
    for y in markers:
        a=seq(y)
        points.update(a)
        legs.update(zip(a,a[1:]))
        whole.add(undirected(a))
    return points,legs,whole


def categories(index,y):
    points,legs,whole=index
    marks=seq(y)
    order=np.array([0 if (a,b) in legs else 1 if (b,a) in legs else
                    2 if a in points and b in points else 3 for a,b in zip(marks,marks[1:])])
    return dict(forward=order==0, reverse_only=order==1, endpoints_only=order==2,
                unseen_endpoint=order==3, target_seen=np.array([p in points for p in marks[1:]]),
                route_seen=np.full(len(order),undirected(marks) in whole))


def screen(mode,site,i,training):
    if training:
        filename,fields=((destination(site,i),('pts',)) if mode=='research'
                         else (cache(site,'train',i),('pts_field',)))
    else:
        filename,fields=((local((site,'validation',i)),('pts','p')) if mode=='research'
                         else (cache(site,'validation',i),('field_pts','field_prob')))
    return unpack(filename,*fields)


def proxy(prior,t,ref,start,v,pts,p):
    data=dict(prior=prior,t=t,ref=ref,start=start,v=v)
    goal=isolated(data,pts,p.astype(float))
    return smooth(data,steer(data,goal,'adaptive'))


def measure(k,y,z,base,substitute,s,view,v,points,q,mode):
    floor=y[1:,3]
    def ok(a):
        return (a[k,2]==floor) & (abs(est.coord(a)[k]-z)<=5.)
    good,_=est.segments(s,view,v)
    eligible=good[k] & (floor==view[k,2])
    options,_,valid=est.evidence(s,view,v,points,q,mode=='research',k)
    reachable=((abs(options-z[:,None])<=5.) & valid).any(1)
    p,sub,pre,post=[ok(a) for a in (base,substitute,s,view)]
    return dict(base5=p, proxy5=sub, screen5=pre, view5=post, eligible=eligible,
                view3=(view[k,2]==floor)&(abs(est.coord(view)[k]-z)<=3.),
                floor=view[k,2]==floor, base_to_proxy_gain=~p&sub,base_to_proxy_loss=p&~sub,
                proxy_to_screen_gain=~sub&pre,proxy_to_screen_loss=sub&~pre,
                screen_to_view_gain=~pre&post,screen_to_view_loss=pre&~post,
                rescue=~post&eligible&reachable,
                no_option=~post&eligible&~reachable,missing=~np.isfinite(view[k]).all(1))


def summarize(dest,site,common,metrics):
    n=len(common['target_seen'])
    flags={'all':np.ones(n,bool),site:np.ones(n,bool)}
    flags.update({k:common[k] for k in ('forward','reverse_only','endpoints_only','unseen_endpoint',
                                        'target_seen','grid5','proxy_grid5','change')})
    for key in ('target_seen','grid5','proxy_grid5','change'):
        flags['not_'+key]=~flags[key]
    for key,mask in flags.items():
        tick=dest[key]
        tick['n']+=int(mask.sum())
        for name,ok in (common|metrics).items():
            tick[name]+=int((mask & ok).sum())


def analyze():
    stamp=source()
    hs=sv.ready()['files']
    files=sv.rt.p.ready()
    frozen=sv.infer.frozen()
    dev={mode:{} for mode in MODES}
    for mode in MODES:
        for site,i,a,view in diagnose.inputs(mode,frozen):
            check(site in SITES and (site,i) not in dev[mode], 'Development only')
            dev[mode][site,i]=(a,view)
        check(len(dev[mode])==63,'Development coverage')
    print('Frozen development loaded',flush=True)
    out={}
    for label in ('train','validation'):
        train=label=='train'
        groups={mode:defaultdict(Counter) for mode in MODES}
        frames=walks=0
        maxerr=0.
        lags=[]
        for site in SITES:
            rows=sv.rt.p.train(site,files)
            marks=list(train_fixes(site))
            check(len(rows)==len(marks),'Survey coverage')
            footprints=[cells(w) for w in rows]
            counts=Counter(cell for s in footprints for cell in s)
            splits=list(sv.rt.split.split_indices(marks)) if train else [
                (None,range(len(rows)),range(sv.infer.rec.N[site]))]
            used=set()
            for fold,refs,queries in splits:
                if train:
                    check(not set(queries)&(set(refs)|used),'Fold overlap')
                index=edges([marks[j] for j in refs])
                centers=np.asarray(sorted(set().union(*(footprints[j] for j in refs))))
                for idx in queries:
                    i=int(idx)
                    used.add(i)
                    job=site,label,i
                    if train:
                        hist=sv.load(site,i,hs)
                        check(int(hist['fold'])==fold,'Mismatched route')
                        raw=motion_file(site,i)
                        y=marks[i]
                        np.testing.assert_array_equal(y,rows[i]['mark'])
                        other=np.asarray([c for c,n in counts.items() if n>1 or c not in footprints[i]])
                    else:
                        raw=path(job)
                        other=centers
                        y=diagnose.ev.truth(site,i)
                        delta,=unpack(local(job),'delta')
                    t,ref,origin,start,base=unpack(raw,'t','ref','origin','start',
                                                  'prior' if train else 'plain')
                    z=localxy(y,origin)
                    np.testing.assert_allclose(start,y[0],atol=1.e-7,rtol=0.)
                    err=float(abs(z[0]-ref.item()))
                    if train:
                        err=max(err,float(abs(z-rows[i]['z']).max()))
                        np.testing.assert_array_equal(t,hist['t'])
                    maxerr=max(err,maxerr)
                    check(err<=1.e-6,'Coordinate mismatch')
                    k,lag=aligned(t,y)
                    lags.extend(lag)
                    f=y[1:,3]
                    common=categories(index,y)
                    check(not train or not common['route_seen'].any(),'Route repeated in fit')
                    common.update(grid5=near(centers,z[1:],f),other_walk_grid5=near(other,z[1:],f),
                                  change=f!=y[:-1,3])
                    for mode in MODES:
                        pts,*probs=screen(mode,site,i,train)
                        if train:
                            s,view,points,q=(hist[mode+'_'+tag] for tag in ('s','view','z','q'))
                            v=hist['v']
                            substitute=s
                        else:
                            a,view=dev[mode][site,i]
                            np.testing.assert_array_equal(t,a['t'])
                            np.testing.assert_allclose(origin,a['origin'],atol=1.e-9,rtol=0.)
                            s,v,points,q=(a[tag] for tag in ('s','v','z','score'))
                            substitute=proxy(base,t,ref,start,delta,pts,probs[0])
                        result=measure(k,y,z[1:],base,substitute,s,view,v,points,q,mode)
                        summarize(groups[mode],site,common|dict(proxy_grid5=near(pts,z[1:],f)),result)
                    frames+=len(t)
                    walks+=1
            check(used==set(range(len(rows) if train else sv.infer.rec.N[site])),'Missing walk')
            print(label,site,walks,len(lags),flush=True)
        out[label]=dict(walks=walks,ticks=frames,marks=len(lags),max_origin_error_m=maxerr,
                        max_lag_s=round(float(max(lags)),8),median_lag_s=round(float(np.median(lags)),8),
                        modes=groups)
        for mode in MODES:
            print(label,mode,dict(groups[mode]['all']),flush=True)
    check(source()==stamp and hs==sv.ready()['files'] and frozen==sv.infer.frozen(),'Inputs changed')
    return dict(source=stamp,sets=out)


def main():
    with threadpool_limits(limits=1):
        report=analyze()
    dest=HERE/'report.json'
    out=json.dumps(report,indent=1,allow_nan=False)+'\n'
    check(len(out.encode())<180000,'Oversized aggregate')
    if dest.exists():
        check(report==read('report'),'Different results')
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(out)


if __name__=='__main__':
    main()
