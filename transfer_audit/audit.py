"""Development-only diagnostics. All reference inputs enter after prediction."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import numpy as np
from motion_bank.display import follow
from motion_bank.model import NAMES,candidates,shown
from motion_bank.steady import assets
from motion_bank.physical import post
from motion_bank.validate import load,mode,path,cache,source,xy,YEARS,VAL,verify
from signal_match.score import seq,undirected,known
from paired.score import evaluate

HERE=Path(__file__).resolve().parent


def outcomes(a,b):
    a,b=np.asarray(a,bool),np.asarray(b,bool)
    return dict(count=int(a.size),normal=int(a.sum()),denied=int(b.sum()),
                normal_only=int((a & ~b).sum()),denied_only=int((b & ~a).sum()),
                neither=int((~a & ~b).sum()),union=int((a|b).sum()))


def movement(t,v,points,times):
    """Only observed screen movement, between reference timestamps and >5s from each."""
    j=np.searchsorted(times,t[1:],side='left')
    k=j.clip(1,len(times)-1)
    inside=(t[:-1]>times[k-1]+5.)&(t[1:]<times[k]-5.)
    out=Counter(steps=int(inside.sum()),imu=float(abs(v[1:][inside]).sum()))
    for name,q in points.items():
        dz=np.diff(q[:,0]+1j*q[:,1])
        if not np.isfinite(dz[inside]).all():raise ValueError('Missing interior positions')
        # Reversals >120 degrees with both steps >0.25 m. Ignore jitter under the minimum.
        prev,cur=dz[:-1],dz[1:]
        rev=(prev.conj()*cur).real<-.5*abs(prev)*abs(cur)
        use=inside[:-1]&inside[1:]&(j[:-1]==j[1:])&(abs(prev)>.25)&(abs(cur)>.25)
        out[name+'_distance']=float(abs(dz[inside]).sum())
        out[name+'_cap']=int((abs(dz[inside])>=1.49999).sum())
        out[name+'_large_pairs']=int(use.sum())
        out[name+'_reversals']=int((rev & use).sum())
    return out


def radius_check(t,times,true,points,speed=3.):
    """Count incompatible outputs, conditional on the two surveyed endpoints and speed.
    Allow 1 additional second for the trigger time and 1m at either survey point.
    No constraint requires a straight path.
    """
    k=np.searchsorted(times,t,side='left').clip(1,len(times)-1)
    gap=np.diff(times)
    feasible=np.linalg.norm(np.diff(true,axis=0),axis=1)<=speed*(gap+2.)+2.
    j=k-1
    interior=(t>times[j]+5.)&(t<times[k]-5.)&feasible[j]
    out=Counter(points=int(interior.sum()),intervals=len(set(j[interior])),
                incompatible_endpoints=int((~feasible).sum()))
    for name,p in points.items():
        delta1=np.linalg.norm(p[:,:2]-true[j],axis=1)-speed*(t-times[j]+1.)-1.
        delta2=np.linalg.norm(p[:,:2]-true[k],axis=1)-speed*(times[k]-t+1.)-1.
        incompatible=interior&(np.maximum(delta1,delta2)>5.)
        out[name+'_ticks']=int(incompatible.sum())
        out[name+'_intervals']=len(set(j[incompatible]))
    return out


def predict(job):
    if job[1]!='validation':raise ValueError('Only validation')
    a=mode(load(path(job)),'combined')
    b=mode(load(cache(*job,kind='modes')),'combined')
    r=load(cache(*job))
    for k in ('t','v','ref'):np.testing.assert_array_equal(a[k],b[k])
    pts,p=r['combined_pts'],r['combined_prob']
    z=r['combined_z']
    no_gps=z
    if not np.array_equal(a['prior'],b['prior'],equal_nan=True):
        no_gps,_=candidates(b,pts,p,assets(job[0])[0])
    outputs=post(a,z,r['combined_cluster'],p,True)
    display=follow(a,z,r['combined_cluster'])
    paths=dict(normal=outputs['control'],denied=shown(b,no_gps[:,NAMES.index('local')]),
               prior=a['prior'],fixed=outputs['direct'],momentum=display['momentum'],guarded=outputs['guarded'],
               greedy=r['combined_greedy'],blend=r['combined_blend'])
    return a,pts,paths


def score(job):
    d,pts,paths=predict(job)
    yr=job[0]
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    t=d['t']
    ix=np.searchsorted(t,y[1:,0],side='right')-1
    assert (ix>=0).all() and ((y[1:,0]-t[ix])<=.501).all()
    q=seq(y)
    fixes,edges,routes=known(yr)
    pair=np.array([undirected(a) in edges for a in zip(q,q[1:])])
    true=xy(y,d['origin'])
    pred=paths['normal'][ix]
    assert np.isfinite(pred).all()
    e={k:evaluate(t,a,y,d['origin']) for k,a in paths.items()}
    normal=e['normal']
    ok={k:(a[:,0]<=5)&(a[:,1]==1) for k,a in e.items()}
    x=np.linalg.norm(true[1:,None]-pts[None,:,:2],axis=-1)
    level=pts[None,:,2]==y[1:,3,None]
    nearest=np.where(level,x,np.inf).min(axis=1)
    alt=np.linalg.norm(pred[:,None,:2]-pts[None,:,:2],axis=-1)
    # Distinct registered place outside the acceptable target disk, within 5m of estimate.
    near_other=(level&(x>5.)&(alt<=5.)).any(axis=1)
    near_prev=(np.linalg.norm(pred[:,:2]-true[:-1],axis=1)<=5.)&(pred[:,2]==y[:-1,3])
    other=normal[:,1]==0
    unseen=np.array([p not in fixes for p in q[1:]])
    prev_failure=np.r_[False,~ok['normal'][:-1]]
    fields=dict(pair=pair,unseen=unseen,change=normal[:,2]==1,other=other,
                near_prev=near_prev,near_other=near_other,far=nearest>5.,
                error=normal[:,0],prev_failure=prev_failure,**ok)
    screen=movement(t,d['v'],paths,y[:,0])
    bound=radius_check(t,y[:,0],true,paths)
    screen.update({'bound_'+k:v for k,v in bound.items()})
    return yr,(yr,undirected(q)),fields,screen


def group(d,mask):
    q={k:a[mask] for k,a in d.items()}
    result=outcomes(q['normal'],q['denied'])
    miss=~q['normal'] & ~q['other']
    result.update(wrong_floor=int(q['other'].sum()),xy_only=int(miss.sum()),
                  xy_near_previous=int((miss&q['near_prev']).sum()),
                  xy_near_competitor=int((miss&q['near_other']).sum()),
                  xy_after_failure=int((miss&q['prev_failure']).sum()),
                  p90_m=round(float(np.percentile(q['error'],90)),3) if len(miss) else None)
    for k in ('prior','greedy','blend','fixed','momentum','guarded'):
        result[k]=int(q[k].sum())
    return result


def summarize(rows):
    routes=defaultdict(list)
    for yr,route,q,s in rows:routes[route].append(q)
    d={k:np.concatenate([q[k] for yr,route,q,s in rows]) for k in rows[0][2]}
    opt=lambda q:max(int(q['normal'].sum()),int(q['denied'].sum()))
    best_record=sum(opt(q) for yr,route,q,s in rows)
    grouped=[{k:np.concatenate([q[k] for q in recs]) for k in d} for recs in routes.values()]
    best_route=sum(opt(q) for q in grouped)
    meta=dict(records=len(rows),routes=len(routes),oracle_record=best_record,oracle_route=best_route)
    same=~d['change']
    masks=dict(all=np.ones(len(same),bool),registered=~d['unseen'],unregistered=d['unseen'],
               beyond_5m=d['far'],pair_seen=d['pair'],pair_new=~d['pair'],
               pair_new_registered=~d['pair']&~d['unseen'],change=~same,
               same_new=~d['pair']&same,same_seen=d['pair']&same,change_new=~d['pair']&~same,
               change_seen=d['pair']&~same)
    # Same-route comparisons exclude unregistered destinations and layer changes.
    delta=[]
    for g in grouped:
        same_reg=~g['change']&~g['unseen']
        a=g['normal'][same_reg&g['pair']]
        b=g['normal'][same_reg&~g['pair']]
        if a.size and b.size:delta.append(b.mean()-a.mean())
    vals=np.asarray(delta)
    meta.update(mixed_routes=len(delta),new_wins=int((vals>0).sum()),new_losses=int((vals<0).sum()),
                new_minus_seen_pp=round(100*float(vals.mean()),2) if delta else None)
    screen=Counter()
    for yr,route,q,s in rows:screen.update(s)
    return dict(meta=meta,motion={k:round(v,3) for k,v in screen.items()},
                groups={k:group(d,m) for k,m in masks.items()})


def main():
    rows=[]
    for yr in YEARS:
        for i in range(VAL[yr]):
            rows.append(score((yr,'validation',i)))
        print(yr,flush=True)
    out={name:summarize([r for r in rows if name=='all' or r[0]==name]) for name in ('all',*YEARS)}
    verify(HERE/'report.json',out)
    print(json.dumps(out['all']['motion'],indent=2))


if __name__=='__main__':
    main()
