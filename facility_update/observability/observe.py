"""Frozen joint replay and diagnostic traces. No label, end position or event time input."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
from pathlib import Path
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from unseen_site import model, static_map as sm
from tracking.motion import median_pressure
from ..settled.run import preflight, recover, trace, p, check
from ..radio import minimum

HOME=Path(__file__).resolve().parent
H=float(p.read(p.src.HERE/'weights.json')['height']['data'])
TH=.65*H


def pressures(ps, start):
    """Trace the shipped floor estimator's reference BEFORE each update."""
    x=np.full((len(ps),4),np.nan)
    ref=None
    level=start
    prev=count=0
    for i,val in enumerate(ps):
        if np.isfinite(val) and val>0:
            if ref is None:ref=val
            z=-8434.5*np.log(val/ref)
            side=int(np.sign(z)) if abs(z)>TH else 0
            count=count+1 if side and side==prev else int(side!=0)
            prev=side
            x[i,:2]=ref,z
            if count>=2:
                level+=side
                ref*=np.exp(-side*H/8434.5)
                count=0
            elif abs(z)<.25*H:ref+=.015*(val-ref)
        else:count=0
        x[i,2:]=level,count*prev
    np.testing.assert_array_equal(x[1:,2],model.floors(ps,start,H))
    return x


def radio(t,ps,start,obs,anchors):
    """Trace existing registered-fix recovery conditions, never switch on a stale fix."""
    ref=0j
    base=int(start[3])
    changed=start[0]
    pending=None
    history=[]
    baro=False
    for i,tm in enumerate(t):
        baro=baro or bool(np.any(np.isfinite(ps[i:i+2])&(ps[i:i+2]>0)))
        reason='no_fix'
        o=obs[i]
        if baro:reason='baro'
        elif o is not None:
            pos,fl,sigma=o
            if sigma>5:reason='wide'
            elif fl not in anchors:reason='unmapped'
            elif fl==base:
                reason='same'
                ref=pos
                changed=tm
                pending=None
            elif pending is None or fl!=pending[0] or tm-pending[1]>12:
                pending=fl,tm
                reason='first'
            elif tm-pending[1]<1:reason='too_soon'
            elif tm-changed<minimum(anchors,base,fl,ref,pos):reason='map_time'
            else:
                base=fl
                changed=tm
                ref=pos
                pending=None
                reason='accepted'
        history.append((base,None if o is None else o[1],reason))
    return history


def unregistered_ages(f):
    # Receipt times only. Useful to separate an absent scanner from an absent map match.
    times=[]
    for line in p.src.raw17(f).splitlines():
        if line.startswith((b'WIFI;',b'BLE4;')):
            try:tm=float(line.split(b';',2)[1])
            except (ValueError,IndexError):continue
            if np.isfinite(tm):times.append(tm)
    return np.array(sorted(times)).reshape(-1,1)


def features(w,r,events,anchors,track):
    t=w['t']
    ts=np.r_[w['start'][0],t]
    ps=w['p']
    np.testing.assert_array_equal(median_pressure(r['PRES'],ts),ps)
    hp=pressures(ps,w['start'][3])
    obs=sm.observe(events,t)
    logs=radio(t,ps,w['start'],obs,anchors)
    columns={'time':t,'pred':track,'pressure':ps[1:],'state':hp[1:],
             'energy':w['energy'],'ok':w['valid'],'gyro':np.full(len(t),bool(w['hasgyro'])),
             'heading':np.where(abs(w['phase'])>.05,np.angle(w['phase'])+w['phi']-.5*w['turn'],np.nan),
             'radio_floor':np.array([row[0] for row in logs]),
             'fix':np.array([np.nan if row[1] is None else row[1] for row in logs]),
             'reason':np.array([row[2] for row in logs],dtype='U12')}
    for name,ch in r.items():
        if len(ch):
            check(np.all(np.diff(ch[:,0])>=0),'Unordered samples')
            ids=ch[:,0].searchsorted(t,side='right')-1
            age=np.where(ids<0,np.inf,t-ch[ids,0])
            if name=='PRES':
                last=np.where(ids<0,np.nan,ch[ids,1])
        else:
            age=np.full(len(t),np.inf)
            last=np.full(len(t),np.nan) if name=='PRES' else None
        columns[name]=age
        if name=='PRES':columns['raw']=last
    times=np.array([o[0] for o in events])
    ids=times.searchsorted(t,side='right')-1
    columns['age']=np.where(ids<0,np.inf,t-times[ids]) if len(times) else np.full(len(t),np.inf)
    nearest=[]
    for a,b,lev in track:
        options=anchors.get(lev,{})
        nearest.append(min((abs(z-complex(a,b)) for k,z in options.items()
                            if any(k in anchors.get(lev+sign,{}) for sign in (-1,1))),default=np.inf))
    columns['stairs']=np.array(nearest)
    columns['on_map']=np.isin(hp[1:,2],list(anchors))
    return columns


def digest(rows):
    h=sha256()
    for _,_,d in rows:
        for k in sorted(d):
            h.update(k.encode())
            h.update(d[k].tobytes())
    return h.hexdigest()


def sources():
    return {k:p.sha(HOME/k) for k in ('PLAN.md','observe.py','grade.py','../joint.json',
            '../settled/run.py','../../tracking/motion.py','../../unseen_site/model.py')}


def replay():
    old,meta,spread,index=preflight()
    base=sha256()
    results=[]
    for site,f in p.src.files(p.src.EVAL):
        w=p.src.view(site,f)
        t=w['t']
        inp=p.src.CACHE/('sealed-'+site+'-'+f.name)
        check(index[inp.name]==p.sha(inp),'Cached trajectory changed')
        with np.load(inp,allow_pickle=False) as z:
            np.testing.assert_array_equal(t,z['t'])
            raw=z['learned']
            static=z['learned_static']
        with np.load(f,allow_pickle=False) as z:
            r={k:z[k] for k in ('ACCE','GYRO','PRES')}
        r['scanner']=unregistered_ages(f)
        d=sm.load_map(site,w['start'])
        events=sm.observations(f,d[2])
        obs=sm.observe(events,t)
        anchors=p.registered(meta[site],d[1],False)
        v,n=recover(t,w['p'],w['start'],raw,obs,anchors)
        nom=sm.locate(w,v,d,obs) if n else static
        branch,change=p.locate(w,v,d,obs,anchors)
        track=trace(nom,branch,change,spread)['fade']
        base.update(track.tobytes())
        a=features(w,r,events,anchors,track)
        ok=np.isfinite(raw[:,2])
        np.testing.assert_array_equal(a['state'][ok,2],raw[ok,2])
        if not np.isfinite(w['p']).any():
            np.testing.assert_array_equal(a['radio_floor'][ok],v[ok,2])
        mid=len(t)//2
        head={k:(x if k=='start' or x.ndim==0 else x[:mid+int(k=='p')]) for k,x in w.items()}
        sub={k:ch[ch[:,0]<=t[mid-1]] for k,ch in r.items()}
        b=features(head,sub,[e for e in events if e[0]<=t[mid-1]],anchors,track[:mid])
        for k in a:np.testing.assert_array_equal(a[k][:mid],b[k])
        results.append((site,f,a))
        print('Verified',len(results),flush=True)
    check(base.hexdigest()==old['prediction'] and len(results)==9,'Frozen predictor mismatch')
    return results,dict(source=sources(),prediction=base.hexdigest(),diagnostic=digest(results),
                        prefix_verified=9,height_m=H)


if __name__=='__main__':
    with threadpool_limits(1):
        results,seal=replay()
        p.src.save_json(HOME/'seal.json',seal)
        from .grade import grade
        report=grade(results,seal)
        check(sources()==seal['source'],'Code drift')
        p.src.save_json(HOME/'summary.json',report)
        print(report['causes'])
