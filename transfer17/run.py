"""Transfer on IPIN 2017 validation. Never read a test recording or test coordinates."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from heldout_sources.ipin2017 import COUNTS,read_local
from tracking.train import xy
from tracking.motion import encode,median_pressure,at
from tracking.source import ROOT
from tracking.score import checksum
from paired.score import tables,evaluate
from heading_drift.run import verify,channels
from heading_drift.compare import paths
from heading_drift.stable import trials
from floorflow.v3 import infer
from corridor_axis.run import paths as axis_path
from corridor_axis.map import segments,field
from heading_drift.model import variants

HERE=Path(__file__).resolve().parent

def geometry(rows):
    origin=rows[0][0][0,1:3]
    levels=np.unique(np.concatenate([y[:,3] for y,p in rows]))
    edges=defaultdict(list)
    samples=[]
    rises=[]
    for y,p in rows:
        q=xy(y,origin)
        times=y[:,0]
        pressure=median_pressure(p,times)
        if np.isfinite(pressure).any():
            med=np.array([np.nanmedian(pressure[y[:,3]==f]) if (y[:,3]==f).any()
                          else np.nan for f in levels])
            gradient=-8434.5*np.diff(np.log(med))/np.diff(levels)
            if len(gradient) and np.isfinite(gradient).all():rises.append(gradient)
        for i,(a,b) in enumerate(zip(q,q[1:])):
            f,h=y[i:i+2,3]
            duration=times[i+1]-times[i]
            length=np.linalg.norm(a-b)
            if f==h or length<35:
                samples.append(np.linspace(np.r_[a,f],np.r_[b,h],max(2,int(1.5*length)+1)))
            if f!=h and 3<=duration<=65 and length<=18:
                edges[f,h].append((complex(*a),complex(*b),duration))
    dz=np.asarray(rises)
    if len(levels)>1:
        ok=np.all((dz>1.8)&(dz<9.),axis=1)
        if not ok.any():raise ValueError('Training floor sizes not identifiable')
        height=float(np.median(dz[ok]))
    else:
        # No vertical decision is possible on the sole level 0.
        height=1.
        ok=np.ones(0,bool)
    xyz=np.unique(np.round(np.vstack(samples),2),axis=0)
    xyz[:,2]*=height
    g=dict(origin=origin,levels=levels,xyz=xyz,height=height)
    links={}
    for key,items in edges.items():
        groups=[]
        for a,b,dt in sorted(items,key=lambda e:(e[0].real,e[0].imag,e[1].real,e[1].imag)):
            c=next((u for u in groups if abs(u[0][0]-a)<2 and abs(u[0][1]-b)<2),None)
            if c is None:groups.append([(a,b,dt)])
            else:c.append((a,b,dt))
        links[key]=[(sum(a for a,b,d in c)/len(c),sum(b for a,b,d in c)/len(c),
                     float(np.median([d for a,b,d in c]))) for c in groups]
    info=dict(levels=levels.astype(int).tolist(),height_m=round(height,3) if len(levels)>1 else None,
              pressure_profiles=int(ok.sum()),invalid_profiles=int((~ok).sum()),
              links=sum(map(len,links.values())),survey_points=len(xyz))
    return g,links,info

def fallback(raw,d,s):
    # No current gyro fix: use currently available GNSS and accelerometer.
    # This branch is never allowed to observe any later marker.
    t=d['t']
    a=raw['ACCE']
    grid=t[:,None]-np.arange(50)[None,:]*.02
    acc,ok=at(a,grid,.16)
    moving=(np.std(np.linalg.norm(acc,axis=2),axis=1)>.22)&(ok.mean(1)>.75)
    location=d['ref']
    last=-np.inf
    output=np.full((len(t),3),np.nan)
    for i,(x,y,r) in enumerate(d['gps']):
        if np.isfinite([x,y,r]).all() and 0<r<=50.:
            diff=complex(x,y)-location
            gain=(.35 if moving[i] else .08)*min(1.,9./r)
            update=diff*gain
            location+=update*min(1.,1.5/max(1e-9,abs(update)))
            last=t[i]
        if t[i]-last<=5.:
            output[i]=[location.real,location.imag,d['floor'][i]]
    return output

def estimate(x,s,g,links,axis):
    raw={k:x[k] for k in ('ACCE','GYRO','PRES','GNSS')}
    a=x['AHRS']
    o=encode(raw,s[0])
    d=channels(raw,o,s,g,a)
    d['floor']=infer(raw,o,s,g,a)
    orig=paths(o,d,s,a,g,links)
    axis_state=variants(o,d,a)[0]['direct']
    axis_res=axis_path((d,axis_state),g,links,s,axis,True)
    z={}
    for name,q in [('default',orig['trained']),('direct',orig['direct']),('axis',axis_res)]:
        z[name]=trials(q,o,d,s,a)['motion']
    gps=fallback(raw,d,s)
    z['fallback']=np.where(d['valid'][:,None],z['default'],gps)
    z['hold']=np.tile([d['ref'].real,d['ref'].imag,s[3]],(len(d['t']),1))
    return d['t'],z

def building(site):
    training=[(x['POSI'],x['PRES']) for _,x in read_local('train',site)]
    assert len(training)==COUNTS['train'][site]
    g,links,info=geometry(training)
    axis=field(g,segments([y for y,p in training],g['origin']))
    results=[]
    for name,x in read_local('validation',site):
        y=x.pop('POSI')
        s=y[0].copy()
        t,z=estimate(x,s,g,links,axis)
        scores={k:evaluate(t,q,y,g['origin']) for k,q in z.items()}
        levels=np.diff(y[:,3])
        all_rows=np.ones(len(levels),bool)
        masks={'all':all_rows,site:all_rows,'change':levels!=0,'multi_level_jump':abs(levels)>1,
               'later':y[1:,0]-s[0]>60,'first60':y[1:,0]-s[0]<=60,
               'gyro' if len(x['GYRO']) else 'missing_gyro':all_rows}
        if len(g['levels'])>1:
            masks['multilevel']=all_rows
            if len(x['GYRO']) and len(x['PRES']) and len(x['AHRS']):
                masks['multilevel_equipped']=all_rows
                masks['equipped_change']=levels!=0
        results.append((masks,scores))
    return site,info,results

def lock():
    return {n:checksum(ROOT/n) for n in ('transfer17/run.py','transfer17/PLAN.md',
        'heldout_sources/ipin2017.py','heldout_sources/ipin2018.py','heading_drift/rank.npz',
        'heading_drift/compare.py','heading_drift/stable.py','corridor_axis/filter.py',
        'corridor_axis/map.py','floorflow/v3.py','paired/bridge.py','tracking/evaluate.py')}

if __name__=='__main__':
    verify(HERE/'lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        dev=list(pool.map(building,COUNTS['train']))
    rows=[r for site,info,sub in dev for r in sub]
    assert len(rows)==9
    groups={}
    for key in sorted(set().union(*(m for m,_ in rows))):
        subset=[(m[key],v) for m,v in rows if key in m and m[key].any()]
        if not subset:continue
        groups[key]={k:tables(np.vstack([r[k][mask] for mask,r in subset])) for k in rows[0][1]}
        print(key,groups[key]['default']['references'],[(k,v['pass5'],v['floor_count'],v['missing'])
              for k,v in groups[key].items()],flush=True)
    assert groups['all']['default']['references']==607
    verify(HERE/'validation.json',dict(geometry={b:q for b,q,rows in dev},results=groups))
