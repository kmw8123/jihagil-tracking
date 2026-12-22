"""Train-map, validation-only comparisons. No scorer is used to prepare predictions."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from .model import variants
from floor_integral.transfer import site,read_local,xy,encode,channels
from paired.cache import slots,record,files,load_geo,checksum,ROOT,dump
from paired.score import tables,evaluate
from paired.revision import discordance
from paired.bridge import locate
from paired.compare import xy_options
from paired.landings import connections
from floorflow.v3 import infer
from scipy.spatial import cKDTree

HERE=Path(__file__).parent
@lru_cache(None)
def data18():
    return site(),list(read_local('validation'))

def inputs(job):
    year,part,i=job
    assert part=='validation'
    if year=='2018':
        (g,links),items=data18()
        _,x=items[i]
        s=x['POSI'][0].copy()
        r={k:x[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        o=encode(r,s[0])
        a=x['AHRS']
        d=channels(r,o,s,g,a)
    else:
        r,o,d,s,a,_=record(job)
        g=load_geo(year)
        links=connections(year)
        d=dict(d,floor=infer(r,o,s,g,a))
    return g,links,o,d,s,a

def diagnose(y,origin,d):
    p=xy(y,origin)
    z=np.diff(p[:,0]+1j*p[:,1])
    use=(abs(z)>=5)&(np.diff(y[:,3])==0)
    t=d['t']
    idx=t.searchsorted(y[:,0],side='right')
    v=d['old']*.5*d['gyro']*np.exp(1j*np.angle(d['az']))
    steps=np.diff(np.cumsum(np.r_[0j,v])[idx])
    use&=(abs(steps)>.01)
    r=steps[use]/z[use]
    return np.c_[np.abs(np.angle(r,deg=True)),abs(r)]

def one(job):
    year=job[0]
    g,links,o,d,s,a=inputs(job)
    states,flag=variants(o,d,a)
    t=d['t']
    if year=='2018':
        for m in ('base','direct'):
            states[m+'_no_gnss']=dict(states[m],gps=np.full_like(d['gps'],np.nan))
    paths={}
    for k,c in states.items():
        if k=='adaptive' and not flag.any():paths[k]=paths['base']
        else:paths[k]=locate(c,g,links,s[3],**xy_options())[0]
    y=data18()[1][job[2]][1]['POSI'] if year=='2018' else np.load(files(job)[1],allow_pickle=False)
    gap=np.full(len(y)-1,np.inf)
    h=g.get('heights',g['height']*g['levels'])
    for level,height in zip(g['levels'],h):
        pts=g['xyz'][abs(g['xyz'][:,2]-height)<=1.8,:2]
        sel=y[1:,3]==level
        if len(pts) and sel.any():gap[sel]=cKDTree(pts).query(xy(y[1:][sel],g['origin']))[0]
    changed=np.diff(y[:,3])!=0
    masks={'all':np.ones(len(changed),bool),'later':y[1:,0]-s[0]>60,'change':changed,
           'below':y[1:,3]<0,'near':gap<=1,'far':gap>5}
    score={k:evaluate(t,p,y,g['origin']) for k,p in paths.items()}
    diag={k:diagnose(y,g['origin'],c) for k,c in states.items()}
    jumps={k:int((np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)>3).sum()) for k,p in paths.items()}
    return year,masks,score,diag,jumps,int(flag.sum()),len(t)

def totals(rows):
    keys=rows[0][2]
    report=dict(records=len(rows),triggered=sum(f>0 for *_,f,n in rows),
                corrected_frames=sum(f for *_,f,n in rows),frames=sum(n for *_,f,n in rows))
    for period in rows[0][1]:
        a={k:np.vstack([q[k][sel[period]] for _,sel,q,*_ in rows]) for k in keys}
        if not len(a['base']):continue
        report[period]={k:dict(tables(v),**discordance(a['base'],v)) for k,v in a.items()}
    for k in keys:
        q=np.vstack([item[3][k] for item in rows])
        report['all'][k].update(segment_count=len(q),
            angle_median_deg=round(float(np.median(q[:,0])),2),
            distance_ratio=round(float(np.median(q[:,1])),3),
            jumps_over_3m=sum(item[4][k] for item in rows))
    return report

def signature():
    return {n:checksum(ROOT/n) for n in ('heading_drift/model.py','heading_drift/run.py',
        'heading_drift/PLAN.md','paired/bridge.py','paired/validation_v3.json','compass/features.py',
        'floor_integral/lock_2018.json','floor_integral/transfer.py','multifloor_heading/track.py')}

def verify(path,result):
    if path.exists():assert json.loads(path.read_text('utf8'))==result
    else:dump(path,result)

def main():
    verify(HERE/'lock.json',signature())
    jobs=[('2018','validation',i) for i in range(15)]+list(slots('validation'))
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs))
    assert len(rows)==63
    result={}
    for key in ('2018','2019','2020','2022','2025','previous'):
        r=totals([item for item in rows if (item[0]!='2018' if key=='previous' else item[0]==key)])
        print(key,r['triggered'],[(k,*[v[f] for f in ('pass5','pass3','median_m','p90_m','angle_median_deg')]) for k,v in r['all'].items()],flush=True)
        result[key]=r
    reference=json.loads((ROOT/'paired/validation_v3.json').read_text())['results']['combined']['all']
    assert all(result['previous']['all']['base'][k]==v for k,v in reference.items())
    assert result['2018']['all']['base']['pass5']==57
    verify(HERE/'validation.json',result)
if __name__=='__main__':main()
