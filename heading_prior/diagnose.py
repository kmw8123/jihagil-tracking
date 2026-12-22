"""Validation only. How much error remains after one hypothetical exact bearing?"""
import os,sys,hashlib,json,zipfile
from collections import Counter,defaultdict
from pathlib import Path
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
os.environ.setdefault('JIHAGIL_DATA',str(ROOT.parent/'station-guide/research/tracking-95-cache'))
os.environ.setdefault('JIHAGIL_INDOOR_MAPS',str(Path(os.environ['JIHAGIL_DATA'])/'indoor/maps.zip'))
import numpy as np
from indoor24 import localize
from indoor24.ingest import CACHE
from indoor24.train import speed
PRIMARY=('mean','mode','mixture')
ACTUAL=('hold',)+PRIMARY
HYP=('bearing','bearing_map_stride','bearing_map_sector')
OFFSETS=(5,10,20)
SENS=tuple('angle_'+str(deg) for m in OFFSETS for deg in (-m,m))
BOUND='diagnostic_radius_lower_bound'
NET=ROOT/'indoor24/speed.npz'

def validation_files():
    """Whitelist by path stem before resolving static map keys. No archive entries read."""
    only=CACHE/'features'/'validation'
    wanted={p.stem:p for p in only.glob('*.npz') if p.parent==only}
    if len(wanted)!=1164:raise ValueError('Incomplete validation feature directory')
    found={}
    # This archive is consulted only as a directory. Do not load the mixed index or label CSV.
    with zipfile.ZipFile(CACHE/'indoor-tabular.zip') as src:
        for n in src.namelist():
            if not n.startswith('train/train/') or not n.endswith('.csv'):continue
            stem=Path(n).stem
            k=stem.rsplit('_',1)[-1]
            if k not in wanted:continue
            site,floor,key=stem.split('_')
            if key in found:raise ValueError('Duplicated static map metadata')
            found[key]=(site,floor,wanted[key])
    if found.keys()!=wanted.keys():raise ValueError('Missing static map keys')
    # Confirm the original split with map names alone, without reading coordinates.
    buildings={r[0] for r in found.values()}
    if len(buildings)!=4:raise ValueError('Unexpected validation building count')
    return sorted(found.values())

def first_mark(y):
    """First official displacement from origin of at least 3 m, no trajectory interpolation."""
    delta=y[:,1:3]-y[0,1:3]
    hit=np.flatnonzero((delta*delta).sum(1)>=9.)
    return int(hit[0]) if hit.size else None

def odometry(o,net):
    """Return the original model's cumulative signed displacement, in an arbitrary frame."""
    v=np.where(o['valid'],speed(o['X'],net),0.)
    mid=np.cumsum(o['turn'])-.5*o['turn']
    return np.cumsum(.5*v*np.exp(1j*mid)),v

def fix_rotation(vector,measured):
    if abs(vector)<1.e-6 or abs(measured)<1.e-6:return None
    return (measured/abs(measured))*(vector.conjugate()/abs(vector))

def map_adjustment(offset,v,start,phase,dist,origin,sector=False):
    """Same map likelihood as indoor24, using only the prefix through each output."""
    degrees=np.arange(-20.,20.1,5.) if sector else np.array([0.])
    stride=np.array([.91,1.,1.09])
    rot=(phase*stride[:,None]*np.exp(1j*np.deg2rad(degrees))).ravel()
    prior=-.5*(((stride[:,None]-1.)/.07)**2+(degrees[None,:]/10.)**2).ravel()
    p=start+np.outer(offset,rot)
    pix=(p-origin)*2
    x=np.rint(pix.real).astype(int);y=np.rint(pix.imag).astype(int)
    gx=x.clip(0,dist.shape[0]-1);gy=y.clip(0,dist.shape[1]-1)
    gap=dist[gx,gy]+.5*np.hypot(x-gx,y-gy)
    cost=np.minimum(2.5,np.log1p((gap/1.35)**2))*np.minimum(1,v)[:,None]
    logw=prior-.65*np.cumsum(cost,axis=0)
    W=np.exp(logw-logw.max(axis=1,keepdims=True))
    return offset*((W@rot)/W.sum(1))

def ticks(o,times):
    if not len(o['t']):return np.zeros(len(times),int),np.zeros(len(times),bool)
    idx=np.searchsorted(o['t'],times,side='right')-1
    ok=(idx>=0)&(times-o['t'][idx]<=.501)&o['valid'][idx]
    return idx.clip(min=0),ok

def oracle(o,meta,net,j):
    """The single future-known label is read here only. No later label enters predictions."""
    y=o['y']; times=y[j:,0]
    idx,ok=ticks(o,times)
    e={k:np.full(len(times)-1,np.inf) for k in HYP+SENS+(BOUND,)}
    if not ok[0]:return e,'missing_heading_sample',None
    offset,v=odometry(o,net)
    origin=complex(*y[0,1:3])
    observed=complex(*y[j,1:3])-origin
    rot=fix_rotation(offset[idx[0]],observed)
    if rot is None:return e,'zero_displacement',None
    dist,grid_origin=localize.field(meta['site'],meta['floor'])
    # The first fix sets rotation only. There is no translation reset or true-distance scaling.
    estimates={'bearing':rot*offset}
    for name,sector in [('bearing_map_stride',False),('bearing_map_sector',True)]:
        estimates[name]=map_adjustment(offset,v,origin,rot,dist,grid_origin,sector)
    for m in OFFSETS:
        for d in (-m,m):estimates['angle_'+str(d)]=estimates['bearing']*np.exp(1j*np.deg2rad(d))
    # Post-alignment coordinates are accessed only here for scoring.
    target=y[j+1:,1]+1j*y[j+1:,2]-origin
    for k,z in estimates.items():
        e[k]=np.where(ok[1:],abs(target-z[idx[1:]]),np.inf)
    e[BOUND]=np.where(ok[1:],abs(abs(offset[idx[1:]])-abs(target)),np.inf)
    if np.any(e['bearing']+1e-5<e[BOUND]):raise ValueError('Radial bound violated')
    return e,'valid_heading',abs(abs(observed)-abs(offset[idx[0]]))

def stats(a):
    v=np.asarray(a,float)
    if not len(v):return {'n':0}
    good=v[np.isfinite(v)]
    return dict(n=len(v),within3=int(np.sum(v<=3)),within5=int(np.sum(v<=5)),
        pct3=round(float(100*np.mean(v<=3)),3),pct5=round(float(100*np.mean(v<=5)),3),
        median_m=round(float(np.median(good)),4) if len(good) else None,
        p90_m=round(float(np.percentile(good,90)),4) if len(good) else None,
        missing=len(v)-len(good))

def report():
    net=dict(np.load(NET,allow_pickle=False))
    records=validation_files()
    counts=Counter();head_t=[];head_d=[];head_rad=[]
    groups=defaultdict(lambda:defaultdict(list))
    joint=defaultdict(list)
    for k,(site,floor,path) in enumerate(records):
        with np.load(path,allow_pickle=False) as d:o=dict(d)
        y=o['y']
        meta=dict(site=site,floor=floor)
        main=localize.run(o,meta,net)
        counts['paths']+=1
        counts['marks_after_start']+=len(y)-1
        for name,a in main.items():joint[name].append(a)
        j=first_mark(y)
        if j is None:
            counts['no_mark_at_3m']+=1
            continue
        if j==len(y)-1:
            counts['no_subsequent_mark']+=1
            continue
        counts['scorable_paths']+=1
        head_t.append(y[j,0]-y[0,0])
        head_d.append(np.linalg.norm(y[j,1:]-y[0,1:]))
        errors,signal,rad=oracle(o,meta,net,j)
        counts[signal]+=1
        if rad is not None:head_rad.append(rad)
        # Existing scoring arrays start at y[1], hence index j is y[j+1].
        errors.update({name:a[j:] for name,a in main.items()})
        elapsed=y[j+1:,0]-y[j,0]
        counts['scored_marks']+=len(elapsed)
        assert all(len(a)==len(elapsed) for a in errors.values()) and np.all(elapsed>0)
        below=floor.upper().startswith('B')
        slices={'all':np.ones(len(elapsed),bool),
           'basement' if below else 'other':np.ones(len(elapsed),bool),
           'first_10s':elapsed<=10,'after_10_to_30s':(elapsed>10)&(elapsed<=30),
           'after_30s':elapsed>30}
        for group,mask in slices.items():
            if not mask.any():continue
            for name,a in errors.items():groups[group][name].append(a[mask])
        if (k+1)%250==0:print('processed',k+1,flush=True)
    all_main={k:stats(np.concatenate(v)) for k,v in joint.items()}
    chosen=max(PRIMARY,key=lambda k:(all_main[k]['within5'],all_main[k]['within3']))
    out={}
    for group,records in groups.items():
        out[group]={k:stats(np.concatenate(a)) for k,a in records.items()}
        for m in OFFSETS:
            # Equal weight to both signs. The number of observations has not doubled.
            signed=[out[group]['angle_'+str(d)] for d in (-m,m)]
            out[group]['mean_plus_minus_'+str(m)]={k:round(float(np.mean([s[k] for s in signed])),3)
                                                    for k in ('pct3','pct5')}
    q=groups['all']
    def paired(k1,k2):
        a=np.concatenate(q[k1])<=5
        b=np.concatenate(q[k2])<=5
        return dict(both=int(sum(a&b)),gained=int(sum(~a&b)),lost=int(sum(a&~b)),neither=int(sum(~a&~b)))
    comparisons={k:paired(chosen,k) for k in HYP}
    comparisons['stride_over_bearing']=paired('bearing','bearing_map_stride')
    comparisons['sector_over_bearing']=paired('bearing','bearing_map_sector')
    quant=lambda v:[round(float(x),4) for x in np.quantile(v,[.1,.5,.9])]
    counts['excluded_marks_after_start']=counts['marks_after_start']-counts['scored_marks']
    result=dict(split='validation',buildings=4,net_sha256=hashlib.sha256(NET.read_bytes()).hexdigest(),
        original_all_marks=all_main,main=chosen,counts=counts,
        alignment_p10_p50_p90=dict(seconds=quant(head_t),metres=quant(head_d),radial_error_m=quant(head_rad)),
        pairs_5m=comparisons,groups=out)
    (HERE/'validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(chosen,dict(counts))
    print({k:out['all'][k]['pct5'] for k in (chosen,*HYP,BOUND)})

if __name__=='__main__':report()
