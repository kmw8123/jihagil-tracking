"""A compact Wi-Fi and magnetic fingerprint atlas. Absolute coordinates stay off-tree."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from slot_signal.extract import file
from slot_signal.features import events
from signal_match.train import observations,train_fixes,N
from corridor_bank.crossfit import split_indices,aligned,motion_file
from .prepare import ROOT,HERE,OUT,YEARS,load,save,verify,checksum


def atlas_file(yr,split):
    if yr not in YEARS or split not in (-1,0,1,2,3) or OUT.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Training atlas only')
    return OUT/yr/f'atlas-{split}.npz'


def slots(packets):
    n=1+max(int(a['source'].max(initial=-1)) for a in packets)
    seen=np.zeros(n,int)
    score=np.zeros(n)
    for a in packets:
        power=np.zeros(n)
        wifi=a['kind']==0
        np.maximum.at(power,a['source'][wifi],np.maximum(0.,a['db'][wifi]+100.))
        seen+=power>0
        score+=power**2
    ids=np.argsort(-score,kind='stable')
    return ids[seen[ids]>=2][:512]


def unit(x):
    return x/np.linalg.norm(x,axis=1,keepdims=True).clip(1.e-7)


def encode(event):
    # Four half-second intervals. Old readings are downweighted, never backfilled.
    x=np.asarray(event,'f4').copy()
    if x.ndim!=2 or not np.isfinite(x).all() or (x<0).any():raise ValueError('Bad signal')
    for lag in range(1,min(len(x),4)):
        np.maximum(x[lag:],event[:-lag]*np.exp(-lag/6.),out=x[lag:])
    good=(x>=7).sum(1)>=2
    return unit(np.maximum(x-5.,0.)**1.4)*good[:,None],good


def read(job,t,keys):
    x,ok=observations(job,t)['field']
    event=events(load(file(job)),t,keys)
    wifi,ready=encode(event)
    return dict(wifi=wifi,radio=ready,field=x[:,:3].astype('f4'),mag=ok)


def summarize(z,w,radio,good,mag,valid,keys):
    # Two-metre cells use only the recorded training positions and their aligned neighborhoods.
    _,j=np.unique(np.c_[np.rint(z[:,:2]/2.),z[:,2]],axis=0,return_inverse=True)
    j=j.ravel()
    n=j.max()+1
    def pool(x,a):
        m=np.zeros((n,x.shape[1]),float)
        np.add.at(m,j,x*a[:,None])
        return m/np.bincount(j,weights=a,minlength=n).clip(.001)[:,None]
    pts=pool(z,w)
    pts[:,2]=np.rint(pts[:,2])
    coord=pool(radio,w*good)
    average=pool(mag,w*valid)
    spread=np.sqrt(np.maximum(pool(mag**2,w*valid)-average**2,0.))
    radio_weight=np.bincount(j,weights=w*good,minlength=n)
    field_weight=np.bincount(j,weights=w*valid,minlength=n)
    return dict(pts=pts,wifi=unit(coord).astype('f4'),keys=keys,mag=average.astype('f4'),
            dev=spread.astype('f4'),nr=radio_weight,nm=field_weight)


def build(yr):
    y=list(train_fixes(yr))
    rows=[]
    for j,marks in enumerate(y):
        job=(yr,'train',j)
        d=load(motion_file(yr,j))
        x,ok=observations(job,d['t'])['field']
        _,z,use,w,_,_=aligned(d,marks)
        rows.append((load(file(job)),d['t'],use,z[use],w[use],x[use,:3],ok[use]))
    results=[]
    for s,a,b in [(-1,np.arange(N[yr]),[])]+list(split_indices(y)):
        packets=[rows[j][0] for j in a]
        keys=slots(packets)
        batch=[]
        for j in a:
            packet,t,use,z,w,mag,valid=rows[j]
            r,g=encode(events(packet,t,keys))
            batch.append((z,w,r[use],g[use],mag,valid))
        data=summarize(*(np.concatenate(v) for v in zip(*batch)),keys)
        f=atlas_file(yr,s)
        save(f,**data)
        results.append(dict(split=s,train=len(a),excluded=len(b),cells=len(data['pts']),
          columns=len(keys),radio=int((data['nr']>0).sum()),field=int((data['nm']>0).sum())))
    print(yr,results[0],flush=True)
    return results


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/PLAN.md','signal_path/survey.py',
            'corridor_bank/crossfit.py','survey_align/fit.py','slot_signal/features.py',
            'signal_match/features.py','walking_signal/fit.py')}


if __name__=='__main__':
    verify(HERE/'atlas_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'atlas.json',dict(zip(YEARS,pool.map(build,YEARS),strict=True)))
