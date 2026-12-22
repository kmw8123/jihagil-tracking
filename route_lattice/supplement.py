"""Train a second model with carefully filtered interior trajectory constraints."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tracking.train import xy
from .train import (HERE,OUT,ROOT,load,save,checksum,verify,Atlas,atlas_file,read,context,
                    extract,examples,YEARS,folds,train_fixes,motion_file,destination,
                    inertial,apply_guard,load_config,model,train)


def interior(t,v,prior,stamps,positions,level):
    """Training only. Fix an IMU chord between two same-level survey observations."""
    start=t.searchsorted(stamps,side='right')
    steps=np.cumsum(np.r_[0j,v])
    idx=[];target=[];intervals=0
    for i,(a,b) in enumerate(zip(start,start[1:])):
        if not 24.<=stamps[i+1]-stamps[i]<=90. or level[i]!=level[i+1]:continue
        if b<=a or not np.isfinite(prior[a:b]).all() or (prior[a:b,2]!=level[i]).any():continue
        chord=steps[b]-steps[a]
        truth=positions[i+1]-positions[i]
        if min(abs(chord),abs(truth))<6. or abs(chord-truth)>max(5.,.3*abs(chord)):continue
        ratio=truth/chord
        if not .80<=abs(ratio)<=1.25 or abs(np.angle(ratio))>np.pi/10:continue
        # Inspect only frames outside the older +/-10 s weak target window.
        take=np.flatnonzero((t>stamps[i]+10.)&(t<stamps[i+1]-10.))[::8]
        if len(take)==0:continue
        shift=steps[take+1]-steps[a]
        # Excessive local distortion of a sharp detour indicates unreliable pseudo-labels.
        keep=abs((ratio-1.)*shift)<=7.
        if not keep.any():continue
        idx.extend(take[keep])
        target.extend(positions[i]+ratio*shift[keep])
        intervals+=1
    return np.array(idx,int),np.array(target,complex),intervals


def storage(yr):
    return examples(yr).with_name('supplement.npz')


def collect(yr):
    marks=list(train_fixes(yr))
    fold=folds(marks)
    groups=[];intervals=0
    for s in range(4):
        atlas=Atlas(load(atlas_file(yr,s)))
        for idx in np.flatnonzero(fold==s):
            j=int(idx);job=(yr,'train',j)
            y=marks[j]
            d=load(motion_file(yr,j))
            t=d['t']
            move=apply_guard(inertial(job,d),d['v'],*load_config())
            pos=xy(y,d['origin'])
            i,weak,total=interior(t,move,d['prior'],y[:,0],pos[:,0]+1j*pos[:,1],y[:,3])
            if not len(i):continue
            intervals+=total
            held=load(destination(yr,j))
            if held['s']!=s:raise ValueError('Wrong training fold')
            obs=read(job,t,atlas.data['keys'])
            c=context(d['prior'],move,held['pts'],held['p'].astype(float),obs,atlas)
            z,valid,x=extract(c,atlas,i)
            groups.append((x,valid,abs(z-weak[:,None]),np.full(len(i),s)))
    if not groups:return dict(walks=0,intervals=0,weak=0)
    x,mask,err,fold=(np.concatenate(v) for v in zip(*groups))
    save(storage(yr),x=x,mask=mask,err=err,fold=fold)
    print(yr,intervals,len(x),flush=True)
    return dict(walks=len(groups),intervals=intervals,weak=len(x))


def fit(counts):
    real=[load(examples(y)) for y in YEARS]
    extra=[load(storage(y)) for y in YEARS if counts[y]['weak']]
    rows=real+extra
    x,mask,e=(np.concatenate([r[k] for r in rows]) for k in ('x','mask','err'))
    net,curve=train(x,mask,e,epochs=26)
    sha=model(net,HERE/'supplement.npz')
    return dict(sites=counts,measured=sum(len(g['x']) for g in real),
           additional=sum(len(g['x']) for g in extra),loss=curve,hash=sha)


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/supplement.py','route_lattice/MID.md',
          'route_lattice/train_lock.json','route_lattice/training.json','walking_signal/fit.py')}


if __name__=='__main__':
    verify(HERE/'supplement_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        counts=dict(zip(YEARS,pool.map(collect,YEARS),strict=True))
    r=fit(counts)
    print(r)
    verify(HERE/'supplement.json',r)
