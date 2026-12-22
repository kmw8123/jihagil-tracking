"""Use only training marks, never interpolation, to teach the corridor selection network."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from corridor_bank.train import (train_fixes,folds,destination,motion_file,inertial,apply_guard,
                                 load_config,clock,train,infer,YEARS)
from signal_path.train import model
from signal_path.survey import atlas_file,read
from signal_path.texture import Atlas
from gap_control.prepare import ROOT,OUT as TEMP,load,save,verify,checksum
from .path import context,extract

HERE=Path(__file__).resolve().parent
OUT=TEMP.parent/'route_lattice01'


def examples(yr):
    if yr not in YEARS or OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External only')
    return OUT/yr/'training.npz'


def build(yr):
    marks=list(train_fixes(yr))
    fold=folds(marks)
    rows=[]
    for s in range(4):
        atlas=Atlas(load(atlas_file(yr,s)))
        for idx in np.flatnonzero(fold==s):
            j=int(idx);job=(yr,'train',j)
            y=marks[j]
            held=load(destination(yr,j))
            if held['s']!=s:raise ValueError('Fold mixup')
            d=load(motion_file(yr,j))
            t=d['t']
            i=t.searchsorted(y[1:,0],side='right')-1
            ok=(i>=0)&(y[1:,0]-t[i]<=.501)&np.isfinite(d['prior'][i]).all(1)
            ok&=d['prior'][i,2]==y[1:,3]
            if not ok.any():continue
            i,truth=clock(d,np.vstack([y[0],y[1:][ok]]))
            move=apply_guard(inertial(job,d),d['v'],*load_config())
            obs=read(job,t,atlas.data['keys'])
            c=context(d['prior'],move,held['pts'],held['p'].astype(float),obs,atlas)
            z,valid,x=extract(c,atlas,i)
            rows.append((x,valid,abs(z-truth[:,None]),np.full(len(i),s)))
    x,mask,err,fold=(np.concatenate(v) for v in zip(*rows))
    if not (np.isfinite(x).all() and np.isfinite(err).all() and mask.any(1).all()):
        raise ValueError('Invalid inputs')
    save(examples(yr),x=x,mask=mask,err=err,fold=fold)
    print(yr,len(x),int(mask.sum()),flush=True)
    return dict(walks=len(marks),marks=len(x),candidates=int(mask.sum()),
                folds=np.bincount(fold).tolist(),features=x.shape[2],
                possible=int(((err<=5.)&mask).any(1).sum()))


def fit():
    rows=[load(examples(yr)) for yr in YEARS]
    x,mask,err=(np.concatenate([r[k] for r in rows]) for k in ('x','mask','err'))
    net,curve=train(x,mask,err,epochs=26)
    sha=model(net,HERE/'model.npz')
    w=infer(x,mask,net)
    return dict(marks=len(x),available=int(mask.sum()),hidden=net['bias'].size,
                features=x.shape[2],loss=curve,hash=sha,
                training_only=int((err[np.arange(len(x)),w.argmax(1)]<=5.).sum()))


def lock():
    return {n:checksum(ROOT/n) for n in ('route_lattice/path.py','route_lattice/train.py',
        'route_lattice/PLAN.md','signal_path/atlas.json','signal_path/atlas_lock.json',
        'signal_path/texture.py','corridor_bank/network.py','corridor_bank/crossfit.json',
        'corridor_bank/crossfit_lock.json','vertical_stride/guard.json')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        result=dict(zip(YEARS,pool.map(build,YEARS),strict=True))
    verify(HERE/'examples.json',result)
    learned=fit()
    print(learned)
    verify(HERE/'training.json',learned)
