"""Fit translation scores with measured training fixes and held-route signal fields."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from corridor_bank.train import (train_fixes,folds,destination,motion_file,inertial,apply_guard,
                                load_config,clock,train,infer)
from causal_audit.isolated import isolated
from .prepare import HERE,ROOT,YEARS,OUT,load,verify,checksum,save
from .survey import read,atlas_file,lock as atlas_lock
from .texture import Atlas,query,chunks


def example_cache(yr):
    if yr not in YEARS or OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External only')
    return OUT/yr/'examples.npz'


def examples(yr):
    y=list(train_fixes(yr))
    group=folds(y)
    rows=[]
    rand=np.random.default_rng(6112)
    for s in range(4):
        atlas=Atlas(load(atlas_file(yr,s)))
        for k in np.flatnonzero(group==s):
            j=int(k)
            marks=y[j]
            job=(yr,'train',j)
            held=load(destination(yr,j))
            if held['s']!=s:raise ValueError('Fold mismatch')
            d=load(motion_file(yr,j))
            t=d['t']
            i=t.searchsorted(marks[1:,0],side='right')-1
            valid=(i>=0)&(marks[1:,0]-t[i]<=.501)&np.isfinite(d['prior'][i]).all(1)
            valid&=d['prior'][i,2]==marks[1:,3]
            if not valid.any():continue
            i,true=clock(d,np.vstack([marks[0],marks[1:][valid]]))
            delta=apply_guard(inertial(job,d),d['v'],*load_config())
            d.update(pts=held['pts'],p=held['p'].astype(float),delta=delta)
            seed=isolated(dict(d,v=delta),d['pts'],d['p'],i)
            obs=read(job,t,atlas.data['keys'])
            ctx=query(d,obs,atlas)
            # Perturb the proposed center, never the training mark or the observed motion.
            dx=np.exp(2j*np.pi*rand.random(len(i)))*rand.uniform(1.,5.,len(i))
            for aug,position in enumerate((seed,seed+dx)):
                start=0
                for idx,(z,x) in chunks(ctx,atlas,i,position):
                    err=abs(z-true[start:start+len(idx),None])
                    start+=len(idx)
                    rows.append((x,err,np.full(len(x),aug),np.full(len(x),s)))
    x,err,aug,fold=(np.concatenate(v) for v in zip(*rows))
    if not np.isfinite(x).all() or not np.isfinite(err).all():raise ValueError('Training data')
    save(example_cache(yr),x=x,err=err,aug=aug,fold=fold)
    print(yr,x.shape,flush=True)
    return dict(marks=int((aug==0).sum()),folds=np.bincount(fold[aug==0]).tolist(),
                perturbed=int(aug.sum()),features=x.shape[-1],candidates=x.shape[1])


def model(net,path):
    if path.exists():
        a=load(path)
        assert set(net)==set(a)
        for k in net:np.testing.assert_array_equal(net[k],a[k])
    else:np.savez_compressed(path,**net)
    return checksum(path)


def fit():
    rows=[load(example_cache(yr)) for yr in YEARS]
    x,e,a=(np.concatenate([r[k] for r in rows]) for k in ('x','err','aug'))
    report={}
    for key,mask in [('direct',a==0),('augmented',a>=0)]:
        u=x[mask]
        err=e[mask]
        use=np.ones(err.shape,bool)
        net,curve=train(u,use,err,epochs=26)
        sha=model(net,HERE/f'{key}.npz')
        p=infer(u,use,net)
        np.testing.assert_allclose(p.sum(1),1.,atol=2.e-6)
        after=err[np.arange(len(p)),p.argmax(1)]
        report[key]=dict(rows=len(u),features=u.shape[-1],trained_choice_only=int((after<=5.).sum()),
                 center=int((err[:,0]<=5.).sum()),exists=int((err.min(1)<=5.).sum()),loss=curve,sha256=sha)
        print(key,report[key]['center'],report[key]['trained_choice_only'],curve[0],curve[-1],flush=True)
    return report


def lock():
    return {k:checksum(ROOT/k) for k in ('signal_path/LEARN.md','signal_path/train.py',
          'signal_path/texture.py','signal_path/atlas_lock.json','signal_path/atlas.json',
          'corridor_bank/crossfit.json','corridor_bank/network.py','vertical_stride/guard.json')}


if __name__=='__main__':
    verify(HERE/'atlas_lock.json',atlas_lock())
    verify(HERE/'train_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'examples.json',dict(zip(YEARS,pool.map(examples,YEARS),strict=True)))
    verify(HERE/'training.json',fit())
