"""Only training targets use the observed end of a horizontal walk."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from walking_signal.fit import (train_fixes,motion_file,targets,xy,bins,observations,causal,load,
           ROOT,PRIVATE,YEARS,VAL,N,pack,infer,DEPTH,ExtraTreesClassifier,verify,checksum,save)

HERE=Path(__file__).resolve().parent
OUT=PRIVATE.parent/'survey_align01'
KEYS=('align','root','both')


def aligned(d,y):
    pts,use,w,dt=targets(d,y)
    t=d['t']
    z=np.cumsum(np.r_[0j,d['v']])
    tick=t.searchsorted(y[:,0],side='right')
    xy0=xy(y,d['origin'])
    true=np.diff(xy0[:,0]+1j*xy0[:,1])
    step=np.diff(z[tick])
    ratio=true/np.where(abs(step)>.01,step,1.+0j)
    ok=(abs(step)>=5.)&(abs(true)>=5.)&(np.abs(np.angle(ratio))<=np.pi/4)
    ok &= (abs(ratio)>=1/1.5)&(abs(ratio)<=1.5)&(np.diff(y[:,3])==0.)
    floor=d['prior'][:,2]
    for k in np.flatnonzero(ok):
        n=tick[k]
        if tick[k+1]>len(t) or n>=tick[k+1] or not (floor[n:tick[k+1]]==y[k,3]).all():
            ok[k]=False
    chord2=abs(step)**2
    reliability=chord2/(chord2+8.**2)
    k=(y[:,0].searchsorted(t)-1).clip(0,len(y)-2)
    near=k+(abs(y[k+1,0]-t)<abs(t-y[k,0])).astype(int)
    rel=z[1:]-z[tick[near]]
    shift=(ratio[k]-1.)*rel*reliability[k]
    shift*=np.minimum(1.,3./np.maximum(abs(shift),1.e-9))
    shift[~(ok[k]&use)]=0.
    return pts,pts+np.c_[shift.real,shift.imag,np.zeros(len(shift))],use,w,dt,ok


def path(yr,key):
    if yr not in YEARS or key not in KEYS:raise ValueError('Unknown model')
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External only')
    return OUT/yr/(key+'.npz')


def one(yr):
    xs=[];a=[];b=[];weights=[];nr=0;kept=0
    for i,y in enumerate(train_fixes(yr)):
        d=load(motion_file(yr,i))
        x,valid=observations((yr,'train',i),d['t'])['combined']
        original,adjusted,take,w,dt,good=aligned(d,y)
        take &= valid
        xs.append(causal(x,d['v'],'combined')[take])
        nr+=len(good);kept+=int(good.sum())
        a.append(original[take]);b.append(adjusted[take]);weights.append(w[take])
    x=np.vstack(xs)
    cols=np.ptp(x,axis=0)>1.e-7
    x=x[:,cols]
    w=np.concatenate(weights)
    orig=np.vstack(a)
    new=np.vstack(b)
    diff=np.linalg.norm(new-orig,axis=1)
    report=dict(records=len(xs),segments=nr,accepted=kept,samples=len(x),
                shifted=int((diff>.001).sum()),max_shift=round(float(diff.max()),6),
                over_one=int((diff>1.).sum()),models={})
    for key in KEYS:
        pts,y=bins(orig if key=='root' else new,w)
        sample=w.copy()
        if key!='align':sample*=np.sqrt(np.bincount(y)[y])
        clf=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
            random_state=17113,n_jobs=1,class_weight='balanced')
        clf.fit(x,y,sample_weight=sample)
        m=pack(clf)
        v=x[::max(1,len(x)//600)]
        np.testing.assert_allclose(infer(m,v),clf.predict_proba(v),rtol=0.,atol=1.e-10)
        m['keep']=cols
        f=path(yr,key)
        f.parent.mkdir(parents=True,exist_ok=True)
        if f.exists():
            old=load(f)
            for k,q in dict(m,points=pts).items():np.testing.assert_array_equal(old[k],q)
        else:np.savez_compressed(f,**m,points=pts)
        report['models'][key]=dict(classes=len(pts),hash=checksum(f))
        print(yr,key,len(pts),flush=True)
    return report


def signature():
    return {n:checksum(ROOT/n) for n in ('survey_align/PLAN.md','survey_align/fit.py',
         'walking_signal/fit.py','walking_signal/training.json','signal_match/tree.py')}


if __name__=='__main__':
    verify(HERE/'train_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'training.json',dict(zip(YEARS,pool.map(one,YEARS),strict=True)))
