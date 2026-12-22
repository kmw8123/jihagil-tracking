"""Expand real training marks into short IMU-aligned weak targets. Never score them."""
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from signal_match.tree import pack,infer,DEPTH
from signal_match.train import observations
from motion_bank.prepare import (ROOT,YEARS,VAL,N,PRIVATE,train_fixes,xy,load,save,
                                motion_file,checksum,verify)
from concurrent.futures import ProcessPoolExecutor

HERE=Path(__file__).resolve().parent
CONFIG=('combined','static','field')


def targets(d,y):
    t,step=d['t'],d['v']
    j=np.searchsorted(y[:,0],t).clip(1,len(y)-1)
    j-=(abs(y[j-1,0]-t)<abs(t-y[j,0])).astype(int)
    dt=abs(y[j,0]-t)
    k=t.searchsorted(y[j,0],side='right')
    total=np.cumsum(np.r_[0j,step])
    part=t.searchsorted(t,side='right')
    displacement=total[part]-total[k]
    delta=np.c_[displacement.real,displacement.imag]
    loc=xy(y[j],d['origin'])+delta
    floor=d['prior'][:,2]
    idx=np.maximum(k-1,0)
    valid=np.isfinite(d['prior']).all(1)
    reset=np.cumsum(np.r_[True,(floor[1:]!=floor[:-1])|~valid[1:]|~valid[:-1]])
    ok=valid&(floor==y[j,3])&(reset==reset[idx])
    use=(dt<=10.)&(t<=y[-1,0])&((dt<=1.)|ok)
    return np.c_[loc,y[j,3]],use,1./(1.+(dt/5.)**2),dt


def causal(x,v,key):
    if key=='static':return x
    seq=np.cumsum(np.r_[0j,v])
    dist=np.cumsum(np.r_[0.,abs(v)])
    i=np.arange(1,len(v)+1)
    extra=[]
    for n in (2,8,20):
        j=(i-n).clip(0)
        z=seq[i]-seq[j]
        extra.extend([z.real,z.imag,abs(z),dist[i]-dist[j]])
    return np.column_stack([x,*extra])


def bins(z,w):
    group=np.c_[np.rint(z[:,:2]/5.),z[:,2]]
    q,k=np.unique(group,axis=0,return_inverse=True)
    k=k.ravel()
    p=[np.bincount(k,weights=w*x)/np.bincount(k,weights=w) for x in z[:,:2].T]
    return np.c_[*p,q[:,2]],k


def examples(yr):
    for i,y in enumerate(train_fixes(yr)):
        d=load(motion_file(yr,i))
        r=observations((yr,'train',i),d['t'])
        p,good,w,dt=targets(d,y)
        yield p[good],w[good],dt[good],d['v'],good,r


def features(rows,key):
    pts,data,weight,gaps=[],[],[],[]
    for p,w,dt,v,g,r in rows:
        x,ok=r['field' if key=='field' else 'combined']
        keep=ok[g]
        pts.append(p[keep]);weight.append(w[keep])
        gaps.append(dt[keep])
        data.append(causal(x,v,key)[g][keep])
    z,w=np.vstack(pts),np.concatenate(weight)
    cells,label=bins(z,w)
    return np.vstack(data),cells,label,w,np.concatenate(gaps)


def file(yr,key):
    if yr not in YEARS or key not in CONFIG:raise ValueError((yr,key))
    return HERE/f'model_{yr}_{key}.npz'


def one(yr):
    rows=list(examples(yr))
    if len(rows)!=N[yr]:raise ValueError('Unexpected training size')
    report={}
    for key in CONFIG:
        x,cells,y,w,dt=features(rows,key)
        cols=np.ptp(x,axis=0)>1.e-7
        x=x[:,cols]
        clf=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
                                 random_state=17113,n_jobs=1,class_weight='balanced')
        clf.fit(x,y,sample_weight=w)
        model=pack(clf)
        test=x[::max(1,len(x)//1000)]
        np.testing.assert_allclose(clf.predict_proba(test),infer(model,test),rtol=0.,atol=1.e-10)
        model['keep']=cols
        dst=file(yr,key)
        if dst.exists():
            original=load(dst)
            for k in model:np.testing.assert_array_equal(original[k],model[k])
        else:np.savez_compressed(dst,**model)
        dest=PRIVATE.parent/'walking_signal01'/yr/(key+'.npz')
        save(dest,points=cells)
        report[key]=dict(training_traces=len(rows),samples=len(y),within2=int((dt<=2.).sum()),
                         features=x.shape[1],cells=len(cells),bytes=dst.stat().st_size,
                         hash=checksum(dst))
        print(yr,key,len(y),len(cells),dst.stat().st_size,flush=True)
    return report


def signature():
    return {n:checksum(ROOT/n) for n in ['walking_signal/PLAN.md','walking_signal/fit.py',
        'signal_match/tree.py','signal_match/features.py','motion_bank/prepare_lock.json',
        'signal_match/train.py','signal_match/motion.py']}


if __name__=='__main__':
    verify(HERE/'train_lock.json',signature())
    if PRIVATE.resolve().is_relative_to(ROOT.resolve()):raise ValueError('External cache required')
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'training.json',dict(zip(YEARS,pool.map(one,YEARS),strict=True)))
