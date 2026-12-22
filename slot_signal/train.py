"""Fit radio-only and fused survey forests on the same horizontal targets as step_align."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from survey_align.fit import (train_fixes,aligned,motion_file,observations,causal,bins,DEPTH,
                             ExtraTreesClassifier,pack,infer,path)
from .extract import file,load,save,OUT,HERE,ROOT,YEARS,N,verify,checksum,signature
from .features import dictionary,events,context

VARIANTS=('mobile','full')


def catalogue(yr):
    if yr not in YEARS:raise ValueError('Unknown survey')
    return OUT/yr/'catalogue.npz'


def fitted(yr,variant):
    if yr not in YEARS or variant not in VARIANTS:raise ValueError('Unknown model')
    return OUT/yr/(variant+'.npz')


def prepare(yr):
    packets=[load(file((yr,'train',i))) for i in range(N[yr])]
    keys=dictionary(packets)
    save(catalogue(yr),keys=keys)
    features=[];loc=[];weights=[];active=[];powers=[]
    for i,y in enumerate(train_fixes(yr)):
        d=load(motion_file(yr,i))
        x,ok=observations((yr,'train',i),d['t'])['combined']
        _,z,use,w,_,_=aligned(d,y)
        valid=ok&use
        entry=events(packets[i],d['t'],keys)
        radio,ready=context(entry)
        powers.append(radio[valid])
        features.append(causal(x,d['v'],'combined')[valid])
        loc.append(z[valid]);weights.append(w[valid]);active.append(ready[valid])
    w=np.concatenate(weights)
    centers,y=bins(np.vstack(loc),w)
    np.testing.assert_array_equal(centers,load(path(yr,'align'))['points'])
    return np.vstack(features),np.vstack(powers),w,y,np.concatenate(active)


def mix(x,r,variant):
    # Last twelve columns are the forward/inertial summaries, kept in both branches.
    if variant not in VARIANTS:raise ValueError(variant)
    data=x if variant=='full' else x[:,-12:]
    return np.column_stack([r,data])


def fit(yr):
    x,r,w,y,ready=prepare(yr)
    report=dict(samples=len(y),radio_targets=int(ready.sum()),slots=r.shape[1]//2,
                classes=int(y.max()+1),models={})
    if not ready.any():return report
    for variant in VARIANTS:
        allrows=mix(x,r,variant)
        use=ready
        keep=np.ptp(allrows[use],axis=0)>1.e-7
        u=allrows[use][:,keep].astype('f4')
        clf=ExtraTreesClassifier(n_estimators=64,max_depth=DEPTH,min_samples_leaf=4,
                     random_state=71041,n_jobs=1,class_weight='balanced',max_features='sqrt')
        clf.fit(u,y[use],sample_weight=w[use])
        m=pack(clf)
        test=u[::max(1,len(u)//700)]
        np.testing.assert_allclose(infer(m,test),clf.predict_proba(test),rtol=0.,atol=1.e-10)
        # Preserve original georeferenced class indices even when a cell had no known radio.
        m['cls']=clf.classes_[m['cls']].astype('i2')
        m['shape'][1]=report['classes']
        m['keep']=keep
        np.testing.assert_allclose(infer(m,test)[:,clf.classes_],clf.predict_proba(test),rtol=0.,atol=1.e-10)
        f=fitted(yr,variant)
        if f.exists():
            old=load(f)
            for k,v in m.items():np.testing.assert_array_equal(old[k],v)
        else:np.savez_compressed(f,**m)
        report['models'][variant]=dict(sha256=checksum(f),supported=len(clf.classes_),width=int(keep.sum()))
    print(yr,report,flush=True)
    return report


def lock():
    return {n:checksum(ROOT/n) for n in ('slot_signal/prepare_lock.json','slot_signal/TRAIN.md',
        'slot_signal/train.py','slot_signal/features.py','survey_align/training.json',
        'survey_align/fit.py','signal_match/tree.py')}


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',signature())
    verify(HERE/'training_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'training.json',dict(zip(YEARS,pool.map(fit,YEARS),strict=True)))
