"""Build registered and anonymous survey scores out of route, including held-direction reversal."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from slot_signal.train import (file,aligned,motion_file,observations,causal,bins,DEPTH,ExtraTreesClassifier,
        train_fixes,dictionary,events,context,mix)
from slot_signal.validate import combine
from signal_match.gate import folds
from signal_match.score import seq,undirected
from signal_match.train import N
from .prepare import HERE,ROOT,OUT,YEARS,checksum,verify,load,save


def destination(yr,i):
    if yr not in YEARS or not 0<=i<N[yr] or OUT.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError('Only external training cache')
    return OUT/yr/f'held-train-{i:03}.npz'


def split_indices(markers):
    keys=[undirected(seq(y)) for y in markers]
    group=folds(markers)
    for s in range(4):
        a=np.flatnonzero(group!=s)
        b=np.flatnonzero(group==s)
        if set(keys[j] for j in a)&set(keys[j] for j in b):raise ValueError('Repeated survey')
        if len(a)==0 or len(b)==0:raise ValueError('Empty fold')
        yield s,a,b


def examples(yr,marks):
    rows=[]
    for j,y in enumerate(marks):
        d=load(motion_file(yr,j))
        _,z,g,w,_,_=aligned(d,y)
        x,ok=observations((yr,'train',j),d['t'])['combined']
        pack=load(file((yr,'train',j)))
        rows.append(dict(x=causal(x,d['v'],'combined').astype('f4'),ok=ok,g=g&ok,
                         z=z,w=w,pack=pack,t=d['t']))
    return rows


def classifier(x,y,w,seed):
    cols=np.ptp(x,axis=0)>1.e-7
    model=ExtraTreesClassifier(n_estimators=48,max_depth=DEPTH,min_samples_leaf=4,
                 random_state=seed,n_jobs=1,class_weight='balanced')
    model.fit(x[:,cols],y,sample_weight=w)
    return model,cols


def probability(model,x,ok,n):
    m,cols=model
    pred=np.zeros((len(x),n))
    if ok.any():pred[np.ix_(ok,m.classes_)]=m.predict_proba(x[ok][:,cols])
    return pred


def train(yr):
    marks=list(train_fixes(yr))
    rows=examples(yr,marks)
    info=[]
    for s,a,b in split_indices(marks):
        # Neither the selected slots nor the cell centers use the held-out trajectories.
        keys=dictionary([rows[j]['pack'] for j in a])
        def radio(row):
            return context(events(row['pack'],row['t'],keys))
        selected=[rows[j] for j in a]
        x,z,w=[np.concatenate([r[k][r['g']] for r in selected]) for k in ('x','z','w')]
        pts,y=bins(z,w)
        anon=classifier(x,y,w,17113)
        radio_train=[radio(row) for row in selected]
        f,valid=[np.concatenate([p[k][r['g']] for p,r in zip(radio_train,selected)]) for k in (0,1)]
        mobile=classifier(mix(x[valid],f[valid],'full'),y[valid],w[valid],71041) if valid.any() else None
        ticks=0
        for idx in b:
            r=rows[idx]
            q=probability(anon,r['x'],r['ok'],len(pts))
            f,ok=radio(r)
            if mobile is not None:
                h=probability(mobile,mix(r['x'],f,'full'),ok,len(pts))
                p=combine(q,h,ok,.5)
            else:p=q
            save(destination(yr,idx),pts=pts,p=p.astype('f4'),s=s)
            ticks+=len(q)
        info.append(dict(fold=s,train=len(a),held=len(b),targets=len(x),radio=int(valid.sum()),
                      slots=len(keys),classes=len(pts),ticks=ticks))
        print(yr,s,len(a),len(b),ticks,flush=True)
    return info


def lock():
    return {n:checksum(ROOT/n) for n in ('corridor_bank/crossfit.py','corridor_bank/LEARN.md',
        'slot_signal/train.py','slot_signal/features.py','signal_match/gate.py','survey_align/fit.py')}


if __name__=='__main__':
    verify(HERE/'crossfit_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:
        verify(HERE/'crossfit.json',dict(zip(YEARS,pool.map(train,YEARS),strict=True)))
