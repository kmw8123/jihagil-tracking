"""Use a second, route-grouped classifier to reject short-lived adjacent floor overrides."""
from collections import Counter
import sys
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from . import landing as l,source,read,save,check,digest,LOCAL

WEIGHTS=LOCAL/'flight.joblib'
CUTS=(1.1,.8,.7,.6,.5,.4,0.)


def signature():
    return l.provenance()|source('flight.py FLIGHT.md landing-fit.json arrival.json')


def episodes(w):
    """One episode contributes unit mass even when numerous frames precede its next mark."""
    j=w['index']
    source=w['level']
    active=w['age']>=10
    boundaries=np.r_[True, np.diff(w['side'])!=0]|np.r_[True, np.diff(source)!=0]
    start=active&(boundaries|np.r_[True,~active[:-1]])
    group=start.cumsum()
    k=np.flatnonzero(start)
    target=j.searchsorted(k)
    keep=target<len(j)
    k,target=k[keep],target[keep]
    # Strictly under 35 seconds after allowing for up to half a tick of marker rounding.
    keep=j[target]-k<70
    x,y,weights=[],[],[]
    for t,i in zip(k[keep],target[keep],strict=True):
        a=np.arange(t,j[i]+1)
        a=a[(group[a]==group[t])&active[a]]
        check(len(a)>0 and np.all(w['side'][a]==w['side'][t]),'Mixed directions')
        x.append(w['x'][a])
        y.append(np.full(len(a),source[t]+w['side'][t]==w['truth'][i]))
        weights.append(np.full(len(a),1./len(a)))
    return x,y,weights


def fit(rows):
    parts=[episodes(w) for w in rows]
    x,y,weight=[np.concatenate([a for row in side for a in row]) for side in zip(*parts)]
    check(y.any() and not y.all(),'Insufficient episodes')
    model=ExtraTreesClassifier(n_estimators=144,min_samples_leaf=6,max_depth=9,random_state=71430,n_jobs=1)
    model.fit(x,y,sample_weight=weight/weight.mean())
    return model,dict(frames=len(y),episodes=round(float(weight.sum())),
                      positive=round(float(weight[y].sum())),features=x.shape[1])


def advance(d,p,q,cut):
    current=d['level']
    out=current.copy()
    last=active=hits=0
    for i,s in enumerate(d['side']):
        if not s or s!=last or (i and current[i]!=current[i-1]):
            active=hits=0
        last=s
        if not s:
            continue
        hits=hits+1 if d['age'][i]>=10 and p[i]>=.30 else 0
        if hits>=6 and q[i]>=cut:
            active=s
        if active:
            out[i]=current[i]+active
    return out


def objective(r,reference):
    extra=max(0,r['switches']-reference['switches'])
    return (r['correct']-.5*extra,-r['lost'],-r['switches'])


def main():
    src=signature()
    check(read('landing-fit')['policies'][read('landing-fit')['chosen']]==[.3,6],'First gate changed')
    rows=list(l.training())
    stats=[Counter() for _ in CUTS]
    for i in range(4):
        ref=[w for w in rows if w['group']!=i]
        first,_=l.train(ref)
        second,_=fit(ref)
        for w in (a for a in rows if a['group']==i):
            p,q=[model.predict_proba(w['x'])[:,1] for model in (first,second)]
            old=w['level'][w['index']]==w['truth']
            for r,cut in zip(stats,CUTS,strict=True):
                level=advance(w,p,q,cut)
                hit=level[w['index']]==w['truth']
                r.update(correct=int(hit.sum()),lost=int((old&~hit).sum()),fixed=int((~old&hit).sum()),
                         switches=int(np.count_nonzero(np.diff(level))))
    best=max(range(len(stats)),key=lambda j:objective(stats[j],stats[0]))
    model,counts=fit(rows)
    check(src==signature() and not WEIGHTS.exists() and
          stats[-1]==read('landing-fit')['counts'][3],'First gate mismatch or existing weights')
    joblib.dump(model,WEIGHTS,compress=1)
    save('flight-fit',dict(source=src,weights=digest(WEIGHTS),samples=counts,cuts=CUTS,
                           scores=stats,chosen=best))
    print(counts,stats,CUTS[best],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
