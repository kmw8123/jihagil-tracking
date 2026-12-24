"""Learn the utility of a surveyed signal cell from route-disjoint training replays."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from survey_mix.fit import serialize
from future_risk import trees
from magnetic_fix.verify import validate
from . import bank,stamp,check,read,save

WIDTH=56
SPEC=dict(random_state=714397,max_iter=84,max_leaf_nodes=10,min_samples_leaf=70,
          learning_rate=.07,l2_regularization=7.,early_stopping=False)


def version():
    return stamp('bank.json fit.py ../survey_mix/fit.py ../future_risk/trees.py '
                 '../magnetic_fix/verify.py')


def reset(a):
    return np.maximum.accumulate(np.where(np.r_[True,a[1:]!=a[:-1]],np.arange(len(a)),0))


def features(d):
    check(set(d)=={'t','v','z','level','ok','score','x'},'Unlabeled cell bank only')
    floor=d['level']
    start=reset(floor)
    n=len(d['z'])
    out=np.zeros((n,8,WIDTH),'f4')
    u=d['v'].cumsum()[::2]
    z=d['z']-u[:,None]
    for begin in range(0,n,96):
        i=np.arange(begin,min(begin+96,n))
        k=i[:,None]-np.arange(16)
        good=2*k>=start[2*i,None]
        k=k.clip(0)
        valid=d['ok'][k]&good[:,:,None]
        score=d['score'][k]
        delta=abs(z[i,:,None,None]-z[k][:,None,:,:])
        near=(delta<=3.5)&valid[:,None,:,:]
        far=(delta>6.)&valid[:,None,:,:]
        peak=np.where(near,score[:,None,:,:],0.).max(3)
        alt=np.where(far,score[:,None,:,:],0.).max(3)
        support=(near&(score[:,None,:,:]>=.25)).any(3)
        weight=np.where(valid[:,None,:,:],score[:,None,:,:],0.)/(1.+(delta/3.)**2)
        distance=weight.max(3)
        raw=d['score'][i]
        recent=[raw,raw-raw.max(1,keepdims=True),alt[:,:,0],(raw[:,:,None]<raw[:,None,:]).sum(2)]
        for m in (3,8,16):
            available=valid[:,:m].any(2).sum(1,keepdims=True)
            count=available.clip(1)
            p=peak[:,:,:m]
            a=alt[:,:,:m]
            recent.extend([p.sum(2)/count,p.max(2),support[:,:,:m].sum(2)/count,
                          (p>a).sum(2)/count,(p-a).sum(2)/count,
                          distance[:,:,:m].sum(2)/count,np.broadcast_to(available,p.shape[:2])])
        out[i]=np.concatenate([d['x'][i],np.stack(recent,axis=2)],axis=2)
    check(np.isfinite(out).all(),'Invalid features')
    return out


def utility(r):
    return .60*(r<=5.)+.25*(r<=3.)+.15*np.exp(-.5*(r/4.)**2)


def examples(d,y,target):
    x=features(d)
    t=d['t']
    u=d['v'].cumsum()
    f=d['level']
    idx=t.searchsorted(y[:,0],side='right')-1
    check(np.all(idx>=0) and np.all(y[:,0]-t[idx]<=.501),'Training clock')
    start=reset(f)
    train=[]
    for lag,w in ((0,1.),(1,.6),(2,.35),(4,.15)):
        j=(idx//2-lag).clip(0)
        ok=d['ok'][j]&((idx//2>=lag)&(2*j>=start[idx])&(f[idx]==y[:,3]))[:,None]
        r=abs(d['z'][j]+(u[idx]-u[2*j]-target)[:,None])
        weights=w/ok.sum(1,keepdims=True).clip(1)
        train.append((x[j][ok],utility(r[ok]),np.broadcast_to(weights,ok.shape)[ok]))
        if not lag:
            test=x[j],ok,d['score'][j],r
    return train,test


def train(rows):
    x,y,w=[np.concatenate(v) for v in zip(*(a for t,_ in rows for a in t),strict=True)]
    model=HistGradientBoostingRegressor(**SPEC).fit(x,y,sample_weight=w/w.mean())
    doc=serialize(model,'gain')
    validate(doc,'gain',WIDTH,SPEC['max_iter'])
    np.testing.assert_allclose(trees.predict(doc,x),model.predict(x),rtol=0.,atol=1.e-10)
    return doc,len(y)


def predict(doc,x,ok):
    y=np.zeros(ok.shape)
    if ok.any():
        y[ok]=trees.predict(doc,x[ok]).clip(0.,1.)
    return y


def compare(rows,doc):
    sums=Counter()
    for _,(x,ok,p,r) in rows:
        q=predict(doc,x,ok)
        sums.update(marks=len(r),available=int(ok.any(1).sum()))
        for k,m in [('generic',p),('local',q),('blend',.5*(p+q)),('possible',-r)]:
            j=np.where(ok,m,-np.inf).argmax(1)
            dist=np.where(ok.any(1),r[np.arange(len(r)),j],np.inf)
            sums.update({k+str(b):int((dist<=b).sum()) for b in (3,5)})
    return sums


def main():
    src=version()
    idx=bank.ready()
    manifest=bank.st.ready()
    samples={}
    for s in bank.SITES:
        samples[s]=[]
        for i,w in enumerate(bank.st.training(s,manifest)):
            d=bank.load(s,i,idx)
            d.pop('fold')
            samples[s].append(examples(d,w['mark'][1:],w['z'][1:]))
    folds={}
    for hold in samples:
        train_rows=sum((r for s,r in samples.items() if s!=hold),[])
        model,_=train(train_rows)
        folds[hold]=compare(samples[hold],model)
        print(hold,dict(folds[hold]),flush=True)
    model,n=train(sum(samples.values(),[]))
    total=sum(folds.values(),Counter())
    print('all',n,dict(total))
    check(total['marks']==1551 and version()==src,'Changed labels')
    save('weights',dict(source=src,spec=SPEC,samples=n,folds=folds,total=total,model=model))


def load():
    out=read('weights')
    check(out['source']==version() and out['spec']==SPEC,'Retrain ranker')
    validate(out['model'],'gain',WIDTH,SPEC['max_iter'])
    return out['model']


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
