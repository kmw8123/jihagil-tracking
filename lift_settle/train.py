"""Fixed participant folds, no access to the development or reserved evaluation split."""
from hashlib import sha256
import numpy as np
from lift_inertial import signals,cross,model,run
from lift_inertial.signals import prior,require
from lift_causal import fusion
from . import wave
from .wave import HERE

def pins():
    return {k:sha256((HERE/k).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for k in
            ('wave.py','train.py','PLAN.md','../lift_causal/fusion.py','../lift_inertial/model.py','../lift_inertial/cross.py')}

def load():
    x,digest=signals.cache('train')
    _,labels,people,_=prior.rows('train',prior.assignment())
    truth=run.directions(labels)
    require(len(x)==1489 and len(set(people))==63,'Training only')
    return x,digest,truth,people

def train():
    stamps=pins()
    x,digest,y,who=load()
    folds=cross.groups(who,y)
    original=[model.pairs(row) for row in x]
    data=[wave.features(row) for row in x]
    base=[None]*len(x)
    out=[None]*len(x)
    splits=[]
    for k in range(3):
        train=np.where(folds!=k)[0]
        dev=np.where(folds==k)[0]
        clf,meta=wave.fit((data[i] for i in train),y[train])
        old,_=model.fit((x[i] for i in train),y[train])
        for chunk in range(0,len(dev),64):
            test=dev[chunk:chunk+64]
            scores=model.predict(clf,[data[i] for i in test])
            prev=model.predict(old,[original[i] for i in test])
            for i,sc,prior_sc in zip(test,scores,prev,strict=True):
                t=(np.arange(len(x[i]))+1.)/4
                out[i]=wave.events(data[i],sc,t)
                p=original[i]
                events=[(float(t[j]),int(j),int(d),float(prior_sc[np.searchsorted(p.index,j)])) for j,d in model.decide(p,prior_sc)]
                base[i]=fusion.replay([],events,len(x[i])/4,'missing')['wait']
        splits.append(dict(people=len(set(who[dev])),riders=len(set(who[dev][y[dev]!=0])),model=meta))
        print('fold',k,meta,flush=True)
    grid=[]
    for t in (.65,.75,.85,.90):
        for n in (2,3,4):
            preds=[wave.replay(a,len(row)/4,(t,n)) for a,row in zip(out,x,strict=True)]
            grid.append(dict(threshold=t,streak=n,**wave.score(preds,y)))
    best=max(grid,key=lambda q:(q['utility'],q['streak'],q['threshold']))
    _,final=wave.fit(data,y)
    require(stamps==pins(),'Code changed')
    doc=dict(source=stamps,split='train',input=digest,records=len(x),subjects=len(set(who)),folds=splits,
             baseline=wave.score(base,y),grid=grid,selection=best,model=final)
    run.save(HERE/'selection.json',doc)
    print(doc['baseline'],best)

if __name__=='__main__':train()
