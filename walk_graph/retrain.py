"""Compare training on wider surveys with and without prior-dependent quality features."""
import sys
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from . import coverage,train,quality,stamp,save,read,check,digest,LOCAL,SITES

VARIANTS=('four','isolated','four_isolated')


def version(mode):
    return coverage.version(mode)|train.version(mode)|stamp('retrain.py four-'+mode+'.json model-'+mode+'.json')


def isolated(x):
    # Only graph/nearest candidate evidence and its own map footprint.
    # Remove base's location, motion, support, disagreement and drawing distance.
    if x.ndim!=2 or x.shape[1]!=120:
        raise ValueError('Unexpected feature set')
    keep=np.ones(x.shape[1],bool)
    keep[[2,5,8,11,14]]=False
    for t in range(4):
        keep[18+t*18+np.array([4,6,7,10,14])]=False
    keep[90:].reshape(-1,6)[:,3:]=False
    return x[:,keep]


def path(mode):
    check(mode in ('phone','research'),'Training only')
    return LOCAL/('wider-'+mode+'.joblib')


def models(mode):
    report=read('wider-'+mode)
    loc=path(mode)
    check(version(mode)==report['source'] and digest(loc)==report['weights'],'Model mismatch')
    return joblib.load(loc)


def make(mode,sig):
    views={}
    reports={}
    labels={}
    for method,reader in (('two',coverage.folds),('four',coverage)):
        files=reader.ready(mode)
        features=[]
        outcomes=[]
        for s in SITES:
            layers=train.load(s)
            rows=coverage.g.p.train(s,sig)
            for i,w in enumerate(rows):
                a=reader.load(mode,s,i,files)
                record=train.example(w,a,layers)
                features.append(record['drawing'])
                outcomes.append(record['target'])
        check(files==reader.ready(mode),'Modified fold')
        x=np.vstack(features)
        y=np.vstack(outcomes)
        check(len(x)==len(y)==3958,'Training coverage')
        reports[method]=dict(samples=len(y),near=int(y[:,0].sum()),correct=int(y[:,1].sum()))
        if method=='four':
            views['four']=x
            labels['four']=y
        key='isolated' if method=='two' else 'four_isolated'
        views[key]=isolated(x)
        labels[key]=y
        print(mode,method,reports[method],flush=True)
    return views,labels,reports


def main(mode):
    src=version(mode)
    sig=coverage.g.p.ready()
    views,labels,counts=make(mode,sig)
    prior=read('model-'+mode)['inputs']['drawing']['pooled']
    check(counts['two']['near']==prior['3']['correct'] and counts['two']['correct']==prior['5']['correct'],
          'Changed reference training')
    models={name:train.fit(views[name],labels[name]) for name in VARIANTS}
    check(src==version(mode) and sig==coverage.g.p.ready(),'Changed data')
    dst=path(mode)
    with dst.open('xb') as f:
        joblib.dump(models,f,compress=1)
    save('wider-'+mode,dict(mode=mode,source=src,weights=digest(dst),counts=counts,
                            features={k:int(x.shape[1]) for k,x in views.items()}))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
