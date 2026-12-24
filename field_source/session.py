"""Hold out whole training recordings. No packet arrays in training or prediction."""
from hashlib import sha256
import json,time
from collections import Counter
import numpy as np
from sklearn import __version__
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from signal_match import train,features,gate
from survey_mix import survey
from . import archive as ar
from .core import check,explain


def version():
    keys=('session.py archive.json ../signal_match/gate.py ../survey_mix/survey.json '
          '../survey_mix/survey.py ../aihub71420/advantage_data.py ../signal_sequence/prepare.py')
    return ar.version()|{k:sha256((ar.HERE/k).read_bytes()).hexdigest() for k in keys.split()}


def folds(labels):
    check(set(labels)==set(range(4)),'Four cohorts required')
    for k in range(4):
        old=[i for i,v in enumerate(labels) if v!=k]
        new=[i for i,v in enumerate(labels) if v==k]
        check(len(old)+len(new)==len(labels) and not set(old)&set(new),'Split overlap')
        yield old,new


def data(site,i,files,meta):
    job=site,'train',i
    ar.job_ok(job)
    d=ar.prev.read(ar.prev.sr.path(job),'t active prior origin start ref')
    m=ar.labels(job,files)
    t=d['t']
    fn=survey.path(site,i)
    check(survey.digest(fn)==meta[fn.name],'Unverified split')
    fold=int(ar.prev.read(fn,'fold')['fold'])
    # Select individual channels before any feature extraction.
    with np.load(train.source(job),allow_pickle=False) as a, np.load(train.target(job),allow_pickle=False) as b:
        x,ok=features.magnetic(t,a['ACCE'],b['MAGN'])
    idx=m[:,0].searchsorted(t).clip(1,len(m)-1)
    idx-=(abs(t-m[idx-1,0])<abs(t-m[idx,0])).astype(int)
    use=ok&(abs(t-m[idx,0])<=2.)&(t<=m[-1,0])
    labels=np.c_[train.xy(m,d['origin']),m[:,3]]
    return (d,x,ok),(x[use],labels[idx[use]]),m,fold


def fit(examples):
    x=np.vstack([a for a,b in examples])
    pts,y=np.unique(np.vstack([b for a,b in examples]),axis=0,return_inverse=True)
    keep=np.ptp(x,axis=0)>1.e-7
    net=ExtraTreesClassifier(n_estimators=64,max_depth=train.DEPTH,min_samples_leaf=3,
                            random_state=31187,n_jobs=1,class_weight='balanced')
    net.fit(x[:,keep],y.reshape(-1))
    return pts,keep,net


def predict(fit,x,ok):
    pts,keep,net=fit
    p=net.predict_proba(x[:,keep])
    p[~ok]=0.
    return pts,p


def site_run(site,files,meta,h):
    obs,examples,marks,ids=zip(*(data(site,i,files,meta) for i in range(ar.prev.count(site,'train'))))
    # Reproduce one original route-held-out fold per building before changing only the split.
    ref,test=next(folds(gate.folds(marks)))
    prior=fit([examples[k] for k in ref])
    for i in test:
        pts,p=predict(prior,*obs[i][1:])
        x,q=ar.original((site,'train',i))
        check(np.array_equal(pts,x) and np.allclose(p,q,atol=1.e-9,rtol=0.),'Archive parity')
    del prior
    frozen={}
    for ref,query in folds(ids):
        classifier=fit([examples[k] for k in ref])
        for i in query:
            d,x,ok=obs[i]
            pts,p=predict(classifier,x,ok)
            view=ar.forecast(d,pts,p,i==query[0])
            ar.digest(h,pts,p)
            check(i not in frozen,'Duplicate query')
            frozen[i]=((d['t'],d['prior'][:,2],view,d['origin']),pts,p)
    check(len(frozen)==len(obs),'Lost queries')
    result=Counter()
    for i in range(len(obs)):
        result.update(ar.score((site,'train',i),*frozen[i],files))
    explain(result)
    return result,len(test)


def main():
    started=time.monotonic()
    src=version()
    original=json.loads((ar.HERE/'archive.json').read_text('utf8'))
    check(original['source']==ar.version(),'Stale source')
    files=ar.prev.rp.p.ready()
    meta=survey.ready()
    h=sha256()
    result=Counter()
    sites={}
    checks=0
    for s in ar.YEARS:
        row,n=site_run(s,files,meta,h)
        checks+=n
        sites[s]=row
        result.update(row)
        print('Sessions',s,result['walks'],row['smooth'],round(time.monotonic()-started,1),flush=True)
    explain(result)
    check(all(result[k]==original['results']['train']['all'][k] for k in
              ('prior','walks','ticks','n','same')) and version()==src and files==ar.prev.rp.p.ready()
          and meta==survey.ready(),'Coverage or version')
    ar.save('session',dict(source=src,candidate_digest=h.hexdigest(),prefix=20,original_checks=checks,
                           sklearn=__version__,sites=sites,all=result))
    print(dict(result),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
