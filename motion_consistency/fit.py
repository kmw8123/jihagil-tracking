"""Fit a rotation-tolerant candidate ranker from four cross-route folds per site."""
from collections import Counter
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from stride_field.train import row,hashes,trained,YEARS,train_fixes,split_indices
from stride_field.signature import profile,stack
from stride_field.predict import survey
from .control import manifest,get,pm,hashfile,HERE,OUT,setup,prediction,result
from .shape import local,query,match

MODEL=OUT/'shape.joblib'


def signature():
    return dict(hashes(),**{k:hashfile(HERE/(k+'.py')) for k in ('fit','shape')})


def one(year,sig):
    labels=list(train_fixes(year))
    samples=[row(get((year,'train',i),sig),y) for i,y in enumerate(labels)]
    blocks=[]
    counts=Counter(walks=len(labels),markers=sum(len(y)-1 for y in labels))
    seen=set()
    for _,ref,held in split_indices(labels):
        if set(ref)&set(held) or set(held)&seen or len(ref)+len(held)!=len(labels):
            raise ValueError('Fold overlap')
        seen.update(held)
        archive=local(stack([samples[j][0] for j in ref]))
        q=local(stack([samples[j][1] for j in held]))
        truth=np.concatenate([samples[j][2] for j in held])
        z,rot,ok,x=query(q,archive)
        distance=abs(z-truth[:,None])
        target=np.exp(-.5*(distance/3.)**2)
        counts.update(eligible=len(truth),pairs=int(ok.sum()),possible=int(((distance<=5.)&ok).any(1).sum()))
        blocks.append((x[ok],target[ok]))
    if len(seen)!=len(samples):
        raise ValueError('Missing walk')
    return tuple(np.concatenate(q) for q in zip(*blocks)),counts


def fit():
    OUT.mkdir(exist_ok=True,parents=True)
    src=signature()
    sig=manifest()
    sites={}
    data=[]
    for year in YEARS:
        xy,sites[year]=one(year,sig)
        data.append(xy)
        print('train',year,sites[year],flush=True)
    x,y=(np.concatenate(q) for q in zip(*data))
    total=sum(sites.values(),Counter())
    if total['walks']!=311 or total['markers']!=4032 or len(y)!=total['pairs']:
        raise ValueError('Changed training split')
    model=HistGradientBoostingRegressor(learning_rate=.085,max_leaf_nodes=15,
        max_iter=75,min_samples_leaf=55,l2_regularization=3.,
        early_stopping=False,random_state=42831).fit(x,y)
    if src!=signature():
        raise ValueError('Source changed during fit')
    joblib.dump(model,MODEL,compress=3)
    info=dict(source=src,sites=sites,total=total,features=x.shape[1],model=hashfile(MODEL))
    (OUT/'training.json').write_text(json.dumps(info,indent=2),'utf8')
    print('total',total,'features',x.shape[1],flush=True)


def model():
    log=result('training')
    if log['source']!=signature() or log['model']!=hashfile(MODEL):
        raise ValueError('Stale fit')
    return log,joblib.load(MODEL)


def path(job):
    if job not in pm.jobs():
        raise ValueError('Development only')
    return OUT/f'new-{job[0]}-{job[2]}.npz'


def predict():
    old,_=trained()
    _,p=setup()
    meta,scorer=model()
    sig=manifest()
    log=dict(model=meta['model'],survey={},files={},ticks=0)
    previous=None
    for i,job in enumerate(pm.jobs()):
        year=job[0]
        d=get(job,sig)
        obs=prediction(job,p)
        v,level=obs['v'],obs['level']
        if year!=previous:
            log['survey'][year]=old['sites'][year]['sha256']
            bank=local(survey(year,log['survey'][year]))
            previous=year
        q=local(profile(v,level,d['mag'],d['valid']))
        a=match(q,bank,scorer)
        dst=path(job)
        np.savez(dst,**a,v=v,level=level)
        log['files'][dst.name]=hashfile(dst)
        log['ticks']+=len(v)
        if i%10==9:
            print('validation',i+1,flush=True)
    if meta!=model()[0] or log['ticks']!=56533 or len(log['files'])!=63:
        raise ValueError('Reprocess all inputs')
    (OUT/'matched.json').write_text(json.dumps(log,indent=2),'utf8')
    print('ready',log['ticks'],flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit()
        predict()
