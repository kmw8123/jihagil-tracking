"""Fit two visit comparators without any development trajectories or absolute identifiers."""
from pathlib import Path
from collections import Counter
import joblib,json
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from signal_sequence import history as h,early,prepare as p,train
from . import pool

HERE=Path(__file__).resolve().parent
OUT=p.ROOT/'visit-signal'
MODEL=OUT/'rank.joblib'


def version():
    return {k:p.hashfile(HERE/k) for k in ('pool.py','train.py','PLAN.md')}|dict(previous=early.version(),
        inputs=p.hashfile(p.OUT/'prepared.json'))


def dump(f,obj):
    f.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


def examples(year,files):
    rows=p.train(year,files)
    labels=[u['mark'] for u in rows]
    log={}
    cases={True:[],False:[]}
    for key,indices in [('route',train.split_indices),('session',train.sessions)]:
        seen=set()
        a=Counter()
        for _,ref,q in indices(labels):
            if seen&set(q) or set(q)&set(ref) or len(ref)+len(q)!=len(rows):
                raise ValueError('Invalid references')
            seen.update(q)
            ids,banks=pool.survey(rows,ref)
            x=h.join([pool.marker(rows[i],ids) for i in q])
            a.update(walks=len(q),marks=len(x['z']))
            for enabled in cases:
                for i,z,arr,cols in pool.batches(x,banks,enabled):
                    err=abs(z-x['z'][i,None])
                    hit=err<=5.
                    y=.65*np.exp(-.5*(err/3.2)**2)+.35*hit
                    cases[enabled].append((arr.reshape(-1,arr.shape[2]),y.ravel(),cols))
                    if enabled:
                        a.update(pairs=y.size,support=int(hit.any(1).sum()),positive=int(hit.sum()))
        if len(seen)!=len(rows):
            raise ValueError('Missing fold')
        log[key]=a
    return cases,log


def fit(data):
    a,y,n=zip(*data,strict=True)
    if len(set(n))!=1:
        raise ValueError('Variable feature count')
    x=np.concatenate(a)
    truth=np.concatenate(y)
    models={}
    for k,m in [('single',n[0]),('multi',x.shape[1])]:
        models[k]=HistGradientBoostingRegressor(max_leaf_nodes=18,min_samples_leaf=45,
            learning_rate=.085,max_iter=90,early_stopping=False,random_state=714310,
            l2_regularization=2.5).fit(x[:,:m],truth)
    return models,dict(rows=len(x),single=n[0],multi=x.shape[1])


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    src=version()
    files=p.ready()
    report={}
    data={True:[],False:[]}
    for yr in p.YEARS:
        a,log=examples(yr,files)
        print(yr,log['session'],flush=True)
        report[yr]=log
        for k in data:
            data[k].extend(a[k])
    out,info={},{}
    for enabled,key in ((True,'joint'),(False,'motion')):
        out[key],info[key]=fit(data[enabled])
        print(key,info[key],flush=True)
    if version()!=src:
        raise ValueError('Source changed')
    for k in ('session','route'):
        if sum(v[k]['marks'] for v in report.values())!=4032:
            raise ValueError('Incomplete training records')
    joblib.dump(out,MODEL)
    dump(HERE/'training.json',dict(weights=p.hashfile(MODEL),source=src,counts=report,models=info))


def trained():
    a=json.loads((HERE/'training.json').read_text('utf8'))
    if a['source']!=version() or a['weights']!=p.hashfile(MODEL):
        raise ValueError('Stale visit weights')
    return a,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
