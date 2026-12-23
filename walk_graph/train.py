"""Train a two-radius reliability model from measured training marks on excluded routes."""
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
import joblib
from passability import load
from . import folds,quality,stamp,save,read,digest,check,SITES,LOCAL

INPUTS=('signal','drawing')


def version(mode):
    return folds.version(mode)|stamp('TRUST.md quality.py train.py cross-'+mode+'.json '
                                    '../passability/__init__.py ../wall_field/atlas.py')


def fit(x,y):
    model=ExtraTreesRegressor(n_estimators=112,max_features=.48,min_samples_leaf=7,
                              max_depth=16,random_state=71437,n_jobs=1)
    check(len(x)==len(y)>0 and y.shape==(len(x),2) and np.isfinite(x).all()
          and np.isin(y,[0.,1.]).all() and np.all(y[:,0]<=y[:,1]),'Bad labels')
    return model.fit(x,y)


def example(w,a,layers):
    np.testing.assert_array_equal(a['t'],w['t'])
    features=quality.features(quality.inputs(a),layers)
    markers=w['mark'][1:]
    ix=a['t'].searchsorted(markers[:,0],side='right')-1
    check(len(ix)>0 and ix.min()>=0 and np.all(np.diff(ix)>0)
          and (markers[:,0]-a['t'][ix]<=.501).all(),'Marker time')
    ok=a['base'][ix,2]==markers[:,3]
    d=abs(quality.xy(a['raw_graph'])[ix[ok]]-w['z'][1:][ok])
    check(np.isfinite(d).all(),'Nonfinite training error')
    return {k:v[ix[ok]] for k,v in features.items()}|dict(target=np.c_[d<=3.,d<=5.].astype(float))


def materialize(mode):
    data={}
    source=folds.ready(mode)
    prepared=folds.g.p.ready()
    for site in SITES:
        layers=load(site)
        train=folds.g.p.train(site,prepared)
        rows=[example(w,folds.load(mode,site,i,source),layers) for i,w in enumerate(train)]
        data[site]={k:np.vstack([r[k] for r in rows]) for k in rows[0]}
    check(source==folds.ready(mode) and prepared==folds.g.p.ready(),'Changed inputs')
    return data


def merged(data,key,skip=None):
    return np.vstack([data[s][key] for s in SITES if s!=skip])


def grade(pred,y,base):
    check(pred.shape==y.shape and len(y) and np.isfinite(pred).all()
          and np.all((pred>=0.)&(pred<=1.00001)) and (pred[:,0]<=pred[:,1]+1.e-10).all(),
          'Invalid score')
    report={}
    for j,r in enumerate(('3','5')):
        q=pred[:,j]
        truth=y[:,j]
        bins=np.minimum(4,(q*5).astype(int))
        grouped=[]
        for i in range(5):
            use=bins==i
            grouped.append(dict(n=int(use.sum()),correct=int(truth[use].sum()),mass=round(float(q[use].sum()),6)))
        report[r]=dict(n=len(y),correct=int(truth.sum()),bins=grouped,
                       mse=round(float(((truth-q)**2).mean()),7),
                       flat_mse=round(float(((truth-base[:,j])**2).mean()),7))
    return report


def path(mode):
    check(mode in ('phone','research'),'Not a training partition')
    return LOCAL/('confidence-'+mode+'.joblib')


def models(mode):
    doc=read('model-'+mode)
    f=path(mode)
    check(doc['source']==version(mode) and digest(f)==doc['weights'],'Stale model')
    return joblib.load(f)


def main(mode):
    src=version(mode)
    data=materialize(mode)
    meta={}
    networks={}
    y=merged(data,'target')
    check(y.shape==(3958,2),'Coverage')
    for key in INPUTS:
        predictions=[]
        constant=[]
        report={}
        for hold in SITES:
            other=merged(data,'target',hold)
            model=fit(merged(data,key,hold),other)
            q=model.predict(data[hold][key])
            flat=np.broadcast_to(other.mean(0),q.shape)
            report[hold]=grade(q,data[hold]['target'],flat)
            predictions.append(q)
            constant.append(flat)
        grade_all=grade(np.vstack(predictions),y,np.vstack(constant))
        x=merged(data,key)
        networks[key]=fit(x,y)
        meta[key]=dict(features=x.shape[1],folds=report,pooled=grade_all)
        print(mode,key,x.shape,grade_all['5']['mse'],grade_all['5']['flat_mse'],flush=True)
    f=path(mode)
    check(src==version(mode),'Changed source')
    with f.open('xb') as f0:
        joblib.dump(networks,f0,compress=1)
    save('model-'+mode,dict(source=src,weights=digest(f),mode=mode,estimators=112,inputs=meta))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
