"""Fit a preference only on cross-fitted development predictions."""
import numpy as np
from tracking.train import xy
from field16 import assessment
from . import compute, prepare, combine, decision, HERE, stamps, read
from .prepare import sv


def source():
    return compute.source() | stamps('preference.py combine.py decision.py '
        '../route_transfer/online.py ../field16/assessment.py ../tracking/train.py')


def labels(label,base,cloud):
    _,_,t,origin,y=label
    k=t.searchsorted(y[1:,0],side='right')-1
    if (k<0).any() or np.max(y[1:,0]-t[k])>.501:
        raise ValueError('Different clock')
    e,n=xy(y[1:],origin).T
    truth=e+1j*n
    def reward(d):
        return .5*np.exp(-.5*(d/5.)**2)+.35*(d<=5.)+.15*(d<=3.)
    a=base[k,0]+1j*base[k,1]
    diff=reward(abs(truth-cloud[k,0]))-reward(abs(truth-a))
    return k,np.where(base[k,2]==y[1:,3],diff,0.)


def main():
    src=source()
    data={}
    for i in sv.ALL:
        a,b=prepare.load(i)
        data[i]={}
        for m in decision.PRIMARY:
            q=compute.load('development',i,m,'angle')
            x=combine.features(b[m],a[m+'_age'],q,a,b['w'])
            data[i][m]=x,b[m],q[0]
    ref=assessment.labels('development')
    rows={}
    for i,items in data.items():
        rows[i]=[]
        for x,base,cloud in items.values():
            k,y=labels(ref[i],base,cloud)
            rows[i].append((x[k],y))
    models={}
    for omit in (*sv.ROUTES,None):
        train=[pair for i in sv.split(omit)[0] for pair in rows[i]]
        x,y=[np.concatenate(p) for p in zip(*train,strict=True)]
        coef=combine.fit(x,y)
        models[str(omit)]=dict(n=len(y),records=len(train)//3,
                              routes=[r for r in sv.ROUTES if r!=omit],
                              coefficients=coef.tolist())
    if src!=source():
        raise ValueError('Source changed')
    sv.train.dump(HERE/'preference.json',dict(source=src,folds=models))


def load(i):
    info=read('preference')
    if info['source']!=source():
        raise ValueError('Retrain preference')
    return np.array(info['folds'][str(i[0] if i in sv.ALL else None)]['coefficients'])


if __name__=='__main__':
    main()
