"""Train on real markers, with the incumbent and challenger evaluated on identical clocks."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from survey_mix.fit import serialize
from future_risk import trees
from magnetic_fix.verify import validate
from . import train,features as ft,check,stamp,save,read,SITES

NAMES=('base','route','phone')


def version():
    return train.version()|stamp('POLICY.md train.json features.py fit.py policy.py '
        '../survey_reverse/fusion.py ../survey_reverse/cross.py ../yaw_anchor/motion.py '
        '../route_transfer/online.py ../future_risk/trees.py ../survey_mix/fit.py')


def utility(d):
    return .65*(d<=5.)+.25*(d<=3.)+.1*np.exp(-.5*(d/4.)**2)


def examples(w,d,name):
    t=d['t']
    a=d[name]
    b=ft.proposal(a,d['v'],d['raw'],d['quality'])
    x=ft.features(a,b,d['v'],d['raw'],d['quality'])
    marks=w['mark'][1:]
    j=t.searchsorted(marks[:,0],side='right')-1
    mask=(j>=0)&(marks[:,0]-t[j]<=.501)&(a[j,2]==marks[:,3])&np.isfinite(a[j]).all(1)
    da,db=[abs(ft.xy(track)[j]-w['z'][1:]) for track in (a,b)]
    y=utility(db)-utility(da)
    return x[j][mask],y[mask],np.column_stack([da,db])[mask]


def train_model(x,y,w):
    reg=HistGradientBoostingRegressor(random_state=714381,max_iter=76,learning_rate=.065,
        max_leaf_nodes=10,l2_regularization=6.,min_samples_leaf=85,early_stopping=False)
    reg.fit(x,y,sample_weight=w/w.mean())
    return reg


def diagnose(y,d,scores):
    a,b=d.T
    enabled=scores>.075
    new=np.where(enabled,b,a)
    return Counter(n=len(y),before=int((a<=5.).sum()),always=int((b<=5.).sum()),
        choice=int((new<=5.).sum()),enabled=int(enabled.sum()),
        gained=int(((a>5.)&(new<=5.)).sum()),lost=int(((a<=5.)&(new>5.)).sum()))


def main():
    src=version()
    files=train.ready()
    full=train.sv.rt.p.ready()
    records=[]
    for s in SITES:
        for i,w in enumerate(train.sv.rt.p.train(s,full)):
            d=train.load(s,i,files)
            np.testing.assert_array_equal(d['t'],w['t'])
            for name in NAMES:
                x,y,dist=examples(w,d,name)
                records.append((x,y,dist,np.full(len(y),s),np.full(len(y),name)))
        print('features',s,flush=True)
    x,y,dist,sites,methods=[np.concatenate(a) for a in zip(*records,strict=True)]
    w=np.where(methods=='base',2.,1.)
    pred=np.full(len(y),np.nan)
    for s in SITES:
        q=sites==s
        model=train_model(x[~q],y[~q],w[~q])
        pred[q]=model.predict(x[q])
    check(np.isfinite(pred).all(),'Incomplete folds')
    cv={}
    for k in NAMES:
        m=methods==k
        cv[k]=diagnose(y[m],dist[m],pred[m])
        print(k,dict(cv[k]),flush=True)
    model=train_model(x,y,w)
    doc=serialize(model,'gain')
    validate(doc,'gain',ft.WIDTH,76)
    np.testing.assert_allclose(model.predict(x),trees.predict(doc,x),rtol=0.,atol=1.e-12)
    check(src==version(),'Source changed')
    save('weights',dict(source=src,model=doc))
    save('fit',dict(source=src|stamp('weights.json'),rows=len(y),sites=len(SITES),cv=cv))


def load():
    meta=read('fit')
    check(meta['source']==version()|stamp('weights.json'),'Stale gate')
    weights=read('weights')
    check(weights['source']==version(),'Weight provenance')
    bank=weights['model']
    validate(bank,'gain',ft.WIDTH,76)
    return bank


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
