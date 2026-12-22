"""Learn which tracker to trust from training references. No coordinates or hardware IDs as features."""
import numpy as np
from scipy.signal import lfilter
import json
from pathlib import Path
from tracking.source import LOCAL,ROOT,sha,dump
from tracking.evaluate import evaluate,metrics

HERE=Path(__file__).resolve().parent
YEARS=['2020','2022','2025']
def rows(part):
    for year in YEARS:
        for name in sorted((LOCAL/year/'candidate_cache_v1').glob(part+'-*.npz')):
            with np.load(name) as f:yield year,dict(f)
def errors(item,name):
    path=item[name].copy()
    path[~item["valid"]]=np.nan
    return evaluate(item['t'],path,item['y'],item['origin'])
def samples():
    xx=[];yy=[];wt=[]
    for year,d in rows('train'):
        u,v=(errors(d,k)[:,0] for k in ['pf','beam'])
        use=np.isfinite(u+v)
        ix=np.searchsorted(d['t'],d['y'][1:,0],side='right')-1
        benefit=lambda x:.55*(x<=5)+.45*np.exp(-x/6)
        X=d['x'][ix[use]]
        advantages=benefit(v[use])-benefit(u[use])
        xx.append(X);yy.append(advantages);wt.extend([year]*len(advantages))
    if len(xx)!=239:raise ValueError(f"Incomplete training cache ({len(xx)}/239)")
    year=np.array(wt);w=np.zeros(len(wt))
    for k in YEARS:w[year==k]=len(wt)/(3*np.sum(year==k))
    return np.vstack(xx),np.concatenate(yy),w

def learn(kind,train):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    X,y,w=train
    mu=X.mean(0);sigma=X.std(0).clip(.05)
    Z=np.clip((X-mu)/sigma,-5,5)
    if kind=='ridge':
        estimator=Ridge(alpha=64.)
    else:
        estimator=MLPRegressor(hidden_layer_sizes=(24,8),activation='tanh',solver='adam',alpha=.14,
                       learning_rate_init=.006,random_state=489,early_stopping=False,
                       max_iter=160,tol=.0002,n_iter_no_change=18,batch_size=96)
    estimator.fit(Z,y,sample_weight=w)
    if kind=='ridge':params=[(estimator.coef_[:,None],np.array([estimator.intercept_]))]
    else:params=list(zip(estimator.coefs_,estimator.intercepts_))
    model=dict(kind=kind,mean=mu.tolist(),std=sigma.tolist(),
               weights=[[a.tolist(),b.tolist()] for a,b in params])
    np.testing.assert_allclose(predict(X,model),estimator.predict(Z),atol=1.e-8)
    info=dict(rows=len(y),train_mae=float(abs(predict(X,model)-y).mean()),
             history=getattr(estimator,'loss_curve_',[]))
    return model,info

def predict(X,model):
    Z=np.clip((X-model['mean'])/model['std'],-5,5)
    for j,(a,b) in enumerate(model['weights']):
        if j:Z=np.tanh(Z)
        Z=Z@np.array(a)+b
    return Z[:,0]

def gate(d,m,threshold):
    margin=lfilter([.2],[1.,-.8],predict(d['x'],m))
    choice=False
    out=d['pf'].copy()
    switch=0
    for i,v in enumerate(margin):
        if choice and v<-threshold or not choice and v>threshold:
            choice=not choice
            switch+=1
        if choice:out[i]=d['beam'][i]
    return out,switch

def compare(records,models):
    groups={};upper=0;changes={};jumps={};eta=0
    for d in records:
        variants={k:d[k] for k in ('pf','beam','hybrid')}
        for k,(m,threshold) in models.items():
            variants[k],num=gate(d,m,threshold)
            changes[k]=changes.get(k,0)+num
        both=[]
        for k,path in variants.items():
            e=errors({**d,'pred':path},'pred')
            groups.setdefault(k,[]).append(e)
            jumps[k]=jumps.get(k,0)+int((np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1)>5).sum())
            if k in ('pf','beam'):both.append((e[:,0]<=5)&(e[:,1]==1))
        upper+=int(np.logical_or(*both).sum())
        eta+=len(d['t'])*.5
    return dict(metrics={k:metrics(np.vstack(v)) for k,v in groups.items()},
                oracle_joint=upper,changes=changes,jumps_over_5m=jumps,seconds=eta)

def main():
    train=samples()
    configs={};curves={}
    for kind in ['ridge','mlp']:
        model,info=learn(kind,train)
        curves[kind]=info
        for th in [.04,.12]:
            configs[f'{kind}{th}']=(model,th)
    val=list(rows('validation'))
    if len(val)!=39:raise ValueError("Incomplete validation cache")
    byyear={k:compare([d for y,d in val if y==k],configs) for k in YEARS}
    allresults=compare([d for y,d in val],configs)
    score=lambda key:np.mean([m['metrics'][key]['joint_pct'] for m in byyear.values()])
    best=max(configs,key=score)
    dump(HERE/'weights.json',dict(model=configs[best][0],threshold=configs[best][1]))
    dump(HERE/'validation.json',dict(training=curves,byyear=byyear,combined=allresults,
         macro={k:float(score(k)) for k in allresults['metrics']},selected=best,
         weights_sha256=sha(HERE/'weights.json')))
    print(best,{k:v['joint'] for k,v in allresults['metrics'].items()},allresults['oracle_joint'])
if __name__=='__main__':main()
