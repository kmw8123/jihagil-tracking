"""Predict incremental utility at an upcoming measured marker from current evidence.

Future inertial increments only simulate a proposed decision for the loss.
Neither the horizon nor the marker position is a feature.
"""
from collections import Counter
import json
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from tracking.train import xy
from stride_field.records import YEARS,manifest,get,hashfile,train_fixes,pm
from stride_field.merge import HISTORY as ALIGN
from . import proxy,crossfit
from .crossfit import OUT,HERE,KINDS
from .evidence import evidence,LAGS
from .audit import admissible,pos

MODEL=OUT/'timing-model.joblib'
LEADS=np.array([0,2,4,6,8,10,12])


def read(name):
    return json.loads((OUT/(name+'.json')).read_text('utf8'))


def verified(path,files):
    if hashfile(path)!=files[path.name]:
        raise ValueError('Unrecognised cache entry')
    return pm.load(path)


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('train','proxy','audit','crossfit','evidence')}


def unpack(d,part):
    n=len(d['t'])
    p=dict(level=d['prior'][:,2],v=d['active'])
    for name in ['route','z']:
        a=part[name]
        p[name]=np.zeros((n,a.shape[1]),dtype=a.dtype)
        p[name][part['ticks']]=a
    return p


def reward(distance):
    return .78*(distance<=5.)+.15*(distance<=3.)+.07*np.exp(-distance/6.)


def simulate(w,a,time,at):
    """Intervene at time, transport this one fix, and stop at the real label."""
    delta=at-time
    if np.any(delta<0) or np.any(time<1):
        raise ValueError('Invalid forecast window')
    base=pos(w['screen'])
    prior=base[time-1].copy()
    target=a['position'][time].copy()
    for n in range(int(delta.max(initial=0))+1):
        active=delta>=n
        j=time[active]+n
        step=w['active'][j]
        if n:
            target[active]+=step
        diff=target[active]-prior[active]
        bound=np.where(abs(step)<.2,1.,1.5)
        prior[active]+=diff*np.minimum(1.,bound/abs(diff).clip(.001))
    return prior


def rows(d,w,p,marks,ticks):
    a,active,x=evidence(w,p)
    t=d['t']
    idx=t.searchsorted(marks[1:,0],side='right')-1
    valid=(idx>=0)&(marks[1:,0]-t[idx]<=.501)&(w['screen'][idx,2]==marks[1:,3])
    j=idx[:,None]-LEADS
    to=np.maximum(j,0)
    f=w['screen'][:,2]
    ok=admissible(w,a)
    boundary=np.cumsum(np.r_[True,(f[1:]!=f[:-1])|~ok[:-1]|~ok[1:]])
    eligible=(j>0)&valid[:,None]&active[to]&(boundary[to]==boundary[idx,None])
    ri,ci=np.nonzero(eligible)
    if not len(ri):
        return None
    time=j[ri,ci]
    at=idx[ri]
    requested=time[:,None,None]-LAGS[None,:,None]-ALIGN[None,None,:]
    if not np.isin(requested[requested>=0],ticks).all():
        raise ValueError('Uncomputed past input')
    loc=xy(marks[1:],d['origin'])
    truth=(loc[:,0]+1j*loc[:,1])[ri]
    # All candidate features were evaluated before computing these labels.
    error=abs(simulate(w,a,time,at)-truth)
    existing=abs(pos(w['screen'])[at]-truth)
    y=reward(error)-reward(existing)
    weight=1./eligible.sum(1)[ri]
    return x[time],y,weight,at-time,ri


def fit(blocks,now):
    examples=[]
    count=Counter()
    for x,y,w,offset,mark in blocks:
        keep=offset==0 if now else np.ones(len(y),bool)
        if not keep.any():
            continue
        total=np.ones_like(w[keep]) if now else w[keep]
        examples.append((x[keep],y[keep],total))
        count.update(markers=len(np.unique(mark[keep])),decisions=int(keep.sum()),
            gains=int((y[keep]>.5).sum()),losses=int((y[keep]<-.5).sum()))
    x,y,w=(np.concatenate(q) for q in zip(*examples))
    if abs(w.sum()-count['markers'])>.0001:
        raise ValueError('Unequal marker weights')
    model=HistGradientBoostingRegressor(max_iter=75,max_leaf_nodes=9,min_samples_leaf=45,
        learning_rate=.075,l2_regularization=4.,early_stopping=False,random_state=9281)
    model.fit(x,y,sample_weight=w)
    count['features']=x.shape[1]
    return model,count


def main():
    sig=manifest()
    train=read('crossfit')
    controls=read('proxy')
    if train['source']!=crossfit.signature() or controls['code']!=hashfile(HERE/'proxy.py'):
        raise ValueError('Recreate independent predictions')
    if int(LEADS.max()+LAGS.max()+ALIGN.max())>crossfit.HISTORY:
        raise ValueError('Need more training history')
    meta=dict(source=signature(),sizes={},walks=0,markers=0,pairs=train['pairs'])
    data={kind:[] for kind in KINDS}
    for yr in YEARS:
        for i,y in enumerate(train_fixes(yr)):
            d=get((yr,'train',i),sig)
            w=verified(proxy.file(yr,i),controls['files'])
            meta['walks']+=1
            meta['markers']+=len(y)-1
            for kind in KINDS:
                part=verified(crossfit.file(yr,i,kind),train['files'])
                batch=rows(d,w,unpack(d,part),y,part['ticks'])
                if batch is not None:
                    data[kind].append(batch)
        print('training',yr,meta['walks'],flush=True)
    models={}
    for kind in KINDS:
        for now in (True,False):
            name=kind+('_now' if now else '_future')
            models[name],meta['sizes'][name]=fit(data[kind],now)
    if meta['walks']!=311 or meta['markers']!=4032 or signature()!=meta['source']:
        raise ValueError('Changed sources or training inputs')
    joblib.dump(models,MODEL,compress=3)
    meta['weights']=hashfile(MODEL)
    print(meta['sizes'],flush=True)
    (OUT/'train.json').write_text(json.dumps(meta,indent=2),'utf8')


def trained():
    meta=read('train')
    if meta['weights']!=hashfile(MODEL) or meta['source']!=signature():
        raise ValueError('Freeze the training implementation')
    return meta,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
