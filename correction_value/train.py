"""Estimate the value of following a past location. No development inputs."""
from collections import Counter
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from field_timing import proxy
from field_timing.train import read as history,unpack
from track_pool import crossfit as cf
from track_pool.train import measures
from aihub71420 import advantage_data as wifi
from aihub71420.timing import read as station
from tracking.train import xy
from .features import LAGS,prepare,choices,limit
from .storage import (HERE,OUT,YEARS,manifest,get,train_fixes,verified,hashfile,
                      version,read,save)

LEADS=np.array([2,4,8,12,16,20,24])
MODEL=OUT/'value.joblib'


def signature():
    return dict(version('features','train'),prior=cf.signature(),
                pool=hashfile(HERE.parent/'track_pool'/'pool.py'),
                proxy=hashfile(HERE.parent/'field_timing'/'proxy.py'),
                wifi=hashfile(HERE.parent/'aihub71420'/'advantage_data.py'))


def outcomes(start,z,t,end,velocity,move,target,before):
    """Loss only. Follow one transported seed from t+1, respecting the display cap."""
    if np.any(t>=end):
        raise ValueError('Non-positive lead')
    x=np.broadcast_to(start[:,None],z.shape).copy()
    residual=z-move[t,None]
    for k in range(1,int((end-t).max(initial=0))+1):
        j=np.minimum(t+k,end)
        x+=limit(residual+move[j,None]-x,velocity[j,None])*(t+k<=end)[:,None]
    after=abs(x-target[:,None])<=5.
    return np.where(after==before[:,None],0,np.where(after,1,2))


def examples(w,a,b,available,end,valid,target):
    data=prepare(w,a,b)
    t=end[:,None]-LEADS
    idx,delay=np.nonzero(valid[:,None]&data['ok'][end,None]&(t>=data['start'][end,None]))
    if not len(idx):
        return
    time=t[idx,delay]
    request=time[:,None]-LAGS
    if not np.isin(request[request>=0],available).all():
        raise ValueError('Incomplete training history')
    z,ok,x=choices(data,time)
    pos=data['screen']
    baseline=abs(pos[end]-target)<=5.
    labels=outcomes(pos[time],z,time,end[idx],w['active'],data['move'],target[idx],baseline[idx])
    window,action=np.nonzero(ok)
    weight=1./ok.sum(1)[window]
    count=np.bincount(idx,weights=ok.any(1),minlength=len(end))
    weight/=count[idx[window]]
    return (x[ok],labels[ok],weight,idx[window]),Counter(
        windows=int(ok.any(1).sum()),choices=len(action),markers=int((count>0).sum()),
        gains=int((labels[ok]==1).sum()),losses=int((labels[ok]==2).sum()),
        proxy_correct=int((valid&baseline&data['ok'][end]).sum()))


def balance(groups,n):
    x,y,w,idx=(np.concatenate(z) for z in zip(*groups))
    w/=np.bincount(idx,weights=w,minlength=n)[idx]
    if not np.allclose(np.bincount(idx,weights=w)[np.unique(idx)],1.):
        raise ValueError('Unbalanced marker weights')
    return x,y,w


def learn(pieces):
    x,y,w=(np.concatenate(z) for z in zip(*pieces))
    model=HistGradientBoostingClassifier(max_leaf_nodes=12,max_iter=65,min_samples_leaf=60,
        learning_rate=.085,early_stopping=False,l2_regularization=3.,random_state=714208)
    model.fit(x,y,sample_weight=w)
    np.testing.assert_array_equal(model.classes_,[0,1,2])
    return model,dict(markers=int(round(w.sum())),features=x.shape[1],
                      mass=np.bincount(y,weights=w).round(3).tolist())


def main():
    src=signature()
    first=history('crossfit')
    second=cf.read('crossfit')
    controls=history('proxy')
    radio=station('advantage-data')
    if (first['source']!=cf.old.signature() or second['source']!=src['prior']
            or controls['code']!=src['proxy'] or radio['source']!=src['wifi']):
        raise ValueError('Training inputs changed')
    info=dict(source=src,station_models=radio['models'],walks=0,markers=0,same_floor=0,
              sizes={},models={})
    sig=manifest()
    pieces={k:[] for k in cf.old.KINDS}
    for year in YEARS:
        for i,y in enumerate(train_fixes(year)):
            d=get((year,'train',i),sig)
            on=verified(wifi.train_file(year,i),radio['walks'])
            off=verified(proxy.file(year,i),controls['files'])
            np.testing.assert_array_equal(d['t'],on['t'])
            for w in (on,off):
                np.testing.assert_array_equal(d['active'],w['active'])
                np.testing.assert_array_equal(d['prior'][:,2],w['level'])
            target=xy(y[1:],d['origin'])
            q=target[:,0]+1j*target[:,1]
            end,valid=measures(d,y)
            info['walks']+=1
            info['markers']+=len(end)
            info['same_floor']+=int(valid.sum())
            for kind in pieces:
                a=verified(cf.old.file(year,i,kind),first['files'])
                b=verified(cf.path(year,i,kind),second['files'])
                np.testing.assert_array_equal(a['ticks'],b['ticks'])
                left,right=unpack(d,a),unpack(d,b)
                groups=[]
                for name,w in [('on',dict(on,fix=on[kind])),
                               ('off',dict(off,fix=np.full((len(d['t']),4),np.nan)))]:
                    block=examples(w,left,right,a['ticks'],end,valid,q)
                    if block is not None:
                        groups.append(block[0])
                        info['sizes'].setdefault(kind+'_'+name,Counter()).update(block[1])
                if groups:
                    pieces[kind].append(balance(groups,len(end)))
        print('walks',info['walks'],info['same_floor'],flush=True)
    if (info['walks'],info['markers'],info['same_floor'])!=(311,4032,3958):
        raise ValueError('Changed training roster')
    models={}
    for kind,blocks in pieces.items():
        models[kind],info['models'][kind]=learn(blocks)
        print(kind,info['models'][kind],flush=True)
    if len(models)!=2 or signature()!=src:
        raise ValueError('Training changed')
    OUT.mkdir(exist_ok=True,parents=True)
    joblib.dump(models,MODEL,compress=3)
    info['weights']=hashfile(MODEL)
    save('train',info)


def trained():
    meta=read('train')
    if meta['source']!=signature() or hashfile(MODEL)!=meta['weights']:
        raise ValueError('Different learner')
    return meta,joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
