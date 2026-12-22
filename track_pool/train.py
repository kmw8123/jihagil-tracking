"""Joint location reliability learned at true markers, never on interpolated paths."""
from collections import Counter
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from aihub71420 import advantage_data as radio
from aihub71420.timing import read as station
from tracking.train import xy
from field_timing.train import unpack,verified,read as history
from stride_field.records import manifest,get,train_fixes
from .crossfit import HERE,OUT,YEARS,hashfile,path,read,signature as source,old
from .pool import inputs,history as window,early,evidence,K

LEAD=np.array([0,4,8,12])
BUNDLE=OUT/'scores.joblib'


def signature():
    return dict(crossfit=source(),**{k:hashfile(HERE/(k+'.py')) for k in ('pool','train')})


def measures(d,marks):
    # Causal positions are computed before attaching labels. Only loss uses future increments.
    t=d['t']
    end=t.searchsorted(marks[1:,0],side='right')-1
    valid=(end>=0)&(marks[1:,0]-t[end]<=.501)&(d['prior'][end,2]==marks[1:,3])
    return end,valid


def scenarios(d,a,b,raw,end,valid,marks,rng):
    ia,ib=a['ticks'],b['ticks']
    np.testing.assert_array_equal(ia,ib)
    first=unpack(d,a)
    second=unpack(d,b)
    floor=first['level']
    v=d['active']
    w=inputs(v,floor,np.zeros(len(v),bool),raw,first,second)
    j=end[:,None]-LEAD
    keep=valid[:,None]&(j>=w['start'][end,None])
    idx,delay=np.nonzero(keep)
    if not len(idx):
        return
    time=j[idx,delay]
    requested=time[:,None]-np.arange(0,25,2)
    if not np.isin(requested[requested>=0],ia).all():
        raise ValueError('Incomplete earlier query')
    # Masking is assigned per marker before the two horizons are compared.
    rf=rng.uniform(size=len(end))
    sparse=rng.integers(60,size=len(end))
    label=xy(marks[1:],d['origin'])
    target=(label[:,0]+1j*label[:,1])[idx]
    remaining=w['move'][end[idx]]-w['move'][time]
    for short in (False,True):
        h=window(w,time,short)
        tick=time[:,None,None]-np.arange(h['w'].shape[1])[None,:,None]*2-np.arange(2)
        use=(rf[idx,None,None]>=.5)|((rf[idx,None,None]>=.33)&(tick%60==sparse[idx,None,None]))
        h['w'][:,:,-2:]*=use
        z,g,ok=early(h)
        # Score the same location function on ordinary alternatives near a seed.
        # No screen correctness, true position or fixture identity enters these perturbations.
        angle=rng.uniform(0.,2*np.pi,(len(time),4))
        extra=z[:,:1]+np.array([1.5,3.,5.,9.])*np.exp(1j*angle)
        z=np.c_[z,extra]
        g=np.c_[g,np.zeros_like(extra)]
        ok=np.c_[ok,np.repeat(ok[:,:1],4,axis=1)]
        x,older,recent=evidence(h,z,g)
        ok&=(older>=1)&(recent>=1)
        if not ok.any():
            continue
        error=abs(z+(1.+g)*remaining[:,None]-target[:,None])
        reward=.70*(error<=5.)+.15*(error<=3.)+.15*np.exp(-.5*(error/4.)**2)
        # Equal marker mass over available times, then candidates at that time.
        weight=ok/ok.sum(1,keepdims=True).clip(1)
        counts=np.bincount(idx,weights=ok.any(1),minlength=len(end))
        weight/=counts[idx,None].clip(1)
        if abs(weight.sum()-(counts>0).sum())>1.e-6:
            raise ValueError('Unbalanced loss')
        yield ('short' if short else 'long'),(x[ok],reward[ok],weight[ok].astype('f4')),Counter(
            labels=int((counts>0).sum()),windows=int(ok.any(1).sum()),points=int(ok.sum()),
            inside=int((ok&(error<=5.)).sum()))


def learn(blocks):
    x,y,w=(np.concatenate(c) for c in zip(*blocks))
    forest=HistGradientBoostingRegressor(max_leaf_nodes=15,max_iter=105,
        min_samples_leaf=95,l2_regularization=3.,learning_rate=.075,
        early_stopping=False,random_state=71420)
    forest.fit(x,y,sample_weight=w)
    return forest


def main():
    prior=history('crossfit')
    other=read('crossfit')
    wifi=station('advantage-data')
    if (prior['source']!=old.signature() or other['source']!=source()
            or wifi['source']!=hashfile(HERE.parent/'aihub71420'/'advantage_data.py')):
        raise ValueError('Input versions')
    info=dict(source=signature(),walks=0,markers=0,same_floor=0,sizes={},
              station_models=wifi['models'])
    data={}
    rng=np.random.default_rng(714206)
    sig=manifest()
    for year in YEARS:
        for i,y in enumerate(train_fixes(year)):
            d=get((year,'train',i),sig)
            w=verified(radio.train_file(year,i),wifi['walks'])
            np.testing.assert_array_equal(d['t'],w['t'])
            np.testing.assert_array_equal(d['active'],w['active'])
            np.testing.assert_array_equal(d['prior'][:,2],w['level'])
            end,valid=measures(d,y)
            info['walks']+=1
            info['markers']+=len(end)
            info['same_floor']+=int(valid.sum())
            for kind in old.KINDS:
                a=verified(old.file(year,i,kind),prior['files'])
                b=verified(path(year,i,kind),other['files'])
                for name,block,count in scenarios(d,a,b,w[kind],end,valid,y,rng):
                    key=kind+'_'+name
                    data.setdefault(key,[]).append(block)
                    info['sizes'].setdefault(key,Counter()).update(count)
        print('walks',info['walks'],info['markers'],flush=True)
    if (info['walks'],info['markers'],info['same_floor'])!=(311,4032,3958):
        raise ValueError('Training records changed')
    models={}
    for name,blocks in data.items():
        models[name]=learn(blocks)
        print(name,info['sizes'][name],flush=True)
    if len(models)!=4 or info['source']!=signature():
        raise ValueError('Incomplete fit')
    info['features']=int(next(iter(models.values())).n_features_in_)
    joblib.dump(models,BUNDLE,compress=3)
    info['weights']=hashfile(BUNDLE)
    (OUT/'train.json').write_text(json.dumps(info,indent=2),'utf8')


def trained():
    meta=read('train')
    if meta['source']!=signature() or hashfile(BUNDLE)!=meta['weights']:
        raise ValueError('Changed learner')
    return meta,joblib.load(BUNDLE)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
