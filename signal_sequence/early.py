"""Forecast the next landmark using histories that end three seconds before known arrivals."""
import joblib
import numpy as np
from collections import Counter
from threadpoolctl import threadpool_limits
from . import history as h,pair,prepare as p,train,predict

LEAD=6
MODEL=p.OUT/'approach.joblib'


def version():
    return dict(early=p.hashfile(p.HERE/'early.py'),base=train.version(),predict=predict.version())


def before(f):
    i=np.arange(len(f))
    return np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],i,0))


def encode(w,v,f,ticks,keys,mode):
    if not len(f) or len(w['t'])!=len(f) or not np.isfinite(w['t']).all() or not np.allclose(
            np.diff(w['t']),.5,atol=1.e-6,rtol=0):
        raise ValueError('Forecast requires a half-second clock')
    if not len(ticks):
        # Preserve column shapes when a survey has no examples on a stable floor.
        return h.pick(encode(w,v,f,np.array([0]),keys,mode),slice(0,0))
    x=h.shape(w,v,f,ticks)
    idx=ticks[:,None]-h.LAGS
    start=before(f)
    spans=start[ticks]
    for k,ids in enumerate(keys):
        tag=('wifi','ble')[k]
        # Clear rolling peaks at floor changes. Do not cut radio streams at marker times.
        a=np.zeros((len(f),max(1,len(ids))),dtype='f4')
        select=(w['kind']==k)&(w['age']<=5.)&(w['db']>-104.)
        if mode=='sparse':
            select&=w['selected']
        elif mode!='full':
            raise ValueError('Expected active receiver')
        if len(ids) and select.any():
            z=w['source'][select]
            time=w['time'][select]
            i=w['t'].searchsorted(time)
            order=ids.argsort()
            slot=order[ids[order].searchsorted(z).clip(max=len(order)-1)]
            ok=(i<len(a))&(time>w['t'][0]-.5)&(ids[slot]==z)
            amp=(104.+w['db'][select])*np.exp(-w['age'][select]/12.)
            np.maximum.at(a,(i[ok],slot[ok]),amp[ok])
        raw=a.copy()
        for lag in range(1,min(10,len(a))):
            live=(np.arange(lag,len(f))-lag>=start[lag:])
            np.maximum(a[lag:],raw[:-lag]*live[:,None],out=a[lag:])
        data=a[idx.clip(0)]*(idx>=spans[:,None])[:,:,None]
        x[tag]=data
        x[tag+'_unit']=h.unit(np.maximum(data-5.,0.)**1.4)
    return {k:(a.astype('f4') if a.dtype.kind=='f' else a) for k,a in x.items()}|dict(floor=f[ticks])


def row(w,keys):
    y=w['mark'][1:]
    f=w['f']
    last=w['t'].searchsorted(y[:,0],side='right')-1
    use=(last>=LEAD)&(y[:,0]-w['t'][last]<=.501)&(f[last]==y[:,3])&(last-LEAD>=before(f)[last])
    last=last[use]
    i=last-LEAD
    d=np.cumsum(w['v'])
    x=encode(w,w['v'],f,i,keys,'full')
    return x|dict(z=w['z'][1:][use],remaining=d[last]-d[i])


def active(x):
    return np.any(x['wifi_unit'][:,:2],axis=(1,2))|np.any(x['ble_unit'][:,:2],axis=(1,2))


def data(year,files):
    rows=p.train(year,files)
    markers=[w['mark'] for w in rows]
    log={}
    batches=[]
    for name,split in [('route',train.split_indices),('session',train.sessions)]:
        count=Counter()
        held=set()
        for _,ref,q in split(markers):
            if set(ref)&set(q) or held&set(q) or len(ref)+len(q)!=len(rows):
                raise ValueError('Fold overlap')
            held.update(q)
            keys=h.channels([rows[j] for j in ref])
            bank=h.join([row(rows[j],keys) for j in ref])
            x=h.join([row(rows[j],keys) for j in q])
            count.update(same_level=len(x['z']))
            x=h.pick(x,active(x))
            count.update(usable=len(x['z']))
            for sl,z,ok,a in pair.batches(x,bank,True):
                dist=abs(z-x['z'][sl,None])
                y=.65*np.exp(-.5*(dist/3.2)**2)+.35*(dist<=5.)
                batches.append((a[ok],y[ok]))
                count.update(available=int(np.any(ok&(dist<=5.),1).sum()),pairs=int(ok.sum()))
        if len(held)!=len(rows):
            raise ValueError('Incomplete survey')
        log[name]=dict(count)
    return {True:tuple(np.concatenate(col) for col in zip(*batches))},log


def main():
    files=p.ready()
    log=dict(source=version(),training={})
    parts=[]
    for year in p.YEARS:
        d,t=data(year,files)
        log['training'][year]=t
        parts.append(d)
        print(year,t,flush=True)
    model,log['model']=train.fit(parts,True)
    if version()!=log['source']:
        raise ValueError('Changed training program')
    joblib.dump(model,MODEL)
    log['weights']=p.hashfile(MODEL)
    p.dump('early-fit',log)
    print(log['model'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
