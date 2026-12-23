"""Train on authorized station records. No source rows, point maps or fitted models leave LOCAL."""
from hashlib import blake2b
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420 import model, regions, split
from uah_trial.verify import digest
from . import HERE, SITES, PROTOCOLS, STEPS, hashes, save, network

LOCAL=regions.ROOT/'radius_v1'


def source():
    return hashes('PLAN.md __init__.py network.py fit.py ../aihub71420/split.py '
                  '../aihub71420/model.py ../aihub71420/regions.py ../aihub71420/station_metrics.json')


def design(signals,ids,slots):
    r=signals.rssi[ids][:,slots]
    x=r.toarray().astype('f')
    valid=(x>7.).sum(1)>=2
    mag=signals.magnitude[ids]
    mag=np.where((mag>1.)&(mag<5000.),mag,0.)
    return np.column_stack((x,mag)).astype('f'),valid


def fingerprint(x):
    y=np.ascontiguousarray(network.transform(x))
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite design')
    y[y==0]=0.
    return np.array([blake2b(row,digest_size=16).digest() for row in y],dtype='V16')


def keep(keys):
    tr,va,te=keys
    j=~np.isin(va,te)
    i=~np.isin(tr,np.r_[va,te])
    if (np.intersect1d(tr[i],va[j]).size or np.intersect1d(va[j],te).size
            or np.intersect1d(tr[i],te).size):
        raise ValueError('Duplicate effective inputs')
    return i,j


def data(site,protocol):
    d=dict(np.load(regions.ROOT/(site+'.npz'),allow_pickle=False))
    s=model.Signals.read(d)
    tr,va,te,parts=split.partition(d,protocol)
    count=np.asarray((s.rssi[tr]>0).sum(0)).ravel()
    slots=np.argsort(-count,kind='stable')[:384]
    slots=slots[count[slots]>=10]
    keys=[]
    for ids in (tr,va,te):
        keys.append(np.concatenate([fingerprint(design(s,ids[k:k+4096],slots)[0])
                                    for k in range(0,len(ids),4096)]))
    i,j=keep(keys)
    stats=dict(train=len(tr),val=len(va),test=len(te),drop_train=int((~i).sum()),
               drop_val=int((~j).sum()),slots=len(slots))
    return d,s,tr[i],va[j],te,slots,stats


def select(site,protocol):
    dst=LOCAL/(site+'-'+protocol+'.npz')
    result=HERE/(site+'-'+protocol+'.json')
    if dst.exists() or result.exists():
        raise FileExistsError('Preserve selection')
    src=source()
    d,s,tr,va,_,slots,stats=data(site,protocol)
    x,valid=design(s,tr,slots)
    points,ids=np.unique(d['points'][d['pid'][tr[valid]]],axis=0,return_inverse=True)
    info,y=network.basis(points)
    xv,ok=design(s,va,slots)
    truth=d['points'][d['pid'][va]]
    stats.update(used=int(valid.sum()),basis=len(y.T),points=len(points))
    print(site,protocol,stats,flush=True)
    scores={}
    best=None
    for aug in [False,True]:
        for step,model_ in network.train(x[valid],y,ids.ravel(),STEPS,aug):
            name=('noise' if aug else 'plain')+str(step)
            net=dict(info,slots=slots,**model_)
            pos=network.predict(net,xv,ok)
            score=regions.accuracy(truth,pos,d['day'][va])
            scores[name]=score
            rank=tuple(score[k] for k in ('5m','3m','zone'))
            if best is None or rank>best:
                best,chosen,weights=rank,name,net
            print(site,protocol,name,score,flush=True)
    if src!=source():
        raise ValueError('Changed code')
    LOCAL.mkdir(parents=True,exist_ok=True)
    with dst.open('xb') as f:
        np.savez(f,**weights)
    save(result,dict(source=src,split=stats,validation=scores,choice=chosen,weights=digest(dst)))


if __name__=='__main__':
    site,*protocols=sys.argv[1:]
    if site not in SITES or not protocols or not set(protocols)<=set(PROTOCOLS):
        raise ValueError('Bad experiment selection')
    with threadpool_limits(limits=1):
        for protocol in protocols:
            select(site,protocol)
