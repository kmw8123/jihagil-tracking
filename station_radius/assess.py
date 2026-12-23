"""Paired comparison after locking validation choices. No test-time fitting."""
from time import perf_counter
import sys
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420 import regions
from uah_trial.verify import digest, check
from . import fit, network, hashes, read, save, HERE, SITES, PROTOCOLS, STEPS


def chosen(r):
    choices=[v+str(s) for v in ('plain','noise') for s in STEPS]
    scores=r['validation']
    check(set(scores)==set(choices),'Changed selection')
    return max(choices,key=lambda m:tuple(scores[m][v] for v in ('5m','3m','zone')))


def models(site,protocol):
    key=site+'-'+protocol
    desc=read(key)
    check(desc['source']==fit.source() and chosen(desc)==desc['choice'],'Changed weights or choice')
    ref=read('../aihub71420/station_metrics')['stations'][site]['studies'][protocol]['region_experiment']
    older=regions.ROOT/(key+'-regions.joblib')
    path=fit.LOCAL/(key+'.npz')
    check(digest(path)==desc['weights'] and digest(older)==ref['model'],'Frozen weights')
    with np.load(path,allow_pickle=False) as f:
        net=dict(f)
    check(net['points'].dtype.kind=='f','Floating-point locations required')
    return desc,ref,net,joblib.load(older)


def support(net,x,ok):
    """Rank regions by total probability. No reference coordinates or labels needed."""
    zone=net['centres'][:,0]
    groups,ix=np.unique(zone,return_inverse=True)
    codes=np.eye(len(groups),dtype='f')[ix.ravel()]
    best=np.full((len(x),3),-1.)
    high=np.zeros(len(x))
    for j in range(0,len(x),1024):
        rows=np.flatnonzero(ok[j:j+1024])+j
        if len(rows):
            mass=network.forward(network.transform(x[rows]),net)[-1]@codes
            k=np.argsort(-mass,axis=1,kind='stable')[:,:3]
            best[rows,:k.shape[1]]=groups[k]
            high[rows]=mass.max(1)
    return best,high


def statuses(y,pred):
    if y.shape!=pred.shape or not np.isfinite(y).all() or np.isinf(pred).any():
        raise ValueError('Misaligned rows')
    valid=np.isfinite(pred).all(1)
    zone=valid&(pred[:,0]==y[:,0])
    err=np.hypot(*(pred[:,1:]-y[:,1:]).T)
    return np.column_stack((valid,zone,zone&(err<=5.),zone&(err<=3.)))


def score(a,b,rows):
    old,new=a[rows],b[rows]
    count=lambda x:int(x.sum())
    def stats(v):
        valid,zone,hit,near=v.T
        return dict(missing=count(~valid),wrong_zone=count(valid&~zone),
                    far=count(zone&~hit),hit=count(hit),near=count(near))
    return dict(n=len(old),before=stats(old),after=stats(new),
                gained=count(new[:,2]&~old[:,2]),lost=count(old[:,2]&~new[:,2]))


def diagnose(y,old,pred,ap,options,high,available):
    a,b=statuses(y,old),statuses(y,pred)
    t=np.ones(len(y),bool)
    check(np.array_equal(b[:,0],ap>=2),'Invalid predictions should count as missed')
    seen=np.isin(y[:,0],available)
    masks={'all':t,'too_few':ap<2,'few':(ap>=2)&(ap<10),'some':(ap>=10)&(ap<30),
           'many':ap>=30,'high':(high>=.8)&b[:,0],'rest':(high<.8)&b[:,0],
           'seen':seen,'unseen':~seen}
    table={k:score(a,b,v) for k,v in masks.items()}
    table['region_candidates']={str(k):int((b[:,0]&(options[:,:k]==y[:,:1]).any(1)).sum())
                                for k in (1,2,3)}
    return table


def verify_reference(r,table):
    case=table['all']
    old=case['before']
    check(r==dict(n=case['n'],missing=old['missing'],zone=old['hit']+old['far'],
                  **{'3m':old['near'],'5m':old['hit']}),'Changed historical baseline')


def run(site,protocol):
    desc,ref,net,prev=models(site,protocol)
    d,s,tr,va,te,slots,split=fit.data(site,protocol)
    check(np.array_equal(net['slots'],slots) and all(desc['split'][k]==v for k,v in split.items()),
          'Split or AP registry changed')
    x,ok=fit.design(s,te,slots)
    pred=network.predict(net,x,ok)
    options,high=support(net,x,ok)
    old=regions.predict(prev,s,te)
    # Verify batch inference with one record per call. No labels in preprocessing.
    times=[]
    for j in np.linspace(0,len(te)-1,96,dtype=int):
        start=perf_counter()
        a,m=fit.design(s,te[j:j+1],slots)
        p=network.predict(net,a,m)
        times.append(1000*(perf_counter()-start))
        np.testing.assert_allclose(p,pred[j:j+1],rtol=0.,atol=1.e-4,equal_nan=True)
    truth=d['points'][d['pid'][te]]
    table=diagnose(truth,old,pred,(x[:,:-1]>7.).sum(1),options,high,net['centres'][:,0])
    verify_reference(ref['test'],table)
    print(site,protocol,desc['choice'],table['all'],flush=True)
    return dict(table=table,checks=len(times),p95_ms=round(float(np.percentile(times,95)),5))


def source(site):
    return fit.source()|hashes('assess.py '+' '.join(site+'-'+k+'.json' for k in PROTOCOLS))


def main(site):
    if site not in SITES:
        raise ValueError('Unknown site')
    src=source(site)
    tables={k:run(site,k) for k in PROTOCOLS}
    check(src==source(site),'Changed inputs during evaluation')
    save(HERE/(site+'-comparison.json'),dict(source=src,studies=tables))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
