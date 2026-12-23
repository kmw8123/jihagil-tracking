"""Fixed day/device comparisons. No retraining, private identifiers or rows in the output."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_name]='1'

import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from aihub71420 import regions
from station_radius import assess,fit,network,read,SITES
from uah_trial.verify import check,digest

HERE=Path(__file__).resolve().parent
LEVELS=('zone_absent','beyond_5m','within_5m','exact')
PROTOCOLS=('day','device')


def proximity(points,train):
    """Classify each point by its nearest reference within its own region."""
    if not len(train):
        raise ValueError('Missing training map')
    dist=network.distances(points,train).min(1)
    return np.select([~np.isfinite(dist),dist>5.,dist>0.],[0,1,2],default=3)


def radio(signals,pid,count,train,test):
    """Compare the full, same-site radio vocabulary. No model selection or scoring input."""
    # The same transform for both protocols, irrespective of their fitted feature lists.
    s=signals.rssi.copy().astype('f',copy=False)
    s.data=np.clip(s.data-7.,0.,65.)
    s.eliminate_zeros()
    membership=csr_matrix((np.ones(len(train),'f'),(pid[train],np.arange(len(train)))),
                           shape=(count,len(train)))
    centres=(membership@s[train]).tocsr()
    norms=np.sqrt(np.asarray(centres.multiply(centres).sum(1)).ravel())
    sims=np.full(len(test),np.nan)
    for j in range(0,len(test),2048):
        sl=slice(j,j+2048)
        q=test[sl]
        x=s[q]
        z=pid[q]
        num=np.asarray(x.multiply(centres[z]).sum(1)).ravel()
        den=np.sqrt(np.asarray(x.multiply(x).sum(1)).ravel())*norms[z]
        np.divide(num,den,out=sims[sl],where=den>0)
    check(not np.isinf(sims).any() and np.nanmax(sims,initial=0.)<=1.0001,'Radio similarity')
    return sims.clip(0.,1.)


def point_means(pid,values,points):
    count=np.bincount(pid,minlength=points)
    valid=count>0
    out=np.full(points,np.nan)
    np.divide(np.bincount(pid,weights=values,minlength=points),count,out=out,where=valid)
    return out


def macro(runs,common):
    """Each common point receives one vote per protocol. All misses remain in the rates."""
    out={'points':int(common.sum())}
    if not common.any():
        return out
    for tag,r in runs.items():
        pid=r['pid']
        rows=common[pid]
        summary=dict(scans=int(rows.sum()))
        for key,indicator in [('old_5m_pct',r['old'][:,2]),('new_5m_pct',r['new'][:,2]),
                              ('new_zone_pct',r['new'][:,1])]:
            summary[key]=round(100*float(point_means(pid,indicator,len(common))[common].mean()),5)
        out[tag]=summary
    return out


def paired(day,device):
    runs={'day':day,'device':device}
    count=len(day['coverage'])
    check(count==len(device['coverage']),'Site point index changed')
    common=np.ones(count,bool)
    exact=np.ones(count,bool)
    for r in runs.values():
        common &= np.bincount(r['pid'],minlength=count)>0
        exact &= r['coverage']==3
    both=common&exact
    out={'common_test_points':macro(runs,common),'common_test_and_train_points':macro(runs,both)}
    # Conditional signal summary. A missing similarity cannot improve localization scores.
    means={}
    for tag,r in runs.items():
        valid=np.isfinite(r['sim'])
        means[tag]=point_means(r['pid'][valid],r['sim'][valid],count)
    radio_ok=both & np.isfinite(means['day']) & np.isfinite(means['device'])
    radio_summary=dict(points=int(radio_ok.sum()))
    if radio_ok.any():
        for tag,r in runs.items():
            m=radio_ok[r['pid']]
            radio_summary[tag]=dict(scans=int(m.sum()),valid=int(np.sum(m&np.isfinite(r['sim']))),
                    mean_cosine=round(float(means[tag][radio_ok].mean()),6))
        radio_summary['lower_in_device']=int((means['device'][radio_ok]<means['day'][radio_ok]).sum())
    out['same_point_training_radio']=radio_summary
    # Identical test measurements control for changes in the query mix, not in the fitted maps.
    shared,i,j=np.intersect1d(day['test'],device['test'],return_indices=True)
    check(np.array_equal(day['pid'][i],device['pid'][j]),'Shared scan identifiers changed')
    keep=both[day['pid'][i]]
    same=dict(all_shared=len(shared),exact_in_both=int(keep.sum()),
              points=len(np.unique(day['pid'][i[keep]])))
    for name,ix in [('day',i),('device',j)]:
        r=runs[name]
        same[name]=assess.score(r['old'],r['new'],ix[keep])
    out['shared_test_scans']=same
    return out


def replay(site,protocol):
    desc,prior,net,old=assess.models(site,protocol)
    d,s,tr,va,te,slots,split=fit.data(site,protocol)
    check(all(desc['split'][key]==v for key,v in split.items()) and
          np.array_equal(net['slots'],slots),'Split or features changed')
    points,pid=d['points'],d['pid']
    del d
    check(len(np.unique(te))==len(te) and not np.intersect1d(tr,te).size and
          not np.intersect1d(va,te).size,'Overlapping row selection')
    # Inference is finished before any true query locations are joined to the scores.
    old_pred=regions.predict(old,s,te)
    new_pred=[]
    for j in range(0,len(te),2048):
        x,valid=fit.design(s,te[j:j+2048],slots)
        new_pred.append(network.predict(net,x,valid))
    old_flags=assess.statuses(points[pid[te]],old_pred)
    new_flags=assess.statuses(points[pid[te]],np.vstack(new_pred))
    train_points=points[np.unique(pid[tr])]
    coverage=proximity(points,train_points)
    check(np.array_equal(coverage,proximity(points,net['points'])),
          'Network and TRAIN coverage differ')
    group=coverage[pid[te]]
    table={key:assess.score(old_flags,new_flags,group==i) for i,key in enumerate(LEVELS)}
    table['all']=assess.score(old_flags,new_flags,np.ones(len(te),bool))
    ref=read(site+'-comparison')
    check(ref['source']==assess.source(site),'Changed experiment')
    frozen=ref['studies'][protocol]['table']
    check(table['all']==frozen['all'] and table['zone_absent']==frozen['unseen'],'Replay mismatch')
    assess.verify_reference(prior['test'],table)
    result=dict(test=te,coverage=coverage,pid=pid[te],old=old_flags,new=new_flags,
                sim=radio(s,pid,len(points),tr,te))
    return result,table


def sources():
    return {name:digest(HERE/name) for name in ('diagnose.py','../station_radius/assess.py',
          '../station_radius/fit.py','../station_radius/network.py','../station_radius/ddp-comparison.json',
          '../station_radius/gangnam-comparison.json','../aihub71420/station_metrics.json')}


def run():
    source=sources()
    report={}
    for site in SITES:
        runs,counts={},{}
        for tag in PROTOCOLS:
            runs[tag],counts[tag]=replay(site,tag)
            print(site,tag,[(k,v['n'],v['before']['hit'],v['after']['hit']) for k,v in counts[tag].items()],flush=True)
        report[site]=dict(groups=counts,matched=paired(**runs))
        print(site,report[site]['matched'],flush=True)
    check(source==sources(),'Inputs changed during replay')
    (HERE/'aggregate.json').write_text(json.dumps(dict(source=source,sites=report),indent=2,
                                                allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
