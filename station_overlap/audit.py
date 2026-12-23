"""Only the approved local daily split. No model training or export of per-scan identifiers."""
import os
for _var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_var]='1'

from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.importer import ROOT
from aihub71420.model import Signals
from aihub71420.regions import design
from aihub71420.split import partition

HERE=Path(__file__).resolve().parent
APP=HERE.parent/'aihub71420'


def digest(p):
    with p.open('rb') as f:
        h=sha256()
        for part in iter(lambda:f.read(1048576),b''):
            h.update(part)
        return h.hexdigest()


def keys(signals,slots):
    # Full equality, no approximate bins. Python's dictionary checks equal bytes
    # even in case of hash collision. Store a bitmask followed by nonzero values.
    n=len(signals.magnitude)
    ids=np.empty(n,np.int32)
    valid=np.empty(n,bool)
    table={}
    for lo in range(0,n,1024):
        q=slice(lo,lo+1024)
        x,valid[q]=design(signals.rssi[q][:,slots],signals.magnitude[q])
        if not np.isfinite(x).all() or x.dtype!=np.float32:
            raise ValueError('Invalid model input')
        mask=x!=0.
        packed=np.packbits(mask,axis=1)
        for j,row in enumerate(x):
            raw=packed[j].tobytes()+row[mask[j]].tobytes()
            ids[lo+j]=table.setdefault(raw,len(table))
    return ids,valid


def overlap(ref,query,ids,valid,pid,zone):
    """Count query observations, not the number of Cartesian-product pairs."""
    ix=query[valid[query]]
    train=ref[valid[ref]]
    same=np.isin(ids[ix],ids[train])
    def present(y):
        k=ids.astype(np.int64)*(int(y.max())+1)+y
        return np.isin(k[ix],k[train])
    exact=present(pid)
    local=present(zone)
    if (exact & ~local).any() or (local & ~same).any():
        raise ValueError('Overlap hierarchy')
    return dict(n=len(query),invalid=len(query)-len(ix),valid=len(ix),reference_rows=len(ref),
      same_feature=int(same.sum()),same_point_possible=int(exact.sum()),
      same_zone_only_possible_without_point=int((local&~exact).sum()),
      other_zone_required=int((same&~local).sum()),unseen_features=int((~same).sum()),
      distinct_matching_features=len(np.unique(ids[ix][same])),
      all_rows_matching_including_invalid=int(np.isin(ids[query],ids[ref]).sum()))


def disk(x,weights,radius):
    """Maximum weighted depth of closed disks. Test data only, never a prediction."""
    if len(x)<2:
        return int(sum(weights))
    best=int(weights.max())
    for i,p in enumerate(x):
        delta=x[i+1:]-p
        sq=(delta**2).sum(1)
        ok=(sq>0)&(sq<=4*radius**2)
        if not ok.any():
            continue
        d=delta[ok]
        mid=p+d*.5
        offset=d[:,::-1]*np.array([1.,-1.])*np.sqrt((radius**2/sq[ok]-.25).clip(0))[:,None]
        centres=np.vstack((mid+offset,mid-offset))
        close=((centres[:,None]-x)**2).sum(2)<=radius**2+1e-8
        best=max(best,int((close@weights).max()))
        if best==weights.sum():
            break
    return best


def bound(query,ids,valid,points,supported):
    """Empirical oracle bound, restricted to regions represented by the fitted labels."""
    ok=query[valid[query]]
    order=ok[np.argsort(ids[ok])]
    _,start,count=np.unique(ids[order],return_index=True,return_counts=True)
    seen=np.isin(points[:,0],supported)
    singleton=int(seen[order[start[count==1]]].sum())
    totals=np.full(3,singleton,dtype=np.int64)
    ambiguous=conflict=multiple_points=0
    for a,b in zip(start[count>1],count[count>1],strict=True):
        g=order[a:a+b]
        zones=np.unique(points[g,0])
        if len(zones)>1:
            ambiguous+=1
            conflict+=len(g)
        if (points[g]!=points[g[0]]).any():
            multiple_points+=len(g)
        best=np.zeros(3,dtype=np.int64)
        for zone in zones:
            part=g[points[g,0]==zone]
            if not seen[part[0]]:
                continue
            x,w=np.unique(points[part,1:],axis=0,return_counts=True)
            best=np.maximum(best,[len(part),disk(x,w,5.),disk(x,w,3.)])
        totals+=best
    zone,five,three=map(int,totals)
    eligible=int(seen[ok].sum())
    if not 0<=three<=five<=zone<=eligible<=len(ok)<=len(query):
        raise ValueError('Invalid support ceiling')
    return dict(n=len(query),valid=len(ok),unresolved=len(query)-len(ok),
                unsupported_valid=len(ok)-eligible,valid_keys=len(start),
                valid_repeated_rows=int(count[count>1].sum()),valid_excess_rows=len(ok)-len(start),
                valid_multi_point_rows=multiple_points,valid_multi_zone_keys=ambiguous,
                valid_multi_zone_rows=conflict,eligible_zone_conflict_loss=eligible-zone,
                upper_hits={'zone':zone,'5m':five,'3m':three})


def station(site):
    old=json.loads((APP/'station_metrics.json').read_text('utf8'))['stations'][site]['studies']['day']
    expected=old['region_experiment']
    if (digest(ROOT/(site+'-day-regions.joblib'))!=expected['model'] or
        digest(APP/'regions.py')!=expected['code']):
        raise ValueError('Different region implementation or weights')
    with np.load(ROOT/(site+'.npz'),allow_pickle=False) as f:
        d={k:f[k] for k in ('pid','day','points','device','sig')}
        signals=Signals.read(f)
    tr,va,te,meta=partition(d,'day')
    if meta!=expected['split'] or meta!=old['split']:
        raise ValueError('Different day groups')
    counts=np.asarray((signals.rssi[tr]>0).sum(0)).ravel()
    slots=np.argsort(-counts,kind='stable')[:256]
    slots=slots[counts[slots]>=10]
    ids,valid=keys(signals,slots)
    del signals
    pool=tr[valid[tr]]
    fit=np.random.default_rng(71420).choice(pool,min(40000,len(pool)),replace=False)
    if len(fit)!=expected['fit_rows'] or len(slots)!=expected['slots']:
        raise ValueError('Region features changed')
    pid=d['pid']
    points=d['points'][pid]
    zone=points[:,0].astype(int)
    if not np.array_equal(zone,points[:,0]) or zone.min()<0:
        raise ValueError('Unexpected area code')
    comparisons={}
    for label,ref,j in [('train_val',tr,va),('fit_val',fit,va),('train_test',tr,te),
                        ('fit_test',fit,te),('val_test',va,te)]:
        comparisons[label]=overlap(ref,j,ids,valid,pid,zone)
    summary=bound(te,ids,valid,points,np.unique(zone[fit]))
    trial=expected['test']
    if (summary['n']!=trial['n'] or summary['unresolved']!=trial['missing'] or
            any(trial[key]>value for key,value in summary['upper_hits'].items())):
        raise ValueError('Bounds inconsistent with original evaluation')
    summary['observed_hits']={k:trial[k] for k in ('zone','3m','5m')}
    return dict(train=len(tr),valid_train=len(pool),fit=len(fit),slots=len(slots),
        raw_duplicates_removed=[meta['excluded_duplicate_train'],meta['excluded_duplicate_val']],
        test_days=meta['test']['days'],test_points=meta['test']['points'],
        comparisons=comparisons,test=summary)


def main():
    result={}
    for site in ('gangnam','ddp'):
        result[site]=station(site)
        print(site,result[site]['test'],result[site]['comparisons']['fit_test'],flush=True)
    sources={k.name:digest(k) for k in (Path(__file__),APP/'station_metrics.json',APP/'model.py',
                                        APP/'split.py',APP/'regions.py')}
    (HERE/'aggregate.json').write_text(json.dumps(dict(source=sources,day=result),
            indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
