"""Replay public development cases with and without GPS. No external trial data."""
from collections import Counter
import json
import numpy as np
from walking_signal.radio import (target,source,load,dest,mode,cache,asset,withhold,
    predfile,SCENARIOS,causal,likelihood,build,local,smooth,display)
from walking_signal.fit import YEARS,VAL
from transfer_audit.audit import movement
from paired.score import tables,evaluate
from signal_match.score import success
from .learn import HERE,ROOT,verify,checksum,lock as trainlock
from .model import modalities,dispatch,combine,expert


def signals(job,d,acc,aux,scenario,ref):
    selected=withhold(aux,d['start'][0],scenario)
    feats=build(d['t'],acc,selected)
    raw,ok=feats['combined']
    x,ready=feats['field']
    wifi,ble,xbf=modalities(raw,x.shape[1])
    grid=likelihood(asset(job[0],'combined'),(causal(raw,d['v'],'combined'),ok))
    if scenario=='full':np.testing.assert_array_equal(grid[1],ref['combined'])
    mag=asset(job[0],'field')[1],ref['field']
    if scenario=='none':
        check=likelihood(asset(job[0],'field'),(causal(x,d['v'],'field'),ready))
        np.testing.assert_array_equal(check[1],mag[1])
    spec=expert(job[0])
    if spec is not None:
        spec=likelihood(spec,(causal(xbf,d['v'],'combined'),ble|ready))
        if scenario=='ble':np.testing.assert_allclose(xbf,raw,atol=1.e-9,rtol=0.)
    return grid,mag,spec,wifi,ble


def predict(job):
    if job[0] not in YEARS or job[1]!='validation' or not 0<=job[2]<VAL[job[0]]:
        raise ValueError('Only the five development partitions are permitted')
    a=mode(load(dest(job)),'field')
    b=mode(load(cache(*job,kind='modes')),'field')
    for k in ('t','v','origin'):np.testing.assert_array_equal(a[k],b[k])
    np.testing.assert_array_equal(a['prior'][:,2],b['prior'][:,2])
    aux=load(target(job))
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    ref=load(predfile(job))
    observed={}
    memo={}
    result={}
    counts={}
    for case in SCENARIOS:
        # With no BLE rows the three pairs of scenarios have identical inputs.
        name=case if len(aux['BLE4']) else {'wifi':'full','ble':'none','sparse_ble':'sparse'}.get(case,case)
        if name not in observed:observed[name]=signals(job,a,acc,aux,name,ref)
        full,field,special,wifi,ble=observed[name]
        methods=dispatch(full,field,special,wifi,ble)
        counts[case]=Counter(ticks=len(wifi),with_radio=int((wifi|ble).sum()),
             wifi=int(wifi.sum()),ble_only=int((ble&~wifi).sum()),
             specialist=int((methods['specialist']==2).sum()),boost=int((methods['renewed']==3).sum()))
        for tag,policy in methods.items():
            # Cache only identical dispatch sequences and source probability sets.
            key=(name if np.any((policy==1)|(policy==3)) else None,policy.tobytes())
            if key not in memo:
                parts=combine(full,field,special,policy)
                # When no full observations are selected, neither the training
                # cells nor probabilities of the BLE or magnetic model depend
                # on Wi-Fi observations. Check against any memoized case below.
                paths=[]
                for d in (a,b):
                    if paths and np.array_equal(d['prior'],a['prior'],equal_nan=True):
                        paths.append(paths[0]);continue
                    z=local(d,*parts)
                    paths.append(smooth(d,display(d,z,True)))
                memo[key]=paths
            for prefix,out in zip(('gps','off'),memo[key]):
                result.setdefault(prefix+'_'+case,{})[tag]=out
    return a,result,counts


def one(job):
    d,pred,counts=predict(job)
    # All marker positions and times after departure enter here for scoring only.
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    result={}
    for key,paths in pred.items():
        scores={}
        for tag,p in paths.items():
            if (np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)>1.50001).any():
                raise ValueError('Output exceeded the speed bound')
            scores[tag]=evaluate(d['t'],p,y,d['origin'])
        result[key]=scores,movement(d['t'],d['v'],paths,y[:,0])
    return job[0],result,counts


def score(rows,key):
    inner=sum((r[1][key][1] for r in rows),Counter())
    result={}
    control=None
    for tag in rows[0][1][key][0]:
        a=np.vstack([r[1][key][0][tag] for r in rows])
        s=tables(a)
        c=success(a)
        if tag=='prior':control=c
        result[tag]={k:s[k] for k in ('references','pass5','pass3','floor_count','median_m','p90_m',
                                       'missing','changes_joint','level_changes')}
        result[tag].update(gain=int((~control&c).sum()),loss=int((control&~c).sum()),
           large_pairs=inner[tag+'_large_pairs'],reversals=inner[tag+'_reversals'],
           reversal_pct=round(100.*inner[tag+'_reversals']/max(1,inner[tag+'_large_pairs']),2))
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('limited_radio/model.py','limited_radio/validate.py',
         'limited_radio/training.json','limited_radio/training_lock.json','walking_signal/radio.py',
         'walking_signal/radio.json','walking_signal/local.py','walking_signal/screen.py')}


def main():
    verify(HERE/'training_lock.json',trainlock())
    verify(HERE/'validation_lock.json',lock())
    expected=json.loads((ROOT/'walking_signal/radio.json').read_text('utf8'))
    rows=[]
    for yr in YEARS:
        for i in range(VAL[yr]):
            rows.append(one((yr,'validation',i)))
            if len(rows)%5==1:print('records',len(rows),flush=True)
    counts={scenario:dict(sum((r[2][scenario] for r in rows),Counter())) for scenario in SCENARIOS}
    scores={}
    for key in rows[0][1]:
        scores[key]={}
        for year in ('all',*YEARS):
            s=score([r for r in rows if year in ('all',r[0])],key)
            for col in ('pass5','pass3','floor_count','p90_m','median_m','missing','references'):
                assert s['prior'][col]==expected['scores'][key][year]['switch'][col],(key,year,col)
            scores[key][year]=s
        print(key,[(k,v['pass5'],v['pass3'],v['p90_m']) for k,v in scores[key]['all'].items()])
    for case,c in counts.items():
        assert c.get('with_radio',0)==expected['counts'][case]['with_radio']
    verify(HERE/'validation.json',dict(counts=counts,scores=scores))


if __name__=='__main__':main()
