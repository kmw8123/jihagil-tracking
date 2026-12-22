"""Sensor withholding before feature extraction. No true timestamps are used for scheduling."""
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from signal_match.extract import target
from signal_match.features import build,history
from signal_match.train import source
from signal_match.align import likelihood
from motion_bank.validate import grade,collect,cache,mode
from .view import HERE,ROOT,YEARS,VAL,checksum,verify,load,dest,asset,local,display,smooth
from .validate import predfile
from .fit import causal

SCENARIOS=('full','wifi','ble','sparse','sparse_ble','cycle','none')


def withhold(aux,start,scenario):
    if scenario not in SCENARIOS:raise ValueError('Unknown radio case')
    a=dict(aux)
    w=a['WIFI']
    b=a['BLE4']
    if scenario in ('none','ble'):w=w[:0]
    if scenario in ('none','wifi','sparse'):b=b[:0]
    if scenario in ('sparse','sparse_ble'):
        use=[]
        for s in np.unique(w[:,0]):
            if s>start and (not use or s-use[-1]>=30.):use.append(s)
        w=w[np.isin(w[:,0],use)]
    if scenario=='cycle':
        def active(x):return (x[:,0]>=start)&(np.floor((x[:,0]-start)/30.)%2==0)
        w=w[active(w)]
        b=b[active(b)]
    a.update(WIFI=w,BLE4=b)
    return a


def fallback(grid,field,has):
    a,p=grid
    b,q=field
    if not len(p)==len(q)==len(has):raise ValueError('Mismatched clocks')
    return np.vstack([a,b]),np.column_stack([p*has[:,None],q*~has[:,None]])


def one(job):
    a=mode(load(dest(job)),'field')
    b=mode(load(cache(*job,kind='modes')),'field')
    # No scan from the older 2022 correction enters either starting trajectory.
    np.testing.assert_array_equal(a['v'],b['v'])
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    radio=load(target(job))
    data=load(predfile(job))
    full=asset(job[0],'combined')
    field=asset(job[0],'field')
    outcomes={}
    counts={}
    for case in SCENARIOS:
        obs=withhold(radio,a['start'][0],case)
        feat=build(a['t'],acc,obs)
        raw,ok=feat['combined']
        width=feat['field'][0].shape[1]
        # The first half after magnetic columns is the current radio vector;
        # the other half is its six-second history, which must not turn it on.
        z=raw[:,width:]
        has=(z[:,:z.shape[1]//2]>0.).any(1)
        grid=likelihood(full,(causal(raw,a['v'],'combined'),ok))
        if case=='full':
            np.testing.assert_array_equal(grid[1],data['combined'])
        if case=='none':
            assert not has.any()
            x,present=feat['field']
            check=likelihood(field,(causal(x,a['v'],'field'),present))
            np.testing.assert_array_equal(check[1],data['field'])
        switched=fallback(grid,(field[1],data['field']),has)
        clocks=len(has)
        counts[case]=np.array([clocks,has.sum(),len(np.unique(obs['WIFI'][:,0])),len(obs['BLE4'])],int)
        for prefix,d in [('gps',a),('off',b)]:
            paths={}
            for tag,parts in [('prior',grid),('switch',switched)]:
                q=local(d,*parts)
                paths[tag]=smooth(d,display(d,q,True))
                if case=='none' and tag=='switch':
                    ref=local(d,field[1],data['field'])
                    np.testing.assert_allclose(q,ref,rtol=0.,atol=1.e-6)
            outcomes[prefix+'_'+case]=grade(job,d,paths)
    return outcomes,counts


def lock():
    return {k:checksum(ROOT/k) for k in ('walking_signal/RADIO.md','walking_signal/radio.py',
        'walking_signal/view_lock.json','signal_match/features.py','motion_bank/steady_lock.json')}


if __name__=='__main__':
    verify(HERE/'radio_lock.json',lock())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for h,q in enumerate(pool.map(one,jobs)):
            rows.append(q)
            if h%15==0:print(h+1,flush=True)
    counts={k:dict(zip(('ticks','with_radio','wifi_times','ble_rows'),
                        map(int,sum(r[1][k] for r in rows)))) for k in SCENARIOS}
    results={}
    for k in rows[0][0]:
        r=collect([v[0][k] for v in rows])
        results[k]={yr:data['all'] for yr,data in r.items()}
        print(k,[(tag,v['pass5'],v['pass3'],v['p90_m']) for tag,v in r['all']['all'].items()])
    verify(HERE/'radio.json',dict(counts=counts,scores=results))
