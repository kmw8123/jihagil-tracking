"""Separate changes to the legacy display floor and XY after the radio stress test."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .view import (HERE,ROOT,YEARS,VAL,checksum,verify,load,path,dest,cache,mode,local,score,
                   asset,predfile,display,package,paired,smooth)


def one(job):
    ref=mode(load(path(job)),'combined')
    src=load(dest(job))
    signed=mode(src,'combined')
    base=mode(src,'field')
    m=load(predfile(job))
    old=load(cache(*job))
    pts=asset(job[0],'combined')[1]
    prior=display(ref,local(ref,old['combined_pts'],old['combined_prob']),False)
    combined=np.column_stack([base['prior'][:,:2],signed['prior'][:,2]])
    mixed=dict(base,prior=combined)
    states={'prior':prior}
    for k,d in [('legacy',signed),('no_legacy',base),('floor_input',mixed)]:
        z=local(d,pts,m['combined'])
        states[k]=smooth(d,display(d,z,True))
    out=states['no_legacy'].copy()
    out[:,2]=states['legacy'][:,2]
    states['floor_output']=out
    # Later recoveries must not retroactively rewrite an earlier floor.
    if job[0]!='2022':
        for k in ('legacy','no_legacy','floor_input'):
            np.testing.assert_array_equal(states[k],out)
    return score(job,ref,states)


def lock():
    return {p:checksum(ROOT/p) for p in ('walking_signal/factor.py','walking_signal/radio.json',
        'walking_signal/view.json','walking_signal/view_lock.json','walking_signal/FACTOR.md')}


if __name__=='__main__':
    verify(HERE/'factor_lock.json',lock())
    jobs=[(yr,'validation',i) for yr in YEARS for i in range(VAL[yr])]
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,jobs))
    s=package(rows)
    s['routes']=paired(rows)
    view=json.loads((HERE/'view.json').read_text('utf8'))
    stress=json.loads((HERE/'radio.json').read_text('utf8'))
    for yr,group in s['scores'].items():
        assert group['legacy']==view['scores'][yr]['learned_view']
        for f in ('pass5','pass3','floor_count','p90_m'):
            assert group['no_legacy'][f]==stress['scores']['gps_full'][yr]['prior'][f]
        assert group['floor_output']['xy_count']==group['no_legacy']['xy_count']
        assert group['floor_input']['floor_count']==group['legacy']['floor_count']
    for k,v in s['scores']['all'].items():
        print(k,v['pass5'],v['pass3'],v['p90_m'],v['floor_count'],s['motion'][k]['reverse_pct'])
    verify(HERE/'factor.json',s)
