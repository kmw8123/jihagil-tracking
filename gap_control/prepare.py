"""Evaluate corrected trajectories under sparse Wi-Fi and no-radio conditions."""
import numpy as np
import json
from sparse_recovery.run import (mask,stream,inertial,source,target,file,asset,predfile,
       assets as original,YEARS as BLE,switch,fix_mask,isolated,models,dest,magnetic)
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from signal_path.prepare import (cache as old,signals,load,save,display,score,verify,
                                 checksum,ROOT,OUT as PREV,jobs,paired,package)
from signal_match.features import wifi as wifi_features
from signal_path.validate import assets,corrections
from signal_path.survey import encode,events
from signal_path.sequence import select,delay


HERE=Path(__file__).resolve().parent
OUT=PREV.parent/'gap_control01'
MODES=('full','sparse','none')
KEEP=('v','delta','t','start','origin','ref','pressure','pts','p','prior','active','take')


def cache(job,mode):
    if job not in jobs() or mode not in MODES:raise ValueError('Development walks only')
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Private data outside git')
    return OUT/job[0]/f'{job[1]}-{job[2]:03}-{mode}.npz'


def store(job,key,q,raw,c,radio,mag):
    z=select(q,raw,c)['slight']
    view=delay(q,display(q,z))
    data={k:q[k] for k in KEEP}
    save(cache(job,key),**data,anchor=q['z'],z=z,view=view,raw=raw,radio=radio,mag=mag)
    return view


def one(job):
    d=signals(job)
    full=d
    # Drop the former posterior and all derived display values, including the full radio floor.
    d={k:d[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
    prior=load(dest(job))['plain']
    t=d['t']
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    seen,packets=mask(load(target(job)),load(file(job)),d['start'][0],'sparse')
    x,ok=magnetic(t,acc,seen['MAGN'])
    field=asset(job[0],'field')[1],load(predfile(job))['field']
    e,_=stream(d,prior,acc,seen,packets,original(job[0]),inertial(job,d)['turn'],job[0] in BLE)
    pts,p=switch((d['pts'],e['p']),field,fix_mask(t,seen))
    a,nets=assets(job[0])
    reduced=events(packets,t,a.data['keys'])
    aux=load(target(job))
    on=wifi_features(t,aux['WIFI'],aux['MAGN'])[1]
    base=store(job,'full',full,load(old(job))['raw'],load(old(job,'scores')),on,ok)
    np.testing.assert_allclose(base,load(old(job,'best'))['view'],atol=.001,rtol=0.)
    paths={'prior':base}
    for key,g,wifi in [('sparse',(pts,p),reduced),('none',field,np.zeros_like(reduced))]:
        q=dict(d,pts=g[0],p=g[1],prior=prior)
        z=isolated(dict(q,v=d['delta']),*g)
        if key=='sparse':
            q.update(active=e['active'],take=e['take'],z=np.where(e['take'],e['z'],z))
        else:
            q.update(active=d['delta'],take=np.zeros(len(t),bool),z=z)
        raw=models(job,q)['supported']
        r,on=encode(wifi)
        obs=dict(wifi=r,radio=on,field=x[:,:3].astype('f4'),mag=ok)
        c=corrections(q,raw,obs,a,nets)
        has=fix_mask(t,seen) if key=='sparse' else np.zeros(len(t),bool)
        paths[key]=store(job,key,q,raw,c,has,ok)
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('gap_control/prepare.py','signal_path/reduced.py',
        'signal_path/reduced.json','signal_path/replay.json','signal_path/sequence_lock.json',
        'signal_path/sequence.json','radio_budget/validation.json','sparse_recovery/run.py')}


def summarize(rows):
    r=package(rows)
    r['routes']=paired(rows)
    full=json.loads((ROOT/'signal_path/replay.json').read_text('utf8'))['scores']
    reduced=json.loads((ROOT/'signal_path/reduced.json').read_text('utf8'))['scores']
    for yr,m in r['scores'].items():
        for name in m:
            ref=full[yr]['live'] if name=='prior' else reduced[yr][name+'_new']
            for k in ('references','pass5','pass3','p90_m','median_m','floor_count',
                      'wrong_floor_only','wrong_xy_only','wrong_both','missing','changes_joint'):
                assert ref[k]==m[name][k],(yr,name,k)
    return r


if __name__=='__main__':
    verify(HERE/'base_lock.json',lock())
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for i,row in enumerate(pool.map(one,jobs())):
            if i%8==0:print('walk',i+1,flush=True)
            rows.append(row)
    result=summarize(rows)
    print(result['motion'])
    verify(HERE/'base.json',result)
