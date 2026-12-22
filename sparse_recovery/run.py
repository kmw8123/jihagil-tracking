"""Test an existing magnetic classifier when no real-time radio fix is available."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from signal_match.features import magnetic
from walking_signal.radio import asset,predfile,fallback
from radio_budget.run import (jobs,signals,cache,load,dest,target,file,source,assets,
     mask,stream,inertial,YEARS,likelihood,causal,isolated,models,display,
     score,package,paired,ROOT,checksum,verify,lock as budget_lock)

HERE = Path(__file__).resolve().parent


def switch(radio,field,available):
    a,p = radio
    b,q = field
    take = np.asarray(available)
    n = len(take)
    if (a.shape!=(len(a),3) or b.shape!=(len(b),3) or p.shape!=(n,len(a))
            or q.shape!=(n,len(b)) or take.shape!=(n,) or take.dtype.kind!='b'):
        raise ValueError('Incompatible grid dimensions')
    # Do not identify cells by index. Even equal-sized grids can have different centers.
    return fallback((a,p),(b,q),take)


def fix_mask(t,raw):
    from signal_match.features import wifi
    _,available = wifi(t,raw['WIFI'],raw['MAGN'])
    if len(raw['BLE4']):
        raise ValueError('Expected BLE disabled')
    return available


def update(job,d,prior,pts,p,episode=None):
    z = isolated(dict(prior=prior,v=d['delta']),pts,p)
    if episode is None:
        active = d['delta']
        take = np.zeros(len(p),bool)
    else:
        take = episode['take']
        active = episode['active']
        z = np.where(take,episode['z'],z)
    e = dict(d,prior=prior,pts=pts,p=p,z=z,active=active,take=take)
    pred = display(e,models(job,e)['supported'])
    np.testing.assert_array_equal(pred[:,2],prior[:,2])
    return pred


def one(job):
    if job not in jobs():
        raise ValueError('Development only')
    yr = job[0]
    current = signals(job)
    d = {k:current[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
    prior = load(dest(job))['plain']
    np.testing.assert_array_equal(current['prior'][:,:2],prior[:,:2])
    raw,packets = mask(load(target(job)),load(file(job)),d['start'][0],'sparse')
    with np.load(source(job),allow_pickle=False) as f:
        acc = f['ACCE']
    # Field predictor takes magnetometer, acceleration and step summaries only.
    x,ok = magnetic(d['t'],acc,raw['MAGN'])
    field = likelihood(asset(yr,'field'),(causal(x,d['v'],'field'),ok))
    np.testing.assert_array_equal(field[1],load(predfile(job))['field'])
    paths = dict(prior=load(cache(job))['view'],none=update(job,d,prior,*field))
    e,counter = stream(d,prior,acc,raw,packets,assets(yr),inertial(job,d)['turn'],yr in YEARS)
    has = fix_mask(d['t'],raw)
    assert int(has.sum())==int(counter[3])
    pts,p = switch((d['pts'],e['p']),field,has)
    paths['sparse'] = update(job,d,prior,pts,p,episode=e)
    info = np.array([len(x),ok.sum(),has.sum(),(~has & ok).sum(),(~has & ~ok).sum(),
                     e['take'].sum(),(~has & e['take']).sum()],int)
    return score(job,d,paths),info


def summarize(rows):
    data = [x for x,_ in rows]
    r = package(data)
    r['routes'] = paired(data)
    prev = json.loads((ROOT/'radio_budget/validation.json').read_text('utf8'))
    fields = ('ticks','field_available','with_radio','field_only','neither','gyro','gyro_held_without_fix')
    r['observations'] = {}
    r['changes'] = {}
    for yr,s in r['scores'].items():
        baseline = prev['scores'][yr]
        for k in ('pass5','pass3','floor_count','wrong_xy_only','changes_joint','p90_m'):
            assert s['prior'][k]==baseline['prior'][k]
        r['changes'][yr] = {}
        for key in ('sparse','none'):
            assert s[key]['floor_count']==baseline[key]['floor_count']
            r['changes'][yr][key] = {k:s[key][k]-baseline[key][k]
                        for k in ('pass5','pass3','changes_joint','wrong_xy_only')}
        if yr=='previous':
            continue
        v = sum(n for job,(_,n) in zip(jobs(),rows) if yr in ('all',job[0]))
        count = dict(zip(fields,map(int,v)))
        old = prev['reception'][yr]['sparse']
        assert count['with_radio']==old['current_radio'] and count['gyro']==old['gyro']
        r['observations'][yr] = count
    for key,row in r['scores']['all'].items():
        print(key,row['pass5'],row['pass3'],row['floor_count'],row['changes_joint'],row['p90_m'])
    print(r['observations']['all'])
    return r


def lock():
    return {n:checksum(ROOT/n) for n in ('sparse_recovery/run.py','radio_budget/run.py',
        'radio_budget/validation.json','radio_budget/validation_lock.json','walking_signal/training.json',
        'walking_signal/fit.py','walking_signal/validate.py','walking_signal/radio.py',
        'signal_match/features.py','corridor_bank/controller.json','signal_path/base.json')}


if __name__=='__main__':
    verify(ROOT/'radio_budget/validation_lock.json',budget_lock())
    verify(HERE/'validation_lock.json',lock())
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,row in enumerate(pool.map(one,jobs())):
            rows.append(row)
            if i%8==0:print('walk',i+1,flush=True)
    verify(HERE/'validation.json',summarize(rows))
