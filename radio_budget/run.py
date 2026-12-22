"""Mask received Wi-Fi and BLE ahead of all models, including the yaw fallback."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import json
from slot_signal.stress import restrict
from slot_signal.validate import inertial,events,likelihood,combine,context,mix,causal,isolated
from slot_signal.orbit import missing
from slot_signal.orbit_fit import features
from heading_rescue.model import relative
from heading_rescue.gap import versions
from walking_signal.radio import source,target,build,withhold,dest
from wifi_history.features import wifi_packet
from corridor_bank.realtime import assets,file,YEARS
from corridor_bank.combined import models
from signal_path.prepare import (jobs,signals,cache,display,score,package,paired,load,
                                 ROOT,PREVIOUS,verify,checksum)

HERE = Path(__file__).resolve().parent
CASES = ('prior','no_floor_radio','wifi','wifi_nofloor','anonymous','sparse','sparse_ble','none')


def mask(aux,packets,start,case):
    """Anonymous aggregates and both registered branches see the same receipt times."""
    if case not in CASES:
        raise ValueError('Unknown case')
    name = {'prior':'full','no_floor_radio':'full','anonymous':'full','wifi_nofloor':'wifi'}.get(case,case)
    observed = withhold(aux,start,name)
    reg = restrict(packets,observed,'unknown' if case=='anonymous' else name)
    return observed,reg


def stream(d,prior,acc,seen,reg,assets_,turn,require_wifi):
    t = d['t']
    x = build(t,acc,seen)
    raw,ok = x['combined']
    absent = missing(x['field'][1])
    cols = causal(raw,d['v'],'combined')
    weights,wk,keys = assets_
    pts,p = likelihood(weights['base'],(cols,ok))
    np.testing.assert_array_equal(pts,d['pts'])
    wifi = wifi_packet(reg) if require_wifi else reg
    r,ready = context(events(wifi,t,wk))
    if require_wifi:
        ready &= ok
    if ready.any():
        full = likelihood(weights['radio'],(mix(cols,r,'full'),ready))[1]
        p = combine(p,full,ready,.5)
    q = dict(d,prior=prior)
    z = isolated(dict(q,v=d['delta']),pts,p)
    active = d['delta']
    take = np.zeros(len(t),bool)
    if absent.any():
        # Same gyro-only fallback as corridor_bank.combined.heading. Rebuild
        # joint slots from masked packets, never from the complete cache.
        allr,valid = context(events(reg,t,keys))
        rel = relative(turn,abs(d['v']))
        motion = causal(np.empty((len(t),0)),rel,'combined')
        aux = likelihood(weights['backup'],(features(motion,allr),valid))[1]
        gyro = relative(turn,abs(d['delta']))
        y,allow,v = versions(prior,gyro,pts,aux)['hold']
        take = absent & allow
        z = np.where(take,y,z)
        active = np.where(take,v,d['delta'])
    e = dict(q,z=z,p=p,active=active,take=take)
    # Return only counts. No timestamps, source IDs or positions are exported.
    w = raw[:,x['field'][0].shape[1]:]
    current = (w[:,:w.shape[1]//2] > 0.).any(1)
    counter = np.array([len(t),len(np.unique(seen['WIFI'][:,0])),len(seen['BLE4']),
                       current.sum(),ready.sum(),absent.sum(),take.sum()],int)
    return e,counter


def one(job):
    if job not in jobs():
        raise ValueError('Development only')
    yr,_,i = job
    original = signals(job)
    base = load(cache(job))['view']
    # Filter away every cached probability, selected trajectory and heading.
    d = {k:original[k] for k in ('v','delta','t','start','origin','ref','pressure','pts')}
    plain = load(dest(job))['plain']
    np.testing.assert_array_equal(plain[:,:2],original['prior'][:,:2])
    prior = original['prior']
    with np.load(source(job),allow_pickle=False) as f:
        acc = f['ACCE']
    aux = load(target(job))
    reg = load(file(job))
    args = assets(yr)
    turn = inertial(job,d)['turn']
    paths,meta,done = {},{},{}
    for case in CASES:
        # Same complete Wi-Fi only in the two scenarios that can retain its floor.
        a = prior if case in ('prior','wifi') else plain
        same = np.array_equal(prior,a,equal_nan=True)
        seen,packets = mask(aux,reg,d['start'][0],case)
        signature = (len(seen['WIFI']),len(seen['BLE4']),case=='anonymous',same)
        if signature in done:
            previous = done[signature]
            paths[case],meta[case] = paths[previous],meta[previous]
            continue
        done[signature] = case
        e,count = stream(d,a,acc,seen,packets,args,turn,yr in YEARS)
        if case=='prior':
            for k in ('p','z','take','active'):
                np.testing.assert_allclose(e[k],original[k],rtol=0.,atol=1.e-6)
            view = base
        else:
            view = display(e,models(job,e)['supported'])
        np.testing.assert_array_equal(view[:,2],a[:,2])
        if case in ('none','anonymous') and (count[4] or count[6]):
            raise AssertionError('Unmasked registry')
        paths[case],meta[case] = view,count
    # No scoring marks or their times enter reception budgeting or model inference.
    return score(job,d,paths),meta


def report(rows):
    data = [x for x,_ in rows]
    r = package(data)
    r['routes'] = paired(data)
    ref = json.loads((PREVIOUS/'controller.json').read_text('utf8'))['scores']
    fields = ('ticks','wifi_callbacks','ble_packets','current_radio','registered','mag_gap','gyro')
    r['reception'] = {}
    for yr,result in r['scores'].items():
        for key in ('pass5','pass3','floor_count','p90_m','changes_joint','wrong_xy_only','missing'):
            assert result['prior'][key]==ref[yr]['adaptive'][key]
        for case,out in result.items():
            anchor = 'prior' if case in ('prior','wifi') else 'no_floor_radio'
            assert out['floor_count']==result[anchor]['floor_count']
        if yr=='previous':
            continue
        counts = [v for job,(_,v) in zip(jobs(),rows) if yr in ('all',job[0])]
        r['reception'][yr] = {key:dict(zip(fields,map(int,sum(a[key] for a in counts)))) for key in CASES}
    for key,row in r['scores']['all'].items():
        print(key,row['pass5'],row['pass3'],row['changes_joint'],row['floor_count'],row['p90_m'],flush=True)
    return r


def lock():
    return {n:checksum(ROOT/n) for n in ('radio_budget/run.py','corridor_bank/controller.json',
        'corridor_bank/controller.py','signal_path/prepare.py','corridor_bank/combined.py',
        'slot_signal/stress.py','walking_signal/radio.py','signal_match/features.py',
        'heading_rescue/gap.py','slot_signal/features.py','corridor_bank/realtime.py',
        'corridor_bank/predict.py','corridor_bank/model.py','corridor_bank/model.npz')}


if __name__=='__main__':
    verify(HERE/'validation_lock.json',lock())
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i,item in enumerate(pool.map(one,jobs())):
            rows.append(item)
            if i%5==0:print('walk',i+1,flush=True)
    verify(HERE/'validation.json',report(rows))
