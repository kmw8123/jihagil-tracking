"""Ablate BLE in two branches. The frozen controller and the 2022 floor stay unchanged."""
from functools import lru_cache
import json
import numpy as np
from slot_signal.orbit_eval import (assets,step,jobs,file,load,causal,observations,mix,
      likelihood,combine,isolated,tracks,score,package,paired,alternatives,missing,
      features as orbit_features,orbit_model,inputs as original)
from .features import stripped,paired_context,quality
from .fit import (external,HERE,ROOT,MODELS,YEARS,checksum,verify,signature,
                  inputs as design,target,summarize)

CASES = ('prior','keep_id','keep_summary','wifi','equal','quality')


@lru_cache(None)
def weights(yr):
    trained = json.loads((HERE/'training.json').read_text('utf8'))[yr]['models']
    pts = assets(yr)[0]['prior'][1]
    w = {}
    for key in MODELS:
        f = external(yr,key)
        if checksum(f)!=trained[key]['digest']:
            raise ValueError('Mismatched weights')
        w[key] = (load(f),pts)
    return w,load(external(yr,'keys'))['keys']


def blend(left,right,fraction):
    f = np.asarray(fraction,float)
    if left.shape != right.shape or f.shape != (len(left),) or not np.isfinite(f).all() or (f<0).any() or (f>1).any():
        raise ValueError('Invalid mixing weights')
    return (1.-f[:,None])*left+f[:,None]*right


def infer(job,d,requested=CASES):
    yr = job[0]
    if job not in jobs() or yr not in YEARS or not set(requested).issubset(CASES):
        raise ValueError('Only registered development sites')
    t = d['t']
    observed = observations(job,t)
    a = load(file(job))
    base,keys = assets(yr)
    w,wk = weights(yr)
    x,ok = observed['combined']
    no,valid = stripped(observed)
    x,no = [causal(v,d['v'],'combined') for v in (x,no)]
    r,ready,rw,wready = paired_context(a,t,keys,wk)
    q,counts = quality(t,a,load(target(job)),keys,wready)
    pts = base['prior'][1]
    p = {}
    def get(key):
        if key not in p:
            if key=='old':
                model = base['prior']
                data = x,ok
            elif key=='prior':
                model = base['full']
                data = mix(x,r,'full'),ready
            elif key=='direction':
                model = orbit_model(yr)
                data = orbit_features(x,r),ready
            else:
                model = w[key]
                data = design(key,x,no,r,rw,ok,valid,ready,wready)[:2]
            p[key] = likelihood(model,data)[1]
        return p[key]
    result = {}
    if set(requested)&{'prior','equal','quality'}:
        result['prior'] = combine(get('old'),get('prior'),ready,.5),get('direction')
    if 'keep_id' in requested:
        result['keep_id'] = combine(get('anonymous'),get('keep_id'),ready&ok,.5),get('direction')
    if 'keep_summary' in requested:
        result['keep_summary'] = combine(get('old'),get('keep_summary'),wready&ok,.5),get('orbit')
    if set(requested)&{'wifi','equal','quality'}:
        result['wifi'] = combine(get('anonymous'),get('full'),wready&valid,.5),get('orbit')
    for key,f in (('equal',np.full(len(t),.5)),('quality',q)):
        if key in requested:
            result[key] = tuple(blend(a,b,f) for a,b in zip(result['prior'],result['wifi']))
    absent = missing(observed['field'][1])
    metrics = np.array([len(t),ready.sum(),wready.sum(),valid.sum(),absent.sum(),q.sum()])
    return pts,{name:result[name] for name in requested},absent,counts,metrics


def inputs(job,d,variant='wifi'):
    """Drop-in replacement for slot_signal.orbit_eval.inputs(job,d)."""
    if job not in jobs() or variant not in CASES:
        raise ValueError('Development only')
    if job[0] not in YEARS:
        return original(job,d)
    pts,values,absent,_,_ = infer(job,d,(variant,))
    return pts,*values[variant],absent


def replay(q,pts,p,a,absent):
    z = isolated(q,pts,p)
    if absent.any():
        y,ok,v = alternatives(q['prior'],q['v'],pts,a)['turn']
        take = ok & absent
        z = np.where(take,y,z)
        q = dict(q,v=np.where(take,v,q['v']))
    return tracks(q,dict(view=z))['view']


def one(job):
    d,q = step(job)
    old = load(file(job,'shift'))['turn']
    counts = meta = None
    if job[0] in YEARS:
        pts,signals,absent,counts,meta = infer(job,d)
        outputs = {k:replay(q,pts,p,a,absent) for k,(p,a) in signals.items()}
        np.testing.assert_allclose(outputs['prior'],old,rtol=0.,atol=1.e-6)
        for b in outputs.values():
            np.testing.assert_array_equal(b[:,2],old[:,2])
    else:
        # No BLE was ever observed at these sites. Exact same cached display.
        outputs = {name:old for name in CASES}
    return score(job,d,outputs),counts,meta


def lock():
    return {k:checksum(ROOT/k) for k in ('wifi_history/validate.py','wifi_history/training.json',
            'slot_signal/validate.py','slot_signal/orbit_eval.py','slot_signal/orbit.json',
            'slot_signal/orbit.py','slot_signal/packets.json','walking_signal/validate.py',
            'walking_signal/screen.py','causal_audit/isolated.py','signal_match/score.py')}


def main():
    verify(HERE/'training_lock.json',signature())
    verify(HERE/'validation_lock.json',lock())
    rows = []
    for i,job in enumerate(jobs()):
        rows.append(one(job))
        if i%10==0:print('walk',i+1,flush=True)
    data = [a for a,_,_ in rows]
    report = package(data)
    report['routes'] = paired(data)
    report['packets'] = {}
    for yr in YEARS:
        subset = [v for j,v in zip(jobs(),rows) if j[0]==yr]
        totals = sum(v[2] for v in subset)
        report['packets'][yr] = dict(records=len(subset),ticks=int(totals[0]),original_ready=int(totals[1]),
            wifi_ready=int(totals[2]),anonymous_valid=int(totals[3]),missing_magnet=int(totals[4]),
            wifi_weight=round(float(totals[5]/totals[0]),5),**summarize([v[1] for v in subset]))
    ref = json.loads((ROOT/'slot_signal/orbit.json').read_text('utf8'))['scores']
    for yr,r in report['scores'].items():
        for k in ('pass5','pass3','wrong_both','wrong_xy_only','changes_joint','floor_count','p90_m'):
            assert r['prior'][k]==ref[yr]['turn'][k]
        for key,a in r.items():
            assert a['floor_count']==r['prior']['floor_count']
            print(yr,key,a['pass5'],a['pass3'],a['changes_joint'],a['p90_m'],a['gain'],a['loss'],flush=True)
    verify(HERE/'validation.json',report)


if __name__=='__main__':main()
