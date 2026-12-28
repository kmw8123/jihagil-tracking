"""Stability study. Do not select or deploy a seed."""
import numpy as np
from collections import defaultdict
from hashlib import sha256
from .run import p,sm,HOME,HERE,locate,trace,recover,evaluate,collect
from .radio_guard import receive

SEEDS=(9147,9148,9149,9150,9151)

def prepare(site,f,geometry,index):
    w=p.src.view(site,f)
    cache=p.src.CACHE/('sealed-'+site+'-'+f.name)
    p.check(index[cache.name]==p.sha(cache),'Trajectory')
    with np.load(cache,allow_pickle=False) as z:raw=z['learned']
    d=sm.load_map(site,w['start'])
    events=sm.observations(f,d[2])
    obs=receive(events,w['t'])
    p.check(obs==sm.observe(events,w['t']),'Radio clock mismatch')
    stairs=p.registered(geometry[site],d[1],False)
    fixed,_=recover(w['t'],w['p'],w['start'],raw,obs,stairs)
    return w,d,obs,stairs,fixed

def pair(inputs,seed,spread):
    w,d,obs,stairs,fixed=inputs
    forecasts=[];frames=[]
    for change in [False,True]:
        a,b={},{}
        base,_=locate(w,fixed,d,obs,{},seed=seed,alternative=change,frames=a)
        branch,mark=locate(w,fixed,d,obs,stairs,seed=seed,alternative=change,frames=b)
        forecasts.append(trace(base,branch,mark,spread)['fade'])
        frames.append((a,b))
    np.testing.assert_array_equal(forecasts[0][:,2],forecasts[1][:,2])
    return forecasts,frames

def compact(row):
    def diff(k):return row['current'][k]-row['control'][k]
    return dict(control=row['control']['hit5'],current=row['current']['hit5'],
        gain=diff('hit5'),gain3=diff('hit3'),gain_transition=diff('transition5'),
        old_support=row['old_support'],new_support=row['new_support'],
        gained=row['gained'],lost=row['lost'])

def main():
    original=p.read(HERE/'comparison.json')
    p.check(all(p.sha(HERE/k)==v for k,v in original['source'].items()),'Comparison')
    geometry,maps=p.geometry()
    lock=p.read(p.HERE/'locked.json')
    p.check(p.pins()==lock['source'] and maps==lock['public_maps'],'Map')
    prior=p.read(HOME/'calibration.json')['prior']
    spread=np.hypot(prior['angle_rad'],prior['speed_log'])
    index=p.read(p.src.HERE/'sealed.json')['hashes']
    rows={k:defaultdict(list) for k in SEEDS}
    seals={k:sha256() for k in SEEDS}
    for i,(s,f) in enumerate(p.src.files(p.src.EVAL)):
        inputs=prepare(s,f,geometry,index)
        for seed in SEEDS:
            forecasts,frames=pair(inputs,seed,spread)
            for arr in forecasts:seals[seed].update(arr.tobytes())
            # Labels stay outside prepare/pair and are never a model argument.
            row=evaluate(inputs[0]['t'],forecasts,frames,p.src.label(f))
            del frames
            for group in (s,'all'):rows[seed][group].append(row)
        print('walk',i+1,flush=True)
    scores={}
    for g,r in rows[9147].items():p.check(collect(r)==original['scores'][g],'Primary changed')
    for k,v in rows.items():
        scores[str(k)]={g:compact(collect(r)) for g,r in v.items()}
        for g,r in v.items():
            changes=[collect([x]) for x in r]
            scores[str(k)][g].update(walks_up=sum(z['gained']>z['lost'] for z in changes),
                walks_down=sum(z['gained']<z['lost'] for z in changes))
    pins={k:p.sha(HERE/k) for k in ['SEEDS.md','seeds.py','radio_guard.py','comparison.json']}
    report=dict(field_verified=False,development=True,source=pins,scores=scores,
        prediction={str(k):v.hexdigest() for k,v in seals.items()})
    p.src.save_json(HERE/'seeds.json',report)
    print({k:x['all'] for k,x in scores.items()})
if __name__=='__main__':main()
