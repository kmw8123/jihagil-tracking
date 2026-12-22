"""Generate all display trajectories without accessing current checkpoints."""
from concurrent.futures import ProcessPoolExecutor
import sys
import cv2
import numpy as np
from threadpoolctl import threadpool_limits
from uah_trial import tracker, plan, landings, sensitivity, compare, score
from . import cache, training, rotations, course, recovery
from .cache import sv, HERE, LOCAL

POLICIES = ('baseline','learned','recover')
MODES = ('full','sparse','none')


def source():
    return {k:sv.train.digest(HERE/k) for k in ('cache.py','gyro.py','course.py','rotations.py',
                       'recovery.py','training.py','fit.json','replay.py','../uah_trial/result.json',
                       '../uah_trial/tracker.py','../uah_trial/sensitivity.json')}


def file(i):
    return LOCAL/('views-'+cache.name(i))


def generate(i):
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        omit = None if i in cache.REG else i[0]
        coef,base = training.parameters(omit)
        a,imu,events = cache.load(i)
        raw = dict(imu,v=imu['v']/base)
        inc = rotations.load(i,a['t'])
        new = course.predict(raw,inc,coef)
        cut = min(241,len(inc)//2)
        prefix = course.predict({k:x[:cut] for k,x in raw.items()},inc[:cut],coef)
        for k in new:
            np.testing.assert_allclose(prefix[k],new[k][:cut],atol=1e-10,rtol=0)
        with sv.data() as z:
            diagram = plan.build(z,a['origin'])
            cores = landings.symbols(z,diagram,a['origin'],omit)
        out = dict(t=a['t'],start=a['start'],origin=a['origin'])
        actions = {'full':events, 'sparse':sensitivity.limited(a['t'],events,30.), 'none':{}}
        for mode,obs in actions.items():
            out[mode+'_age'] = sensitivity.age(a['t'],obs)
            for policy in POLICIES:
                key = mode+'_'+policy
                if policy=='recover' and not obs:
                    out[key] = out[mode+'_learned']
                    continue
                run = recovery.estimate if policy=='recover' else tracker.estimate
                motion = imu if policy=='baseline' else new
                view = run(a,diagram,motion,obs,cores=cores)
                if not np.array_equal(np.isfinite(view),np.isfinite(a['s'])):
                    raise ValueError('Missing displays')
                compare.profile(view)
                out[key] = view
        # The real prefix uses only sensor values and events available then.
        part = {k:(x[:cut] if k in ('t','s','gps') else x[:cut+1] if k=='pressure' else x)
                for k,x in a.items()}
        first = recovery.estimate(part,diagram,prefix,{k:v for k,v in events.items() if k<cut},cores)
        np.testing.assert_allclose(first,out['full_recover'][:cut],rtol=0,atol=1e-8)
        np.savez(file(i),**out)
        print('Replayed',i,len(a['t']),flush=True)
        return file(i).name,sv.train.digest(file(i))


def ids(group):
    return {'development':sv.ALL,'regression':cache.REG}[group]


def load(group):
    info = sv.train.jsonfile(LOCAL/(group+'.json'))
    if info['source']!=source():
        raise ValueError('Changed model')
    rows = {}
    for i in ids(group):
        p = file(i)
        if sv.train.digest(p)!=info['files'][p.name]:
            raise ValueError('Changed predictions')
        with np.load(p,allow_pickle=False) as f:
            rows[i] = dict(f)
    return rows


def main(group):
    src = source()
    if group=='regression':
        load('development')
        if score.forecasts()[2]!=sv.train.jsonfile(LOCAL/'cache.json')['stamp']:
            raise ValueError('Wrong replay')
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(generate,ids(group)))
    if src!=source():
        raise ValueError('Source changed during replay')
    sv.train.dump(LOCAL/(group+'.json'),dict(source=src,files=files))


if __name__=='__main__':
    main(sys.argv[1])
