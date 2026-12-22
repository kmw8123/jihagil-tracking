"""Cache private causal inputs from a prior immutable replay, never its scoring labels."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from field16 import prepare as field
from map_motion import inputs, motion, surface, compute, policy as old
from vector_match import learn, settle, rank, build, carry, evaluate
from . import stamps, MODES

sv=inputs.sv
LOCAL=sv.LOCAL/'axis_walk'


def source():
    return stamps('prepare.py ../vector_match/settle.py ../vector_match/carry.py '
       '../vector_match/bounded-development.json ../vector_match/bounded-regression.json '
       '../vector_match/learn.py ../vector_match/evaluate.py ../vector_match/rank.py '
       '../vector_match/build.py ../map_motion/returning.py ../map_motion/preference.json '
       '../map_motion/inputs.py ../map_motion/motion.py ../map_motion/stride.json '
       '../map_motion/surface.py ../field16/prepare.py ../outage/cache.py')


def path(i):
    return LOCAL/('base-'+inputs.cache.name(i))


def worker(args):
    group,i=args
    a=inputs.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    net=learn.load(i)
    matches=build.load(build.path(i),group)
    geo=surface.surface(a)
    motion_model=motion.Motion(geo.angle,motion.coefficients(i))
    u=zip(a['heading'],a['velocity'],a['turn'],a['rise'],strict=True)
    step=np.array([.5*sum(motion_model.tick(*r)) for r in u])
    p=rank.rate(net,matches['x'])
    z,w=rank.trace(a['floor'],step,matches['z'],p,True)
    radio=inputs.cache.load(i)[0]
    np.testing.assert_array_equal(a['t'],radio['t'])
    payload=dict(step=step,z=z,w=w,pressure=radio['pressure'],height=radio['height'])
    for mode in MODES:
        base,age,_=evaluate.prior(a,group,i,mode,coef)
        state=carry.Follow(False)
        limit=settle.Adjust('medium')
        payload[mode]=np.array([limit.tick(b,state.tick(b,t,h,q),d)
            for b,t,h,q,d in zip(base,age,z,w,step,strict=True)])
    p=path(i)
    np.savez(p,**payload)
    print(group,i,len(step),flush=True)
    return p.name,sv.train.digest(p)


def main(group):
    sv.private(LOCAL)
    src=source()
    ids=compute.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        info=dict(pool.map(worker,[(group,i) for i in ids]))
    if src!=source():
        raise ValueError('Source changed')
    sv.train.dump(LOCAL/('base-'+group+'.json'),dict(source=src,files=info))


def load(i):
    group='development' if i in sv.ALL else 'regression'
    meta=sv.train.jsonfile(LOCAL/('base-'+group+'.json'))
    if source()!=meta['source'] or sv.train.digest(path(i))!=meta['files'][path(i).name]:
        raise ValueError('Regenerate control')
    with np.load(path(i),allow_pickle=False) as data:
        return inputs.load(i),dict(data)


if __name__=='__main__':
    main(sys.argv[1])
