"""Recover prior display trajectories during externally scheduled interruptions."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from outage import interruption,handover
from .prepare import sv,cache,HERE,LOCAL,ALL

PHASES = ('0','40','80')


def version():
    return {k:sv.train.digest(HERE/k) for k in ['stress.py','../outage/interruption.py',
           '../outage/handover.py','../outage/transition.json']}


def file(i):
    return LOCAL/('burst-'+cache.name(i))


def generate(job):
    i,row = job
    entries = interruption.generate(job)
    payload = {}
    for phase in PHASES:
        age,old,mixed,_ = entries[phase]
        payload[phase] = handover.render(old,mixed,age)
        payload[phase+'_age'] = age
    np.savez(file(i),**payload)
    return file(i).name,sv.train.digest(file(i))


def load(i):
    meta = sv.train.jsonfile(LOCAL/'burst.json')
    p = file(i)
    if meta['source']!=version() or sv.train.digest(p)!=meta['files'][p.name]:
        raise ValueError('Rebuild reception masks')
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    inputs = interruption.replay.load('development')|interruption.replay.load('regression')
    if set(inputs)!=set(ALL):
        raise ValueError('Different walks')
    src = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(generate,inputs.items()))
    if src!=version():
        raise ValueError('Rebuild controls')
    sv.train.dump(LOCAL/'burst.json',dict(source=src,files=files))
