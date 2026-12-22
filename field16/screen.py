"""Apply two alternatives to the same memory observations at 2 Hz."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from history_rank import direction
from . import damping, prepare, stress, predict, memory, assessment
from .prepare import sv,HERE

MODES = ('full','sparse','none',*stress.PHASES)


def version():
    return {k:sv.train.digest(HERE/k) for k in ['screen.py','damping.py','stability.json',
                                                '../history_rank/direction.py']}


def generate(i):
    a = prepare.load(i)|stress.load(i)
    d = predict.load(i)
    z,p = d['field_z'],d['field_p']
    peaks = memory.clusters(z,p,np.zeros_like(p))
    v = a['velocity']
    anchors = memory.consensus(*peaks,a['none'][:,2],v)
    n = len(v)//2
    out = {}
    for mode in MODES:
        age = a[mode+'_age']
        m = memory.render(a[mode],age,v,*anchors)
        r = damping.render(m,v)
        np.testing.assert_array_equal(r[:n],damping.render(m[:n],v[:n]))
        out[mode] = dict(prior=a[mode],memory=m,inertia=direction.render(m,v),offset=r),age
    return out


def main():
    src = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        out = dict(zip(prepare.ALL,pool.map(generate,prepare.ALL),strict=True))
    docs = {}
    for group in ('development','regression'):
        labels = assessment.labels(group)
        docs[group] = {}
        for mode in MODES:
            rows = [(row,*out[i][mode]) for i,row in labels.items()]
            table = assessment.checked(group,mode,rows)
            ref = sv.train.jsonfile(HERE/'stability.json')[group][mode]
            if table['scores']['memory']!=ref['scores']['memory']:
                raise ValueError('Wrong inputs')
            docs[group][mode] = {k:{name:x for name,x in vals.items() if name!='memory'}
                                 for k,vals in table.items()}
    if src!=version():
        raise ValueError('Changed source')
    sv.train.dump(HERE/'screen.json',dict(source=src,**docs))


if __name__=='__main__':
    main()
