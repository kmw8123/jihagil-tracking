"""Compare stronger response or greater recall. Choose before reading the replay."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from field16 import assessment
from map_motion import inputs, compute, policy as old, motion, surface, MODES
from . import evaluate, build, learn, carry, policy, HERE, stamps
from .sensors import sv


def version(group):
    return evaluate.source(group) | stamps('carry.py follow.py development.json choice.json' +
                (' stronger-development.json' if group=='regression' else ''))


def predict(args):
    group,i=args
    a=inputs.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    net=learn.load(i)
    data=build.load(build.path(i),group)
    state=motion.Motion(surface.surface(a).angle,motion.coefficients(i))
    stream=zip(a['heading'],a['velocity'],a['turn'],a['rise'],strict=True)
    step=np.array([.5*sum(state.tick(*u)) for u in stream])
    tracks=carry.track(a['floor'],step,data,net)
    results={}
    for m in MODES:
        base,age,_=evaluate.prior(a,group,i,m,coef)
        results[m]=carry.render(base,age,tracks),age
    print(group,i,flush=True)
    return results


def choose(tables):
    rows=[tables[k] for k in policy.PRIMARY]
    options={}
    for name in ('prior',*carry.NAMES):
        new=[r['scores'][name] for r in rows]
        old=[r['scores']['prior'] for r in rows]
        if any(b['pass5']<a['pass5'] or b['p90_m']>a['p90_m']*1.1+1.
               for a,b in zip(old,new,strict=True)):
            continue
        options[name]=[sum(b['pass5'] for b in new),sum(b['pass3'] for b in new),
                       -sum(t['screens'][name]['reverse_4'] for t in rows)]
    return dict(options=options,selected=max(options,key=options.get))


def main(group):
    source=version(group)
    if group=='regression':
        dev=policy.read('stronger-development')
        if dev['source']!=version('development') or dev['choice']!=choose(dev['modes']):
            raise ValueError('Changed selection')
    ids=compute.ids(group)
    with ProcessPoolExecutor(max_workers=3) as pool:
        runs=dict(zip(ids,pool.map(predict,[(group,i) for i in ids]),strict=True))
    labels=assessment.labels(group)
    tables={}
    for m in MODES:
        rows=[(label,*runs[i][m]) for i,label in labels.items()]
        tables[m]=r=assessment.table(rows)
        expected=policy.read(group)['modes'][m]
        if any(r[k]['prior']!=expected[k]['prior'] for k in ('scores','screens')):
            raise ValueError('Changed baseline')
        print(m,[(k,s['pass5'],s['pass3'],s['p90_m'],r['screens'][k]['reverse_4'])
                 for k,s in r['scores'].items()],flush=True)
    choice=choose(tables) if group=='development' else dev['choice']
    print(choice,flush=True)
    if source!=version(group):
        raise ValueError('Changed model')
    sv.train.dump(HERE/('stronger-'+group+'.json'),dict(source=source,choice=choice,modes=tables))


if __name__=='__main__':
    main(sys.argv[1])
