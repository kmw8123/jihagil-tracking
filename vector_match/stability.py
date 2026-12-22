"""Validate inertial smoothing with identical timestamps and zero extra lookahead."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from field16 import assessment
from map_motion import inputs, compute, policy as old, motion, surface, MODES
from . import evaluate, build, learn, carry, policy, rank, ease, HERE, stamps
from .sensors import sv


def version(group):
    return evaluate.source(group) | stamps('ease.py stability.py carry.py stronger-development.json '
                'stronger-regression.json regression.json'+
                (' motion-development.json' if group=='regression' else ''))


def render(base,age,step,tracks):
    vec=rank.Display()
    direct=carry.Follow(False)
    filters={k:ease.Ease(k in ('adaptive','combined')) for k in ease.NAMES}
    out={k:[] for k in filters}
    for a,t,d,z,w,y,p in zip(base,age,step,*tracks['vector'],*tracks['rotate'],strict=True):
        match=vec.tick(a,t,z,w)
        model=direct.tick(a,t,y,p)
        # Combine the two only while the regression model is confident.
        mix=rank.clip(p/.10)
        blend=(mix*model[0]+(1.-mix)*match[0],mix*model[1]+(1.-mix)*match[1],a[2])
        for name,v in zip(ease.NAMES,(a,model,model,blend),strict=True):
            out[name].append(filters[name].tick(v,d))
    return {'prior':base,**{k:np.array(v) for k,v in out.items()}}


def predict(args):
    group,i=args
    a=inputs.load(i)
    coef=np.array(old.read('preference')['coefficients'])
    net=learn.load(i)
    data=build.load(build.path(i),group)
    state=motion.Motion(surface.surface(a).angle,motion.coefficients(i))
    stream=zip(a['heading'],a['velocity'],a['turn'],a['rise'],strict=True)
    step=np.array([.5*sum(state.tick(*u)) for u in stream])
    tracks=rank.banks(data,net,a['floor'],step)
    results={}
    for m in MODES:
        base,age,_=evaluate.prior(a,group,i,m,coef)
        results[m]=render(base,age,step,tracks),age
    return results


def main(group):
    source=version(group)
    if group=='regression':
        dev=policy.read('motion-development')
        if dev['source']!=version('development') or dev['choice']!=ease.choose(dev['modes']):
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
        print(m,[(k,s['pass5'],s['pass3'],round(s['p90_m'],2),r['screens'][k]['reverse_4'])
                 for k,s in r['scores'].items()],flush=True)
    choice=ease.choose(tables) if group=='development' else dev['choice']
    print(choice,flush=True)
    if source!=version(group):
        raise ValueError('Changed model')
    sv.train.dump(HERE/('motion-'+group+'.json'),dict(source=source,choice=choice,modes=tables))


if __name__=='__main__':
    main(sys.argv[1])
