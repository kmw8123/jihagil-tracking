"""Hold the starting tracker family fixed for both building cohorts."""
from collections import Counter,defaultdict
import numpy as np
from route_transfer import evaluate as ev
from . import cross,replay,check,stamp,save,read
from .pair import changes


def version():
    d=stamp('matched.py pair.py cross.py cross-research.json cross-external.json')
    for mode in ('research','external'):
        d.update(cross.version(mode))
    return d


def replay_views(mode):
    out=[]
    for s,i,w in replay.rows(mode):
        b=w['previous']
        z=cross.relative(b,w)
        out.append((s,i,dict(t=w['t'],base=b,origin=w['origin']),z))
    return out


def switches(rows):
    # Describe only at measured instants. Distances do not enter the estimator.
    stats=defaultdict(Counter)
    for site,i,d,z in rows:
        y=ev.truth(site,i)
        old,new=(ev.evaluate(d['t'],z[k],y,d['origin']) for k in ('previous','augmented'))
        j=d['t'].searchsorted(y[1:,0],side='right')-1
        gap=np.linalg.norm((z['augmented'][j,:2]-z['previous'][j,:2]),axis=1)
        for group,subset in [('near',gap<=3.),('middle',(gap>3.)&(gap<=8.)),
                             ('distant',gap>8.),('missing',~np.isfinite(gap))]:
            stats[group].update(changes(old[subset],new[subset]))
    return stats


def main():
    src=version()
    groups={}
    for mode in ('external','research'):
        paths=replay_views(mode)
        scores=cross.evaluate.compare(paths)
        check(scores['groups']['all']['previous']['pass5']==(357 if mode=='external' else 633),'Prior')
        if mode=='external':
            check(scores==read('cross-external')['groups']['original'],'Changed control')
        groups[mode]=dict(scores=scores,displacements=switches(paths))
        cross.evaluate.report(mode,scores)
    check(src==version(),'Source changes')
    save('matched',dict(source=src,groups=groups))


if __name__=='__main__':
    main()
