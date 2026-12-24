"""Scoring after the trajectory freeze. Turn annotations never enter online inference."""
from collections import defaultdict,Counter
import numpy as np
from tracking.filter import xy
from corridor_posterior import evaluate as ev
from . import replay,read,save,stamp,check


def version():
    return stamp('views.json evaluate.py ../corridor_posterior/evaluate.py ../tracking/evaluate.py '
                 '../route_transfer/evaluate.py ../yaw_anchor/evaluate.py '
                 '../floor_atlas/conditional.py ../route_evidence/motion.json')


def turn(y,origin):
    v=np.diff(xy(y,origin),axis=0)
    d=v[:,0]+1j*v[:,1]
    reliable=(abs(d)>=2.)&(np.diff(y[:,3])==0)
    usable=np.r_[False,reliable[:-1]&reliable[1:]]
    angle=np.r_[0.,abs(np.angle(d[1:]*d[:-1].conj(),deg=True))]
    return {'turn':usable&(angle>=45.),'low':usable&(angle<45.),'unknown':~usable}


def group(items):
    groups=defaultdict(lambda:defaultdict(Counter))
    for s,i,d,views in items:
        y=ev.ev.truth(s,i)
        flags=turn(y,d['origin'])
        flags[s]=np.ones(len(y)-1,bool)
        for arm,r in views.items():
            e=ev.ev.evaluate(d['t'],r,y,d['origin'])
            ok=(e[:,1]==1)&(e[:,0]<=5.)
            close=(e[:,1]==1)&(e[:,0]<=3.)
            if arm=='previous':
                base=ok
            for g,m in flags.items():
                groups[g][arm].update(points=int(m.sum()),pass5=int((ok&m).sum()),
                     pass3=int((close&m).sum()),gained=int((ok&~base&m).sum()),
                     lost=int((~ok&base&m).sum()),change5=int((ok&m&(e[:,2]==1)).sum()))
    return groups


def main():
    src=version()
    rows=list(replay.frozen())
    result=ev.compare(rows)
    ev.report('external',result)
    old=read('../route_evidence/motion')['result']['groups']['all']
    for k,ref in [('previous','heading'),('fused','fused'),('protected','previous')]:
        row=result['groups']['all'][k]
        check(all(v==row[t] for t,v in old[ref].items() if t not in ('gained','lost')),'Baseline drift')
    stats=group(rows)
    for g,v in stats.items():
        print(g,v['previous']['points'],[m['pass5'] for m in v.values()])
    check(src==version(),'Scoring input drift')
    save('scores',dict(source=src,result=result,detail=stats))


if __name__=='__main__':
    main()
