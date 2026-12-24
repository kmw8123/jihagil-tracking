"""Factorial analysis of two already frozen display streams. No retraining."""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from floor_response import replay as levels
from signal_match.score import seq,undirected
from floor_atlas.conditional import interval
from .evaluate import ev,metrics
from . import replay,model,stamp,check,save

LAYERS=('inertial','arrival','hybrid','response')


def version():
    return stamp('joint.py JOINT.md evaluate.py freeze.json ../floor_response/replay.py '
                 '../floor_response/freeze.json ../floor_response/aggregate.json '
                 '../yaw_anchor/evaluate.py ../route_transfer/evaluate.py '
                 '../signal_match/score.py ../floor_atlas/conditional.py')


def pair():
    for (s,i,d,h),(a,j,f,v) in zip(replay.frozen(),levels.frozen(),strict=True):
        check((a,j)==(s,i),'Reordered walks')
        np.testing.assert_array_equal(d['t'],f['t'])
        np.testing.assert_array_equal(d['origin'],f['origin'])
        np.testing.assert_array_equal(h['previous'],v['inertial'])
        for layer in LAYERS:
            np.testing.assert_array_equal(v[layer][:,:2],h['previous'][:,:2])
        yield s,i,d,h,v


def run():
    src=version()
    pairs=list(pair())
    values=defaultdict(list)
    routes=defaultdict(dict)
    for s,i,d,h,v in pairs:
        t=d['t']
        y=ev.truth(s,i)
        group=(s,undirected(seq(y)))
        for k in model.ARMS:
            for layer in LAYERS:
                tag=k+'_'+layer
                path=np.column_stack((h[k][:,:2],v[layer][:,2]))
                r=ev.evaluate(t,path,y,d['origin'])
                values[tag].append(r)
                n=int(((r[:,0]<=5.)&(r[:,1]==1)).sum())
                if tag=='previous_inertial':
                    base=n
                routes[tag].setdefault(group,np.zeros(2,int))[:]+=[len(r),n-base]
    results={}
    for k,rows in values.items():
        e=np.vstack(rows)
        turning=e[:,2]==1
        g=metrics.metrics
        a=g.scores(rows)
        results[k]=dict(a,**g.paired(values['previous_inertial'],rows),
                        change_floor=int(e[turning,1].sum()),
                        change3=int(((e[:,0]<=3.)&(e[:,1]==1)&turning).sum()),
                        over10=int(((e[:,0]>10.)&(e[:,1]==1)).sum()),paired=interval(routes[k]))
        print(k,a['floor'],a['pass3'],a['pass5'],a['change5'],results[k]['over10'])
    check(src==version() and len(pairs)==9,'Source drift')
    save('joint',dict(source=src,results=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
