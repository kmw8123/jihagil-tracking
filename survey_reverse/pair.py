"""Compare deployment candidates to the same original, even across floor changes."""
from collections import Counter,defaultdict
from signal_match.score import seq,undirected
from floor_atlas.conditional import interval
from route_transfer import evaluate as ev
import numpy as np
from . import cross,check,read,save,stamp


def version():
    return cross.version('external')|stamp('cross.py cross-external.json pair.py')


def changes(a,b):
    check(len(a)==len(b) and np.array_equal(a[:,2],b[:,2]),'Observations')
    out=Counter(n=len(a),invalid=int((~np.isfinite(a[:,0])).sum()))
    for k,r in [('floor',np.inf),('joint5',5.),('joint3',3.)]:
        x,y=[(z[:,1]==1)&(z[:,0]<=r) for z in (a,b)]
        out.update({k+'_old':int(x.sum()),k+'_new':int(y.sum()),
              k+'_gain':int((y&~x).sum()),k+'_loss':int((x&~y).sum())})
    return out


def main():
    src=version()
    raw,pressure=cross.prepare('external')
    meta=cross.pressure.site.ready()
    pairs={}
    stats=defaultdict(Counter)
    for (s,i,d,views),(site,j,e,result) in zip(raw,pressure,strict=True):
        check(s==site and i==j,'Mismatched sequence')
        code=cross.pressure.site.codes(s,'validation')[i]
        gyro=bool(cross.pressure.site.load(s,code,meta)['gyro'])
        y=ev.truth(s,i)
        a=ev.evaluate(d['t'],views['previous'],y,d['origin'])
        b=ev.evaluate(e['t'],result['damp'],y,e['origin'])
        key=(s,undirected(seq(y)))
        counts=changes(a,b)
        pairs.setdefault(key,np.zeros(2,int))[:]+=[len(a),counts['joint5_new']-counts['joint5_old']]
        for k in ('all','gyro' if gyro else 'no_gyro','reversed' if s=='CAR' else 'other'):
            stats[k].update(counts)
        for k,condition in [('change',a[:,2]==1),('same',a[:,2]==0)]:
            stats[k].update(changes(a[condition],b[condition]))
    check(src==version(),'Inputs changed')
    r=interval(pairs)
    save('pair',dict(source=src,groups=stats,paired=r))
    for k,v in stats.items():
        print(k,*[v[x] for x in ('n','joint5_old','joint5_new','joint5_gain','joint5_loss','floor_new')])
    print(r)


if __name__=='__main__':
    main()
