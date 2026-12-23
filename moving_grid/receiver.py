"""Fit one per-site network for all three receipt schedules. No validation readers."""
import sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import generate as g,LOCAL,SITES,check,read,save,source,digest

MODES=('off','sparse','full')


def version():
    return g.version('phone','train')|source('receiver.py RECEPTION.md')


def select(w,keys,case):
    if case not in MODES:
        raise ValueError('Unknown reception')
    t=w['t']
    when=w['time']
    use=(when>t[0]-.5)&(when<=t[-1])&(w['age']<=5.)&(w['db']>-104.)
    known=np.zeros(len(when),bool)
    for k,ids in enumerate(keys):
        known|=(w['kind']==k)&np.isin(w['source'],ids)
    use&=known
    if case=='off':
        use[:]=False
    elif case=='sparse':
        use&=w['kind']==0
        accepted=[]
        for stamp in np.unique(when[use]):
            if not accepted or stamp-accepted[-1]>=30.:
                accepted.append(stamp)
        use&=np.isin(when,accepted)
    filtered={k:w[k] for k in ('t','mag','valid')}
    filtered.update({k:w[k][use] for k in g.learn.h.PACKET})
    return filtered


def assemble(rows,keys):
    rng=np.random.default_rng(71432)
    x,y,grid,basis,used=g.learn.assemble(rows,keys,'research')
    counts=Counter()
    start=0
    for w in rows:
        a=g.learn.samples.anchors(w)
        ok=a['ok']&(a['error']<=2.)&np.isfinite(w['f'])
        section=x[start:start+int(ok.sum())]
        start+=len(section)
        draw=rng.choice(MODES,len(section),p=(.30,.25,.45))
        for label in MODES:
            take=draw==label
            if not take.any():
                continue
            sensor=select(w,keys,label)
            alternative=g.learn.features(sensor,w['v'],w['f'],keys,'research')[ok]
            np.testing.assert_array_equal(alternative[:,:182],section[:,:182])
            if label=='full':
                np.testing.assert_array_equal(alternative[take],section[take])
            if label=='off':
                check(not np.any(alternative[:,182:]),'Radio leakage')
            section[take]=alternative[take]
            counts[label]+=int(take.sum())
    check(start==len(x)==sum(counts.values()),'Bad aligned features')
    return x,y,grid,basis,used,counts


def path(site):
    check(site in SITES,'Bad site')
    return LOCAL/'receiver'/(site+'.npz')


def load(site):
    r=read('receiver')
    check(r['source']==version() and digest(path(site))==r['sites'][site]['weights'],'Model changed')
    with np.load(path(site),allow_pickle=False) as net:
        return dict(net)


def main():
    src=version()
    files=g.p.ready()
    sites={}
    (LOCAL/'receiver').mkdir(exist_ok=False)
    for site in SITES:
        rows=g.p.train(site,files)
        keys=g.learn.h.channels(rows)
        x,labels,grid,basis,used,counts=assemble(rows,keys)
        net=grid|g.learn.fit(x,basis,labels)
        with path(site).open('xb') as out:
            np.savez_compressed(out,**net)
        sites[site]=dict(weights=digest(path(site)),walks=len(rows),used=used,schedules=counts,
                         ticks=len(x),features=x.shape[1],cells=basis.shape[1])
        print(site,len(x),counts,flush=True)
    check(sum(s['ticks'] for s in sites.values())==80896 and sum(s['walks'] for s in sites.values())==311
          and src==version() and files==g.p.ready(),'Coverage or inputs changed')
    save('receiver',dict(sites=sites,epochs=g.learn.EPOCHS,source=src))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
