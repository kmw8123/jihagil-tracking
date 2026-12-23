"""Replay only the five registered IPIN development sites and then open their labels."""
from collections import Counter,defaultdict
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_transfer import combined as c
from uah_trial.verify import check
from . import HERE, METHODS, sources, read, votes

ev=c.ev


def project(site,i,frozen,prepared,keys,bank):
    job=site,'validation',i
    a=c.infer.get(site,i,'research',frozen)
    b=c.infer.get(site,i,'phone',frozen)
    w=c.p.load(job,prepared)
    check('mark' not in w and 'z' not in w and 'POSI' not in w,'Label in replay')
    with np.load(c.p.pm.cache(job,'full'),allow_pickle=False) as f:
        enabled=not bool(f['pressure']) and len(np.unique(bank['floor']))>1
    baseline=c.project(w,a,'research',keys,bank,enabled)
    views,used,age,count=votes.trace(a,b,baseline,w,keys)
    half=len(w['t'])//2
    prefix=c.infer.truncate(w,half)
    small,mask,age0,_=votes.trace(a,b,baseline[:half],prefix,keys)
    for name in METHODS:
        np.testing.assert_array_equal(views[name][:half],small[name])
        np.testing.assert_array_equal(used[name][:half],mask[name])
    np.testing.assert_array_equal(age[:half],age0)
    return a,views,used,age,count


def comparison(records,labels,groups):
    rows={m:np.vstack(records[m]) for m in METHODS}
    prior=rows['original']
    out={}
    masks={k:np.concatenate(v) for k,v in labels.items()}
    for method,current in rows.items():
        tab=ev.tables(current)
        check(np.array_equal(current[:,1],prior[:,1]),'Floor changed')
        subsets={}
        for k,ix in masks.items():
            before,after=ev.success(prior[ix]),ev.success(current[ix])
            subsets[k]=dict(n=int(ix.sum()),prior=int(before.sum()),hit=int(after.sum()),
               gain=int((~before&after).sum()),loss=int((before&~after).sum()),
               near=int(ev.success(current[ix],3.).sum()))
        out[method]=dict(scores=tab,subsets=subsets,
                         paired=ev.paired(prior,current,np.array(groups)))
    return out


def main():
    src=sources()
    ref=read('../route_transfer/combined')
    check(c.version()==ref['source'],'Prior changed')
    frozen=c.infer.frozen()
    prepared=c.p.ready()
    records=defaultdict(list)
    subsets=defaultdict(list)
    stats=defaultdict(Counter)
    ids={}
    groups=[]
    total=Counter()
    for site in c.p.YEARS:
        training=c.p.train(site,prepared)
        keys=c.levels.h.channels(training)
        bank=c.levels.h.join([c.levels.h.marker(w,keys) for w in training])
        for i in range(c.infer.rec.N[site]):
            a,views,used,age,count=project(site,i,frozen,prepared,keys,bank)
            total.update(count)
            total.update(checks=1,ticks=len(age))
            # No reference clock or intermediate positions until all four predictions finish.
            y=ev.truth(site,i)
            for name,view in views.items():
                stats[name].update(ev.motion(views['original'],view))
                stats[name].update(updates=int(used[name].sum()))
                records[name].append(ev.evaluate(a['t'],view,y,a['origin']))
            k=a['t'].searchsorted(y[1:,0],side='right')-1
            check(k.min()>=0,'Unknown time')
            change=np.diff(y[:,3])!=0
            subsets['single'].append(np.full(len(k),not bool(change.any())))
            subsets['multi'].append(np.full(len(k),bool(change.any())))
            subsets['change'].append(change)
            subsets['gap'].append(age[k]>5.)
            subsets['fresh'].append(age[k]<=5.)
            for code in c.p.YEARS:
                subsets[code].append(np.full(len(k),site==code))
            order=ev.points(y)
            groups.extend([ids.setdefault((site,min(order,order[::-1])),len(ids))]*len(k))
        print(site,total['checks'],total['ticks'],flush=True)
    values=comparison(records,subsets,groups)
    check(values['original']['scores']==ref['modes']['research']['scores'],'Different baseline')
    check(total['checks']==63 and len(ids)==25 and len(groups)==691,'Different development scope')
    check(src==sources() and frozen==c.infer.frozen() and prepared==c.p.ready(),'Changed inputs')
    print(total,flush=True)
    for m,v in values.items():
        print(m,v['scores']['pass3'],v['scores']['pass5'],v['paired']['5'],stats[m],flush=True)
    with (HERE/'results.json').open('x',encoding='utf8',newline='\n') as f:
        json.dump(dict(source=src,total=total,routes=len(ids),motion=stats,results=values),
                  f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
