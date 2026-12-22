"""Audit indoor evidence after all displays are frozen. These masks never drive the tracker."""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_axis.map import measured
from . import smooth,motion
from .replay import HERE,OUT,sha,train,rec,base,baseline,tables,evaluate,json
from .motion import b,predict,control


def recent(times,gnss,age):
    ok=np.isfinite(gnss).all(1)&(gnss[:,3]>0.)&(gnss[:,3]<=50.)
    stamp=np.sort(gnss[ok,0])
    if not len(stamp):
        return np.zeros(len(times),bool)
    j=stamp.searchsorted(times,side='right')-1
    return (j>=0)&(times-stamp[j]<=age)


def version():
    return dict(code=sha(HERE/'strata.py'),plan=sha(HERE/'STRATA.md'),
                motion=sha(HERE/'motion.json'),source=motion.version())


def main():
    src=version()
    saved=base.read_cache()
    archive=b.Archive()
    old=predict.ready()
    cache=json.loads((OUT/'outputs.json').read_text('utf8'))
    prior=json.loads((HERE/'motion.json').read_text('utf8'))
    if prior['source']!=src['source'] or cache['source']!=src['source']['mobile']['prior']:
        raise ValueError('Source drift')
    rows,ids,places,walks,groups=defaultdict(list),{},[],[],[]
    masks=defaultdict(list)
    training={y:{p for w in measured(y) for p in base.points(w)} for y in rec.N}
    for job in b.p.pm.jobs():
        year,part,i=job
        if part!='validation':
            raise ValueError('Development only')
        w=archive.raw(job)
        path=OUT/f'{year}-{i}.npz'
        phone=rec.file(year,i)
        if sha(path)!=cache['files'][path.name] or sha(phone)!=saved['files'][phone.name]:
            raise ValueError('Cached trajectory changed')
        with np.load(baseline.path(job),allow_pickle=False) as data:
            vec=data['v']
        with np.load(path,allow_pickle=False) as data:
            r=dict(data)
        frozen={}
        with np.load(phone,allow_pickle=False) as data:
            pressure=bool(data['pressure'])
            for m in ('both','rotation'):
                frozen[m]=data[m]
                frozen[m+'_mag']=smooth.compare(data[m],vec,r)['brake']
        v=w['v'][b.MODES.index('full')]
        landmark=b.evaluation.stream(old,job,'full')
        a,prior_views,_=b.policy.choose(w['full'],v,b.c.load(job,'full',archive.retrieval),b.ds.load(job,'full',archive.weights))
        s=prior_views['strict']
        frozen['radio']=control.choose(s,v,landmark,a)[0]['guard']
        # Only now inspect the recorded checkpoint times and groups.
        with np.load(rec.source(year,i),allow_pickle=False) as data:
            y=data['POSI']
            gps=data['GNSS']
        points=base.points(y)
        code=year,min(points,points[::-1])
        groups.extend([ids.setdefault(code,len(ids))]*(len(y)-1))
        places.extend((year,p) for p in points[1:])
        walks.extend([job]*(len(y)-1))
        times=y[1:,0]
        five=recent(times,gps,5.)
        thirty=recent(times,gps,30.)
        flag=lambda value:np.full(len(times),value)
        low=y[1:,3]<0.
        for k,q in dict(all=flag(True),below_zero=low,other_levels=~low,gnss5=five,gap5=~five,
                gap30=~thirty,below_gap30=low&~thirty,hand_protocol=flag(year in ('2018','2019')),
                no_pressure=flag(not pressure),transition=y[1:,3]!=y[:-1,3],
                new_place=np.array([x not in training[year] for x in points[1:]])).items():
            masks[k].append(q)
        for k,x in frozen.items():
            rows[k].append(evaluate(w['t'],x,y,rec.geo(year)[0]['origin']))
    lookup=dict(both=('both','baseline'),rotation=('rotation','baseline'),
                both_mag=('both','corrected'),rotation_mag=('rotation','corrected'),radio=('full','corrected'))
    summary={}
    for k,q in masks.items():
        select=np.concatenate(q)
        size=lambda a:len({v for v,s in zip(a,select,strict=True) if s})
        group=dict(total=int(select.sum()),walks=size(walks),places=size(places),routes=size(groups),
                   buildings=size([j[0] for j in walks]))
        if group['total']:
            group['scores']={m:tables(np.vstack(a)[select]) for m,a in rows.items()}
            print(k,group['total'],group['routes'],group['buildings'],[v['pass5'] for v in group['scores'].values()])
        summary[k]=group
    for k,(m,g) in lookup.items():
        if summary['all']['scores'][k]!=prior['modes'][m]['scores'][g]:
            raise ValueError('Changed scores')
    if src!=version():
        raise ValueError('Changed sources')
    train.dump(HERE/'strata.json',dict(source=src,groups=summary))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
