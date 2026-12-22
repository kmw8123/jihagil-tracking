"""Paired screen comparisons under three explicit clock assumptions."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from niloc_source.walk import _read, training_labels
from niloc_motion import run, write
from . import HERE, CLOCKS, METHODS, SITES, stamps, read, scans, train, radio, fusion, split


def source():
    return train.source() | stamps('evaluate.py fusion.py fit.json ../route_transfer/online.py')


def starting_point(site,k):
    with _read(site,k) as f:
        xy=f['computed/aligned_pos'][0]
    return complex(*xy)


def infer(models,site,k,data):
    model,maps,net=models
    origin=starting_point(site,k)
    step=train.motion(model,data)
    obs=scans.load(site,k)
    z,q=radio.predict(maps[site],net,obs)
    result={}
    for m in CLOCKS:
        seen=list(scans.delivered(obs,m,len(step)))
        events={t:(obs[j].tick,z[j],q[j]) for t,j in seen if t-obs[j].tick<=20. and q[j].max()>0.}
        age=[]
        last=-np.inf
        for j in range(1,len(step)+1):
            if j in events:
                last=events[j][0]
            age.append(j-last)
        views={name:fusion.predict(origin,step,events,name) for name in METHODS}
        # Recompute truncated prefixes from time-censored inputs only.
        n=len(step)//2
        size=sum(r.tick<=n for r in obs)
        a,b=radio.predict(maps[site],net,obs[:size])
        prefix={t:(obs[j].tick,a[j],b[j]) for t,j in scans.delivered(obs[:size],m,n)
                if t-obs[j].tick<=20. and b[j].max()>0.}
        if set(prefix)!={t for t in events if t<=n}:
            raise ValueError('Future scan influenced receipt')
        for name,actual in views.items():
            np.testing.assert_allclose(fusion.predict(origin,step[:n],prefix,name),
                                       actual[:n],rtol=0.,atol=1.e-7)
        result[m]=(views,np.array(age),len(events))
    return origin,result


def summary(d,ref):
    if not np.isfinite(d).all() or not np.isfinite(ref).all():
        raise ValueError('No skipping unresolved seconds')
    counts=dict(n=len(d),median_m=round(float(np.median(d)),4),
                p90_m=round(float(np.quantile(d,.9)),4))
    for r in (3,5):
        old,new=ref<=r,d<=r
        counts[str(r)]=dict(pass_count=int(new.sum()),percent=round(float(new.mean()*100),3),
                            gain=int((new&~old).sum()),loss=int((old&~new).sum()))
    return counts


def grade(all_runs,clock):
    errors=[]
    for (site,k),(origin,item) in all_runs.items():
        r=training_labels(site,k)
        truth=r[:,1]+1j*r[:,2]
        views,age,count=item[clock]
        if origin!=truth[0] or len(truth)!=len(age)+1 or abs(r[1:,0]-np.arange(1,len(truth))).max()>.0001:
            raise ValueError('Clock mismatch')
        errors.append((site,np.array([abs(views[k]-truth[1:]) for k in METHODS]),age,count))
    table={}
    for key in ('all',*SITES,'active_walks','silent_walks'):
        group=[(d,age,count) for site,d,age,count in errors if
               key==site or key=='all' or (key=='active_walks' and count) or
               (key=='silent_walks' and not count)]
        if not group:
            continue
        d=np.concatenate([v for v,_,_ in group],axis=1)
        age=np.concatenate([v for _,v,_ in group])
        table[key]=dict(records=len(group),seconds=len(age),scans=sum(n for _,_,n in group),
              without_first=int(np.isinf(age).sum()),over15=int((age>15.).sum()),
              scores={name:summary(d[j],d[0]) for j,name in enumerate(METHODS)})
    return table


def choose(table):
    def rank(k):
        scores=[table[m]['all']['scores'][k] for m in CLOCKS]
        return (sum(r['5']['pass_count'] for r in scores),sum(r['3']['pass_count'] for r in scores),
                -sum(r['p90_m'] for r in scores))
    return max(METHODS,key=rank)


def main(part):
    if part not in ('selection','internal'):
        raise ValueError('Bad partition')
    src=source()
    models=train.load()
    if part=='internal':
        dev=read('selection')
        if dev['source']!=src or choose(dev['clocks'])!=dev['method']:
            raise ValueError('Changed decision')
        src.update(stamps('selection.json'))
    expected={(s,k) for s,k,_ in split.groups()[part]}
    runs={(s,k):infer(models,s,k,a) for s,k,a in run.read(part)}
    if set(runs)!=expected:
        raise ValueError('Changed split')
    tables={m:grade(runs,m) for m in CLOCKS}
    selected=choose(tables) if part=='selection' else dev['method']
    for m,table in tables.items():
        print(part,m,selected,[(k,s['5']['percent'],s['3']['percent']) for k,s
              in table['all']['scores'].items()],flush=True)
    if src!=stamps(' '.join(src)):
        raise ValueError('Changed during scoring')
    write(HERE/(part+'.json'),dict(source=src,clocks=tables,method=selected,prefix=len(runs)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
