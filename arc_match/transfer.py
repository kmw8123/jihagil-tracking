"""Replay rotated, unscaled measured IMU estimates on same-floor station spans."""
from collections import Counter
from math import dist
import numpy as np
from station_candidates import audit
from signal_sequence import prepare as p
from . import check,read,save,stamp,SITES


def donors(w):
    marks=w['mark']
    k=w['t'].searchsorted(marks[:,0],side='right')-1
    check(k[0]==-1 and (np.diff(k)>0).all(),'Training marker order')
    for i,d in enumerate(np.diff(w['z'])):
        if not 5.<=abs(d)<=35. or marks[i,3]!=marks[i+1,3]:
            continue
        v=w['v'][k[i]+1:k[i+1]+1]
        if len(v) and np.isfinite(v).all():
            # Express the measurements in the coordinate system of the marker chord.
            yield abs(d),v*(d.conjugate()/abs(d))


def material():
    src=p.ready()
    samples=[]
    for site in SITES:
        for i,w in enumerate(p.train(site,src)):
            samples.extend((length,steps,(site,i)) for length,steps in donors(w))
    check(p.ready()==src and len(samples)>0,'Reference changed')
    return samples


def run(graph,start,level,v):
    # No endpoint, expected heading, elapsed fraction or target path is an input.
    raw=point=start
    heading=None
    reason=None
    steps=0
    for dz in v:
        if abs(dz)<.05:
            continue
        raw+=dz
        if reason is not None:
            point+=dz
            continue
        result=graph.propose((point.real,point.imag,level),(dz.real,dz.imag),
                             min(12.,1.25*abs(dz)),heading)
        if not result.choices:
            reason=result.status
            point+=dz
            continue
        best=result.choices[0]
        check(best.end[2]==level and best.length<=1.25*abs(dz)+1.e-7,'Invalid map proposal')
        point=complex(*best.end[:2])
        heading=best.heading
        steps+=1
    return raw,point,reason or 'complete',steps


def summary(values):
    r=np.array(values).reshape(-1,2)
    if not len(r):
        return dict(n=0)
    result=dict(n=len(r),median=np.median(r,axis=0).round(3).tolist(),
                p90=np.percentile(r,90,axis=0).round(3).tolist())
    for m in (3,5):
        a,b=(r<=m).T
        result[str(m)]=dict(raw=int(a.sum()),mapped=int(b.sum()),gain=int((~a&b).sum()),
                           loss=int((a&~b).sum()))
    return result


def test_site(graph,samples,rng):
    lengths=np.array([r[0] for r in samples])
    unique=set()
    counts=Counter()
    reasons=Counter()
    errors=[]
    done=[]
    for line in graph.lines:
        a,b=max(zip(line.points,line.points[1:]),key=lambda ab:dist(ab[0][:2],ab[1][:2]))
        for left,right in [(a,b)]+([(b,a)] if line.both else []):
            counts.update(directions=1)
            start,end=complex(*left[:2]),complex(*right[:2])
            length=abs(end-start)
            budget=min(35.,.8*length)
            eligible=np.flatnonzero(lengths<=budget)
            if not len(eligible):
                counts.update(short=1)
                continue
            near=eligible[np.argsort(budget-lengths[eligible],kind='stable')[:10]]
            ix=int(rng.choice(near))
            d,v,_=samples[ix]
            unique.add(ix)
            direction=(end-start)/length
            origin=start+.1*(end-start)
            target=origin+direction*d
            raw,est,status,n=run(graph,origin,line.start,v*direction)
            reasons[status]+=1
            counts.update(ticks=len(v),commands=n,used=int(n>0))
            errors.append((abs(raw-target),abs(est-target)))
            if status=='complete':
                done.append(errors[-1])
    return dict(counts=counts,terminal=reasons,donors=len(unique),walks=len({samples[i][2] for i in unique}),
                repeat=len(errors)-len(unique),all=summary(errors),complete=summary(done)),unique


def main():
    src=stamp('TRANSFER.md transfer.py ../station_candidates/aggregate.json ../station_candidates/local.py '
              '../station_candidates/audit.py ../signal_sequence/prepare.py')
    evidence=read('../station_candidates/aggregate')
    check(evidence['source']==audit.version() and evidence['app']==audit.signature(audit.APP),'App changed')
    samples=material()
    masks=audit.proofs(audit.APP)
    sites={}
    seen=set()
    for site in ('gangnam','ddp'):
        graph,_,_=audit.local_map(audit.APP,site,masks)
        sites[site],used=test_site(graph,samples,np.random.default_rng(71420))
        seen.update(used)
        check(sites[site]['counts']['directions']==evidence['sites'][site]['tests']['directions'],
              'Different directions')
        print(site,sites[site],flush=True)
    check(src==stamp(' '.join(src)) and evidence['app']==audit.signature(audit.APP),'Changed inputs')
    save('transfer',dict(source=src,pool=len(samples),unique=len(seen),
              walks=len({samples[i][2] for i in seen}),sites=sites))


if __name__=='__main__':
    main()
