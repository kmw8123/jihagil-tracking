"""Retrospective diagnostics only. Marker labels are not an observation for the controller."""
from collections import Counter,defaultdict
import numpy as np
from .streams import b,HERE,ready,get,jsonfile,dump,signature,code
from signal_match.score import known,seq,undirected


def candidates(w):
    s=w['full']
    x=b.xy(s)
    u=w['full_v'].cumsum()
    t=np.arange(len(x))
    floor=s[:,2]
    start=b.before(floor)
    out={}
    for kind in ('none','sparse','fast'):
        y=b.xy(w[kind])
        stable=(w[kind][:,2]==floor)
        edge=np.maximum(start,np.maximum.accumulate(np.where(~stable,t+1,0)))
        out[kind]=np.where(stable,y,x)
        for dt in (4,10,20):
            j=(t-2*dt).clip(0)
            out[f'{kind}_shape{dt}']=np.where((t>=2*dt)&(j>=edge),x[j]+y-y[j],x)
        agree=(abs(y-x)<=2.)&stable
        recent=np.maximum.accumulate(np.where(agree,t,-1000))
        r=recent.clip(0)
        out[kind+'_coast']=np.where((recent>=edge)&(t-r<=40),x[r]+u-u[r],x)
    for dt in (4,10,20):
        j=(t-2*dt).clip(0)
        out[f'imu{dt}']=np.where((t>=2*dt)&(j>=start),x[j]+u-u[j],x)
    return out


def masks(year,y):
    places,edges,_=known(year)
    keys=seq(y)
    seen=np.array([undirected(k) in edges for k in zip(keys,keys[1:])])
    new=np.array([a not in places or c not in places for a,c in zip(keys,keys[1:])])
    return dict(repeated=seen,new_pair=~seen,known_ends=~seen&~new,new_end=new)


def route_interval(rows):
    hits=defaultdict(Counter)
    for rid,hit in rows:
        hits[rid].update(correct=int(hit.sum()),total=len(hit))
    data=np.array([[w['correct'],w['total']] for w in hits.values()])
    rng=np.random.default_rng(71420)
    a=data[rng.integers(len(data),size=(10000,len(data)))].sum(1)
    limits=np.percentile(100.*a[:,0]/a[:,1],[2.5,97.5])
    return dict(total=len(hits),imperfect=int((data[:,0]<data[:,1]).sum()),interval=np.round(limits,3).tolist())


def main():
    files=ready()
    src={**signature(),**code('audit.py','../signal_match/score.py')}
    reference=jsonfile(HERE.parent/'cross_support/metrics.json')['modes']
    groups=defaultdict(Counter)
    counts=defaultdict(Counter)
    direct=Counter()
    errors=Counter()
    routes=[]
    for job in b.p.pm.jobs():
        w=get(job,files)
        result=candidates(w)
        s=w['full']
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,z=b.p.pm.clock(w,y)
        f=y[1:,3]
        x=b.xy(s)
        good=s[i,2]==f
        hit=(abs(x[i]-z)<=5.)&good
        miss=~hit&good
        for m in b.MODES:
            direct[m]+=int(((abs(b.xy(w[m])[i]-z)<=5.)&(w[m][i,2]==f)).sum())
        routes.append(((job[0],undirected(seq(y))),hit))
        for k,h in dict(all=np.ones_like(good),**masks(job[0],y),**{job[0]:np.ones_like(good)}).items():
            groups[k].update(n=int(h.sum()),pass5=int(hit[h].sum()),xy_only=int(miss[h].sum()))
        ok={k:(abs(p[i]-z)<=5.)&good for k,p in result.items()}
        ok['either_mask']=ok['none']|ok['sparse']
        ok['both_mask']=ok['none']&ok['sparse']
        ok['any_imu']=ok['imu4']|ok['imu10']|ok['imu20']
        ok['some_shape']=np.logical_or.reduce([v for k,v in ok.items() if '_shape' in k and 'fast' not in k])
        for k,alt in ok.items():
            counts[k].update(gain=int((alt&miss).sum()),loss=int((~alt&hit).sum()))
        # Straight-line change between two measured endpoints, not the length of a walking path.
        j=np.r_[0,i[:-1]]
        a=x[i]-x[j]
        c=z-np.r_[b.xy(b.meters(y,w['origin']))[0],z[:-1]]
        valid=miss&(y[:-1,3]==f)&(abs(c)>=1.)&(abs(a)>=1.)
        length=(abs(a)-abs(c))**2
        heading=abs(a-c)**2-length
        inertial=w['full_v'].cumsum()
        errors.update(miss=int(miss.sum()),after_change=int((miss&(y[:-1,3]!=f)).sum()),
            previous_hit=int((miss&np.r_[True,hit[:-1]]).sum()),resolved=int(valid.sum()),
            direction=int((valid&(heading>length)).sum()),length=int((valid&(heading<=length)).sum()),
            imu_from_previous=int((miss&(abs(x[j]+inertial[i]-inertial[j]-z)<=5.)).sum()))
    if any(direct[m]!=reference[m]['scores']['guard']['pass5'] for m in b.MODES):
        raise ValueError('Incomplete paired replay')
    if groups['all']!=dict(n=691,pass5=651,xy_only=33) or files!=ready():
        raise ValueError('Control drift')
    report=dict(source=src,base=direct,counts=counts,groups=groups,errors=errors,routes=route_interval(routes))
    dump(HERE/'audit.json',report)
    print(dict(direct),dict(errors),report['routes'])
    for k,v in counts.items():
        print(k,v['gain'],v['loss'])


if __name__=='__main__':
    main()
