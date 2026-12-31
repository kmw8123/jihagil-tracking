"""Refit the two Stage 12 map heads with the original building rotation and clock."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import json
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
from map_core import FOLDS, design, infer, heads, blend, forest, load_weights
from train_map import train, label
from .simulate import seed, complex2, donors, warp, sensors, stream, footsteps
from .stations import walks, stations


def points(z):
    return np.c_[z.real,z.imag]


def tempo(r,rep):
    # All route, floor and facility information stays in the signal generator.
    rng=np.random.default_rng(seed('variable10',r['id'],rep))
    z=complex2(r['xy']);n=len(z);j=np.arange(n)
    f=r['floor'];paid=r['paid']
    dz=abs(np.diff(z,prepend=z[0]))
    flat=(dz>.10)&(dz<.8)&np.isfinite(f)&(f==np.roll(f,1))&(paid==np.roll(paid,1))
    for t,*_ in r['events']:flat[max(0,t-7):t+8]=False
    runs=np.flatnonzero(np.diff(np.r_[False,flat,False].astype(int))).reshape(-1,2)
    clock=[];pos=0;deviated=False
    typical=rng.uniform(.68,1.70)
    for l,h in runs:
        if h-l<10:continue
        clock.extend(range(pos,l))
        pos=h
        rate=typical*rng.uniform(.65,1.45)
        factor=np.clip(rate/np.median(2.*dz[l:h]),.44,min(3.8,1.31/dz[l:h].max()))
        steps=int(np.ceil((h-l)/factor))
        grid=np.linspace(l-1,h-1,steps+1)[1:]
        if not deviated and steps>22:
            mid=steps//2
            clock.extend(grid[:mid]);clock.extend([grid[mid-1]]*int(rng.integers(5,18)))
            back=min(10,mid-1)
            clock.extend(grid[mid-back-1:mid-1][::-1]);clock.extend(grid[mid-back:mid])
            clock.extend(grid[mid:]);deviated=True
        else:clock.extend(grid)
    clock=np.asarray(clock+list(range(pos,n)))
    xy=np.interp(clock,j,z)
    assert max(abs(np.diff(xy)))<=1.5101
    ev=r['events'].copy()
    for row in ev:row[0]=np.flatnonzero(clock==row[0])[0]
    return dict(id=r['id']+'-v10-'+str(rep),xy=points(xy),floor=f[clock.astype(int)],
        t=np.arange(len(clock))*.5,height=np.interp(clock,j,r['height']),
        pressure=np.interp(clock,j,r['pressure']),paid=paid[clock.astype(int)],events=ev)


def generate(site, role, variant='ordinary'):
    if role not in ('train','valid'):
        raise ValueError('Training never reads the test split')
    bank=donors(role)
    routes=list(walks(site))
    def packet(r,k,style='mixed',scaled=False):
        raw,_,_=sensors(r,bank,k)
        o=stream(r['t'],complex2(r['xy']),r['id'],k,style)
        if scaled:
            scale=np.random.default_rng(seed('scale',k)).uniform(.60,1.4)
            x=np.diff(raw,prepend=raw[0])*scale
            x*=np.minimum(1.,1.5/np.maximum(abs(x),1.e-8))
            raw=raw[0]+np.cumsum(x)
        return raw,o,r,k
    if variant=='ordinary':
        runs=range(40,48 if site=='gangnam' else 42) if role=='train' else range(50,54 if site=='gangnam' else 51)
        for r in routes:
            for k in runs:
                yield packet(warp(r)[0] if k%2 else r,k)
    elif variant=='tempo' and role=='train':
        for j in range(204):
            k=42800+j
            yield packet(tempo(routes[j%len(routes)],k),k,('mixed','bounded','mixed','bias','freeze','mixed')[j%6])
    elif variant=='scale':
        training=role=='train'
        for j in range(310 if training else max(54,len(routes))):
            k=(180000 if training else 200000)+j
            yield packet(tempo(routes[j%len(routes)],k),k,('bounded','mixed')[seed('variant',k)%2],training)
    else:
        raise ValueError(variant)


def records(stream,rng=None):
    for raw,_,r,k in stream:
        s=footsteps(r,k)
        x,v,c,support=design(raw,s)
        xy=np.asarray(r['xy'],float)
        y=2*np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
        j=np.arange(len(y))
        if rng is None:
            yield x,v,c,support,y,j
        else:
            start=np.maximum(j-10,0)
            cum=np.cumsum(y);cnt=np.nancumsum(s)
            cnt=cnt-cnt[start]
            length=.5*(cum-cum[start])/np.maximum(cnt,1)
            mask=(cnt>=4)&(support>.4)&(length>=.15)&(length<=1.35)
            t=rng.choice(j[1:],size=min(105,len(j)-1),replace=False)
            yield x[t],np.clip(np.rint(10*y[t]),0,30).astype(int),length[t].astype('f'),mask[t]

def pile(stream,rng=None):
    return tuple(map(np.concatenate,zip(*records(stream,rng))))

def score(s,y,j):
    e=np.where(j==0,0.,s-y)
    d=np.cumsum(e)
    vals=[float(np.abs(e).mean())]
    for w in (10,30,60):
        vals.append(float(np.abs((d[w:]-d[:-w])[j[w:]>=w]).mean()/w))
    return float(np.dot(vals,[.15,.2,.30,.35]))

def fit(fold):
    tr,va,ev=fold
    assert len(set(fold))==3
    rng=np.random.default_rng(12003)
    trains=[pile(src,rng) for src in (generate(tr,'train'),generate(tr,'train','tempo'),generate(tr,'train','scale'))]
    x,y,l,mask=map(np.concatenate,zip(*trains))
    val=[pile(src) for src in (generate(va,'valid'),generate(va,'valid','scale'))]
    base=[score(v,y0,j) for _,v,_,_,y0,j in val]
    print(tr,va,len(x),base,flush=True)
    model=dict(center=x.mean(0,dtype=float).astype('f'),scale=np.maximum(x.std(0,dtype=float),.03).astype('f'))
    for name,h,w in [('A',x.shape[1],48),('B',48,24),('C',24,32)]:
        model[name]=rng.normal(0,(2./h)**.5,(h,w)).astype('f')
        model[name.lower()]=np.zeros(w,'f')
    model['c'][-1]=.65
    m={};u={};t=0;choices=[]
    best=np.inf
    for ep in range(1,17):
        ix=rng.permutation(len(x))
        for offset in range(0,len(ix),512):
            i=ix[offset:offset+512]
            p,w,(a,h,h2)=infer(x[i],model)
            p[np.arange(len(i)),y[i]]-=1
            g=np.column_stack([p,4*np.clip(w-l[i],-.3,.3)*mask[i]])/len(i)
            t+=1
            for key,z in [('C',h2),('B',h),('A',a)]:
                prev=(g@model[key].T)*(z>0) if key!='A' else None
                for k,grad in [(key,z.T@g),(key.lower(),g.sum(0))]:
                    m[k]=.9*m.get(k,0)+.1*grad
                    u[k]=.999*u.get(k,0)+.001*grad**2
                    model[k]-=.0025*(m[k]/(1-.9**t))/(np.sqrt(u[k]/(1-.999**t))+1.e-7)
                g=prev
        if ep not in (5,10,16):continue
        pred=[heads(v[0],model) for v in val]
        for imu in [0.,.15,.30]:
            for step in [0.,.15,.30]:
                scores=[score(blend(v,c,s,h,imu,step)['speed'],y0,j) for (_,v,c,s,y0,j),h in zip(val,pred)]
                row=dict(ep=ep,imu=imu,step=step,scores=scores,mean=float(np.mean(scores)))
                choices.append(row)
                if row['mean']<best:
                    weights={k:v.copy() for k,v in model.items()}
                    choice=row;best=row['mean']
    return weights,choice,len(x)


def intake_rows(site,role):
    samples=[]
    for raw,o,r,k in itertools.chain(generate(site,role),generate(site,role,'scale')):
        ix=o['index']
        pair=label(raw,o,ix,complex2(r['xy'])[ix])
        if pair is not None:
            samples.append(pair)
    return tuple(map(np.concatenate,zip(*samples)))


def one(task):
    ev,output=task
    recipe=FOLDS[ev]
    tr,va=recipe["train"],recipe["valid"]
    output=output/ev
    output.mkdir()
    net,choice,n=fit((tr,va,ev))
    np.savez_compressed(output/'gait.npz',**net)
    x,y=intake_rows(tr,'train')
    train(x,y,output/'intake.npz')
    with np.load(output/'intake.npz',allow_pickle=False) as src: trees=dict(src)
    vx,vy=intake_rows(va,'valid')
    gains=forest(trees,vx)
    threshold=max([-.2,-.1,-.05,0.,.05,.10],key=lambda t:vy[gains>=t].sum())
    # Gain and decay were calibrated in the earlier graph experiment. Keep them frozen.
    cfg=dict(train=tr,valid=va,held_out=ev,imu=choice['imu'],step=choice['step'],
             gait=recipe['gait'],threshold=threshold,epoch=choice['ep'])
    (output/'choices.json').write_text(json.dumps(cfg,indent=2),encoding='utf8')
    old_g,old_t,_=load_weights(ev)
    def delta(a,b):
        if a.keys()!=b.keys() or any(a[k].shape!=b[k].shape for k in a):return None
        return max(float(np.abs(a[k]-b[k]).max()) for k in a)
    return dict(**cfg,gait_rows=n,intake_rows=len(x),val_intake_rows=len(vx),
                gait_max_diff=delta(net,old_g),tree_max_diff=delta(trees,old_t))


def refit(out,sites=stations,jobs=1):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    tasks=[(s,out) for s in sites]
    with ProcessPoolExecutor(min(jobs,len(tasks))) as pool:
        result=list(pool.map(one,tasks))
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(result,flush=True)
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--jobs',type=int,default=1,choices=(1,2,3))
    cli.add_argument('--site',choices=stations)
    a=cli.parse_args()
    refit(a.out,[a.site] if a.site else stations,a.jobs)
