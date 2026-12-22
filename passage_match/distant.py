"""Reconsider distant aisles only after forward-projected candidate agreement."""
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .join import (jobs,cache,output,output_path,load,MODES,corrected,source,clock,score,returns,
                   HERE,ROOT,verify,checksum,summary,original,prediction)
from motion_display.screen import display

OPTIONS=('pair','fingerprint','both')


def investigate(d,z,q,r):
    x=r['z']
    w=r['w']
    p=q['z']
    weight=q['w']
    ok=np.isfinite(d['prior']).all(1)&~d['take']
    f=d['prior'][:,2]
    velocity=d['active']
    n=len(f)
    i=np.arange(n)
    y=np.zeros(n,complex)
    density=np.zeros(n)
    for start in range(0,n,192):
        a=slice(start,start+192)
        kernel=np.exp(-.5*(abs(x[a,:,None]-x[a,None,:])/3.)**2)
        votes=(kernel*w[a,None,:]).sum(2)
        peak=np.argmax(np.where(w[a]>0,votes,-1.),1)
        u=np.arange(len(peak))
        density[a]=votes[u,peak]
        y[a]=(x[a]*w[a]*kernel[u,peak]).sum(1)/density[a].clip(1.e-7)
    other=(np.exp(-.5*(abs(y[:,None]-p)/3.)**2)*weight).sum(1)
    original=(np.exp(-.5*(abs(z[:,None]-p)/3.)**2)*weight).sum(1)
    match=ok&np.r_[False,ok[:-1]&(f[1:]==f[:-1])&(abs(np.diff(y)-velocity[1:])<=2.5)]
    run=i-np.maximum.accumulate(np.where(~match,i,0))+1
    offset=y-z
    agreed=(other>.55)&(other>original+.2)&(density>.55)&(run>=4)&ok
    lone=(density>.82)&(run>=6)&(original<.40)&ok
    taper=np.maximum(0.,np.minimum(1.,(abs(offset)-3.)/4.))
    choices={}
    for k,ready in zip(OPTIONS,(agreed,lone,agreed|lone)):
        reliability=np.where(ready,.75*taper,0.)
        shift=np.where(ready,offset,0j)*reliability
        shift*=np.minimum(1.,8./abs(shift).clip(.01))
        choices[k]=z+shift
    return choices,y,run,density,other


def one(job):
    prepared={}
    for m in MODES:
        d=load(cache(job,m))
        old=load(output_path(job,m))
        q=load(output(job,m))
        r=load(prediction(job,m,'dense'))
        positions,y,run,density,other=investigate(d,old['target'],q,r)
        paths=dict(prior=original(job,m),steady=old['steady'])
        for k,a in positions.items():
            view=display(d,q,a,policy='momentum')
            paths[k]=corrected(job,d,view) if m=='full' else view
        prepared[m]=d,paths,positions,y,run,density,other,old['target']
    with np.load(source(job),allow_pickle=False) as a:marks=a['POSI']
    result={}
    for m,(d,paths,pos,y,run,density,other,goal) in prepared.items():
        i,true=clock(d,marks)
        s=paths['steady']
        floor=s[i,2]==marks[1:,3]
        hit=floor&(abs(s[i,0]+1j*s[i,1]-true)<=5.)
        exact=floor&(abs(y[i]-true)<=5.)
        fix=floor&(abs(goal[i]-true)<=5.)
        info=Counter(dict(ticks=len(y),success=int(hit.sum()),correct_target=int(fix.sum()),
             correct_fingerprint=int(exact.sum()),lag=int((fix&~hit).sum()),
             fingerprint_recovers=int((exact&~hit).sum()),strong_recovers=int((exact&~hit&(density[i]>.55)).sum()),
             persistent_recovers=int((exact&~hit&(run[i]>=4)).sum()),
             both_recovers=int((exact&~hit&(other[i]>.55)).sum())))
        for k in OPTIONS:
            adjust=abs(pos[k]-goal)>.01
            v=paths[k][i]
            after=(v[:,2]==marks[1:,3])&(abs(v[:,0]+1j*v[:,1]-true)<=5.)
            info.update({k+'_changed':int(adjust.sum()),k+'_markers':int(adjust[i].sum()),
                         k+'_gain':int((after&~hit).sum()),k+'_loss':int((~after&hit).sum())})
        result[m]=score(job,d,paths),info,{k:Counter(returns(p[:,2])) for k,p in paths.items()}
    return result


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/distant.py','passage_match/DISTANT.md',
        'passage_match/join_lock.json','passage_match/joint.json','motion_display/screen.py')}


if __name__=='__main__':
    verify(HERE/'distant_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs()))
    verify(HERE/'distant.json',summary(rows))
