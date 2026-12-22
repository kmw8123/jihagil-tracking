"""Post-hoc sensor transfer. Keep the existing map and scorer, vary query gyro cadence."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
from tracking.motion import at
from track_pool import score,follow
from track_pool.score import ctl,verified,MODES
from motion_consistency.evaluate import summarize
from .inertial import prefix,N,RATE,normalize,rolling
from .collect import OUT,HERE,pm,hashfile,manifest,get,source,target,save,read
from .pattern import spatial,encode
from .train import survey,trained
from . import near,predict,audit


def signature():
    return dict(base=near.signature(),raw=hashfile(HERE/'native.py'))


def frame(ticks,gyro):
    # Insert observation times into the native clock. The latest available gyro
    # is held only up to a measurement boundary. Never interpolate from the future.
    times=gyro[:,0]
    clock=np.union1d(ticks,times[(times>ticks[0])&(times<ticks[-1])])
    w,ok=at(gyro,clock,.08)
    ok&=np.linalg.norm(w,axis=1)<20.
    step=np.zeros_like(w)
    step[1:]=(w[:-1]+w[1:])*.5*np.diff(clock)[:,None]*(ok[1:]&ok[:-1])[:,None]
    index=clock.searchsorted(ticks)
    return prefix(Rotation.from_rotvec(step).as_matrix())[index],ok[index]


def native(t,a,g,b):
    if (np.any(abs(np.diff(t)-.5)>1.e-6) or len(t)==0 or
            any(np.any(np.diff(z[:,0])<0) or not np.isfinite(z).all() for z in (a,g,b))):
        raise ValueError('Invalid sensor clock')
    ticks=(t[:,None]-np.arange(N-1,-1,-1)/RATE).ravel()
    r,vg=frame(ticks,g)
    ac,va=at(a,ticks,.10)
    mag,vm=at(b,ticks,.10)
    m=mag[:,1:4]
    vm&=(np.linalg.norm(m,axis=1)>3.)&(np.linalg.norm(m,axis=1)<300.)
    def block(x,valid):
        v=valid&vg
        y=(r@x[:,:,None])[:,:,0]*v[:,None]
        return y.reshape(-1,N,3).sum(1),v.reshape(-1,N).sum(1)
    s,c=block(ac,va)
    field,n=block(m,vm)
    field/=n.clip(1)[:,None]
    gravity=rolling(s)/rolling(c).clip(1)[:,None]
    magnitude=np.linalg.norm(gravity,axis=1)
    up=normalize(gravity)
    vertical=(field*up).sum(1)
    horizontal=field-vertical[:,None]*up
    length=np.linalg.norm(horizontal,axis=1)
    strength=np.linalg.norm(field,axis=1)
    continuous=vg.reshape(-1,N).all(1)
    valid=((n>=20)&(c>=20)&(magnitude>6.)&(magnitude<14.)&(strength>3.)&
        (strength<250.)&continuous&(rolling((~continuous).astype(int))==0))
    tilt=(up*np.vstack((up[:1],up[:-1]))).sum(1)
    usable=valid&(length>6.)&(tilt>.94)
    return dict(mag=np.stack([strength,vertical,length],axis=1).astype('f4'),
                valid=valid,up=up.astype('f4'),horizontal=normalize(horizontal).astype('f4'),
                usable=usable,span=np.cumsum(~usable))


def acquire(job,d,bank,models):
    t=d['t']
    with np.load(source(job),allow_pickle=False) as a,np.load(target(job),allow_pickle=False) as b:
        inputs=a['ACCE'],a['GYRO'],b['MAGN']
    sensor=native(t,*inputs)
    cut=2*len(t)//3
    short=native(t[:cut],*(x[x[:,0]<=t[cut-1]] for x in inputs))
    for k in sensor:
        np.testing.assert_allclose(sensor[k][:cut],short[k],atol=1.e-6,rtol=0.)
    with np.load(pm.cache(job,'none'),allow_pickle=False) as p:
        if p['radio'].any() or p['take'].any():
            raise ValueError('Radio contamination')
        np.testing.assert_array_equal(t,p['t'])
        x=spatial(p['active'],p['prior'][:,2],sensor)
    return predict.estimate(encode(x),bank,models,'turn')


def main():
    sig=signature()
    meta,models=trained()
    matches=predict.matches()
    controls=ctl.load_control()
    prior=score.predictions()
    data=manifest()
    log=dict(source=sig,weights=matches['weights'],modes={},ticks=0,walks=0)
    rows={m:[] for m in MODES}
    motions={m:{} for m in MODES}
    rank=Counter()
    people=[]
    prev=None
    for j,job in enumerate(pm.jobs()):
        d=get(job,data)
        if job[0]!=prev:
            prev=job[0]
            bank=encode(survey(prev,meta))
        c=dict(native=acquire(job,d,bank,models),
               turn=verified(predict.path(job,'turn'),matches['files']))
        log['ticks']+=len(d['t'])
        log['walks']+=1
        proposals={k:near.peaks(x) for k,x in c.items()}
        outputs={}
        for mode in MODES:
            w=verified(ctl.path(job,mode),controls)
            old=verified(score.file(job,mode,False),prior)
            s=follow.render(w,old,'single')[0]
            w=dict(w,screen=s)
            views=dict(baseline=s)
            for key,x in proposals.items():
                views[key]=near.playback(w,near.proposal(w,x),1,True)[0]
            for key,v in views.items():
                motions[mode].setdefault(key,Counter()).update(ctl.motion(w,v))
            outputs[mode]=views
            if mode=='full':
                orig=w
        for m,views in outputs.items():
            rows[m].append(ctl.score_walk(job,d,views))
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        people.append(audit.details(job,d,orig,y))
        i,q=pm.clock(d,y)
        accepted={}
        for k,x in c.items():
            hit=(x['route'][i]>0)&(x['level'][i,None]==y[1:,3,None])&(abs(x['z'][i]-q[:,None])<=5.)
            accepted[k]=hit[np.arange(len(i)),x['route'][i].argmax(1)]
            rank[k+'_first']+=int(accepted[k].sum())
            rank[k+'_any']+=int(hit.any(1).sum())
        rank['gain']+=int((accepted['native']&~accepted['turn']).sum())
        rank['loss']+=int((~accepted['native']&accepted['turn']).sum())
        if j%15==14:
            print('native',j+1,flush=True)
    log['retrieval']=rank
    print(dict(rank))
    for m in MODES:
        print(m,flush=True)
        out=summarize(rows[m],motions[m])
        log['modes'][m]=dict(out,strata=audit.aggregate(rows[m],people))
    if signature()!=sig or log['ticks']!=56533:
        raise ValueError('Source changed')
    save('native',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
