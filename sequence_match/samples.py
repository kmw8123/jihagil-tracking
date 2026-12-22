"""Training tracks and causal query packets. Survey interpolation never forms scoring labels."""
import numpy as np
from signal_sequence import history as h


def anchors(w):
    z=w['z']
    y=w['mark']
    t=w['t']
    k=t.searchsorted(y[:,0],side='right')-1
    if (k[0]!=-1 or np.any(np.diff(k)<=0) or np.any(y[1:,0]-t[k[1:]]>.501)
            or len(k)!=len(z) or not np.isfinite(z).all()):
        raise ValueError('Unknown anchor clock')
    track=np.cumsum(w['v'])
    ds=np.cumsum(abs(w['v']))
    a=np.r_[0j,track][k+1]
    b=np.r_[0.,ds][k+1]
    ok=np.zeros(len(t),bool)
    f=np.full(len(t),np.nan)
    p=np.zeros(len(t),complex)
    quality=np.zeros(len(t))
    for j in range(1,len(k)):
        last=k[j]
        first=k[j-1]
        sl=slice(first+1,last+1)
        gap=z[j]-z[j-1]-(a[j]-a[j-1])
        length=b[j]-b[j-1]
        stable=np.all(w['f'][sl]==y[j,3])
        plausible=abs(gap)<=max(4.,.7*length) and (length>1.e-6 or abs(z[j]-z[j-1])<.1)
        if y[j,3]==y[j-1,3] and stable and plausible:
            rate=(ds[sl]-b[j-1])/length if length>1.e-6 else np.arange(1,last-first+1)/(last-first)
            p[sl]=z[j-1]+(track[sl]-a[j-1])+rate*gap
            quality[sl]=np.minimum(rate,1.-rate)*abs(gap)
            f[sl]=y[j,3]
            ok[sl]=True
        p[last]=z[j]
        f[last]=y[j,3]
        quality[last]=0.
        ok[last]=True
    return dict(z=p,floor=f,error=quality,ok=ok)


def raw(w,keys,mode):
    t=w['t']
    if not len(t) or not np.allclose(np.diff(t),.5,rtol=0,atol=1.e-6) or not np.isfinite(t).all():
        raise ValueError('Irregular sample clock')
    active=(w['age']<=5.)&(w['db']>-101.)&(w['time']>t[0]-.5)&(w['time']<=t[-1])
    if mode=='sparse':
        active&=w['selected']&(w['kind']==0)
    elif mode=='none':
        active[:]=False
    elif mode!='full':
        raise ValueError('Unknown mask')
    out=[]
    for k,ids in enumerate(keys):
        a=np.zeros((len(t),max(1,len(ids))),dtype=np.float32)
        take=active&(w['kind']==k)
        if len(ids) and take.any():
            row=t.searchsorted(w['time'][take])
            x=w['source'][take]
            order=np.argsort(ids)
            j=order[np.searchsorted(ids[order],x).clip(max=len(ids)-1)]
            use=ids[j]==x
            val=np.maximum(0.,w['db'][take]+101.)**1.65*np.exp(-w['age'][take]/6.)
            np.maximum.at(a,(row[use],j[use]),val[use])
        out.append(a)
    return out


def sequence(w,v,f,keys,mode,survey=False):
    n=len(v)
    if n!=len(w['t']) or len(f)!=n or not np.isfinite(v).all():
        raise ValueError('Bad motion')
    i=np.arange(n)
    new=np.r_[True,~np.isfinite(f[1:])|(f[1:]!=f[:-1])]
    start=np.maximum.accumulate(np.where(new,i,0))
    ticks=i[::2]
    prev=np.maximum(ticks-1,start[ticks])
    mag=w['mag'].astype('f4')
    ok=w['valid']&np.isfinite(mag).all(1)
    mag=np.where(ok[:,None],mag,0.)
    count=ok[ticks].astype(int)+ok[prev]
    vec=(mag[ticks]+mag[prev])/count.clip(1)[:,None]
    u=np.r_[0j,np.cumsum(v)]
    disp=u[ticks+1]-u[np.maximum(start[ticks],ticks-3)]
    speed=u[ticks+1]-u[prev]
    heading=disp/np.maximum(.60,abs(disp))
    out=dict(tick=ticks,level=f[ticks],mag=vec.astype('f4'),ok=count>0,
        speed=abs(speed).astype('f4'),heading=np.c_[heading.real,heading.imag].astype('f4'),
        reset=start[ticks]>ticks-2)
    for key,a in zip(('wifi','ble'),raw(w,keys,mode),strict=True):
        if survey:
            # Offline survey is fixed. Permit a two-second scan offset within the same floor run.
            peak=a.copy()
            for lag in range(1,min(n,5)):
                legal=(start[lag:]==start[:-lag])[:,None]
                np.maximum(peak[lag:],a[:-lag]*legal,out=peak[lag:])
                np.maximum(peak[:-lag],a[lag:]*legal,out=peak[:-lag])
            x=peak[ticks]
        else:
            # Each callback belongs to exactly one 1 s bin. No future callback can enter.
            x=np.maximum(a[ticks],a[prev])
        out[key]=h.unit(x)
    return out


def reverse_motion(v,f,t):
    # Arrival in the opposite direction uses displacement on the original outgoing side.
    end=np.minimum.accumulate(np.where(np.r_[f[1:]!=f[:-1],True],np.arange(len(f)),len(f))[::-1])[::-1]
    u=np.cumsum(v)
    disp=u[t]-u[np.minimum(end[t],t+4)]
    angle=disp/np.maximum(abs(disp),.60)
    speed=abs(u[t]-u[np.minimum(end[t],t+2)])
    return dict(back=np.c_[angle.real,angle.imag].astype('f4'),back_speed=speed.astype('f4'))


def survey(w,keys,index):
    ref=anchors(w)
    bank=sequence(w,w['v'],ref['floor'],keys,'full',True)
    t=bank['tick']
    bank.update(reverse_motion(w['v'],ref['floor'],t))
    keep=ref['ok'][t]
    return h.pick(dict(bank,z=ref['z'][t],err=ref['error'][t].astype('f4'),walk=np.full(len(t),index)),keep)
