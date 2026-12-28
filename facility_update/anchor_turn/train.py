"""Only training markers enter this one-parameter angular persistence model."""
from ..motion_fix.train import model,src,course,xy,np
from math import pi,atan2
LIMIT=pi/6

def angle(obs,step):
    z=obs*step.conjugate()
    if z.real<0 or not abs(z):return None
    return max(-LIMIT,min(LIMIT,atan2(z.imag,z.real)))

def pairs(t,raw,y):
    xy0=xy(y,y[0,1:3])
    truth=xy0[:,0]+1j*xy0[:,1]
    ids=t.searchsorted(y[:,0],side='right')
    motion=np.r_[0j,np.cumsum(course(raw))][ids]
    missed=np.r_[0,np.cumsum(~np.isfinite(raw).all(1))][ids]
    out=[]
    for j in range(1,len(y)-1):
        next_dt=y[j+1,0]-y[j,0]
        if not 2<=next_dt<=15 or y[j+1,3]!=y[j,3]:continue
        u,v=truth[j+1]-truth[j],motion[j+1]-motion[j]
        if min(abs(u),abs(v))<2:continue
        b=angle(u,v)
        if b is None:continue
        longest=0.
        a=None
        for i in range(j-1,-1,-1):
            dt=y[j,0]-y[i,0]
            if dt>40 or y[i,3]!=y[j,3] or missed[i]!=missed[j+1]:break
            x,z=truth[j]-truth[i],motion[j]-motion[i]
            if dt<2 or min(abs(x),abs(z))<6 or abs(z)<=longest:continue
            val=angle(x,z)
            if val is not None:a,longest=val,abs(z)
        if a is not None:out.append((a,b))
    return out

def fit(sites):
    sx=sy=0.
    for rows in sites.values():
        if not rows:raise ValueError('Missing training building')
        x,y=np.asarray(rows).T
        sx+=float((x*x).mean())
        sy+=float((x*y).mean())
    return max(0.,min(1.,sy/sx)) if sx>0 else 0.

def train(config):
    sites={k:[] for k in src.TRAIN}
    support={k:0 for k in sites}
    for s,f in src.files(src.TRAIN):
        w=src.view(s,f)
        raw=model.predict(w,*config)
        data=pairs(w['t'],raw,src.label(f))
        support[s]+=int(bool(data))
        sites[s].extend(data)
    summary={}
    for s,rows in sites.items():
        k=fit({key:r for key,r in sites.items() if key!=s})
        x,y=np.asarray(rows).T
        rms=lambda z:round(float(np.sqrt((z*z).mean())*180/pi),4)
        summary[s]=dict(segments=len(rows),walks=support[s],other_slope=k,
                        original_deg=rms(y),held_deg=rms(y-k*x))
    return dict(coefficient=fit(sites),split=src.TRAIN,buildings=summary)
