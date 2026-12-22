"""Device-orientation-invariant magnetic features and anonymous signal summaries."""
import numpy as np
from tracking.motion import at
from .extract import CHANNELS


def history(x,n):
    z = np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
    j = np.arange(1,len(z))
    return z[j]-z[np.maximum(0,j-n)]


def magnetic(t,acc,m):
    times = t[:,None]-np.arange(9,-1,-1)/20.
    a,va = at(acc,times,.20)
    field,vb = at(m,times,.25)
    b = field[:,:,1:]
    ok = va & vb
    g = (a*ok[:,:,None]).sum(axis=1)
    up = g/np.maximum(1e-6,np.linalg.norm(g,axis=1,keepdims=True))
    norm = np.linalg.norm(b,axis=2)
    vert = (b*up[:,None,:]).sum(2)
    hor = np.sqrt(np.maximum(0.,norm**2-vert**2))
    ok &= (norm>3)&(norm<300)
    ready = (ok.sum(1)>=5)&(np.linalg.norm(g,axis=1)>25)
    x = np.stack([norm,vert,hor],axis=-1).clip(-150.,150.)
    mean = (x*ok[:,:,None]).sum(1)/np.maximum(1,ok.sum(1)[:,None])
    cols = []
    for n in (1,4,16,60):
        count = history(ready[:,None].astype(float),n)
        u = history(mean*ready[:,None],n)/np.maximum(1.,count)
        if n!=1:
            u2 = history(mean**2*ready[:,None],n)/np.maximum(1.,count)
            cols.extend([np.sqrt(np.maximum(0.,u2-u*u)),mean-u])
        if n!=60:cols.append(u)
    return np.where(ready[:,None],np.column_stack(cols),0.),ready


def wifi(t,w,m):
    # Deduplicate by taking a maximum per channel instead of adding power on retries.
    levels = np.array(CHANNELS + [0])
    out = np.zeros((len(t),2*len(levels)+6))
    if not len(w):return out,np.zeros(len(t),bool)
    s,i = np.unique(w[:,0],return_inverse=True)
    i = i.ravel()
    scan = np.zeros((len(s),out.shape[1]))
    ch = np.full(len(i),len(levels)-1,int)
    for j,f in enumerate(levels[:-1]):ch[w[:,2]==f]=j
    # Device clock offset only from the last received magnetometer observation.
    offset,ok = at(m[:,:2],w[:,0],1.)
    delay = offset[:,0]-w[:,1]
    valid_clock = ok & (w[:,1]>0) & (delay>=-.5)
    age = np.where(valid_clock,np.maximum(0.,delay),0.)
    fresh = age<=10.
    attenuation = np.exp(-age/5.)*fresh
    np.maximum.at(scan,(i,ch),np.maximum(0.,w[:,3]+105)*attenuation)
    np.add.at(scan,(i,ch+len(levels)),attenuation)
    for k,th in enumerate((-90,-80,-70,-60,-50)):
        np.add.at(scan[:, -6+k],i,(w[:,3]>=th)*attenuation)
    np.maximum.at(scan[:,-1],i,np.maximum(0.,w[:,3]+110)*attenuation)
    out,ok = at(np.c_[s,scan],t,6.)
    return out,ok & (out[:,-1]>0)


def bluetooth(t,b):
    g = np.zeros((len(t),6))
    if len(b):
        i = t.searchsorted(b[:,0])
        keep = (i<len(t)) & (b[:,0]>t[0]-.5)
        i = i[keep]
        v = b[keep,1]
        for j,th in enumerate((-100,-90,-80,-70,-60)):
            np.add.at(g[:,j],i,v>=th)
        np.maximum.at(g[:,-1],i,v+120)
    return history(g,4)/4.


def build(t,acc,aux):
    if not len(t) or not np.allclose(np.diff(t),.5):raise ValueError('Expected half-second observations')
    mag,ready = magnetic(t,acc,aux['MAGN'])
    w,valid = wifi(t,aux['WIFI'],aux['MAGN'])
    b = bluetooth(t,aux['BLE4'])
    x = np.c_[w,b]
    present = valid | (b[:,-1]>0)
    radio = np.c_[x,history(x,12)/np.maximum(1.,history(present[:,None].astype(float),12))]
    return dict(field=(mag,ready),combined=(np.c_[mag,radio],present|ready))
