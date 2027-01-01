"""Domestic gait front end. Only received motion packets enter this module."""
import numpy as np
from experiments.domestic_heading.heading import estimate

S=1.e9
LAG=11  # ticks. Revise the current state when delayed pressure packets arrive.
FREQ=np.linspace(1.2,2.8,65)

def view(data, target, cutoff, radius, offset=0.):
    rx=np.maximum.accumulate(data[:,1])
    j=np.searchsorted(rx,cutoff*S,side="right")
    ts=data[:j,0]/S
    l,r=np.searchsorted(ts,[target-radius+offset,target+radius+offset])
    return data[l:r]

def summarize(gr):
    if len(gr)<3:
        return np.zeros(5)
    xyz=gr[:,2:]
    power=np.linalg.norm(xyz,axis=1)
    return np.array([power.std(),np.ptp(power),np.mean(power),
                     np.linalg.norm(xyz.std(0)),np.mean(abs(np.diff(power)))])

def step(acc):
    if len(acc)<35:
        return np.zeros(6)
    # High-resolution step harmonic and periodicity. Independent of sample rate.
    t=(acc[:,0]-acc[0,0])/S
    x=np.linalg.norm(acc[:,2:],axis=1)
    w=np.sqrt(np.maximum(0.,np.hanning(len(x))))
    wave=(x-x.mean())*w
    v=np.fft.rfft(wave,n=2048)
    freq=np.fft.rfftfreq(2048,np.median(np.diff(t)))
    spectrum=abs(v)/max(1,w.sum())*2
    power=np.interp(FREQ,freq,spectrum)
    harmonic=np.interp(2*FREQ,freq,spectrum)
    i=np.argmax(power+.3*harmonic)
    f=FREQ[i]
    amp=power[i]
    certainty=np.clip(amp/max(.1,x.std()),0,1)
    return np.array([f,amp,harmonic[i],certainty,
                     f*np.clip((amp-.12)/.55,0,1),np.linalg.norm(x.std())])

def height(window):
    if len(window)<2:
        return 0.
    t=(window[:,0]-window[0,0])/S
    if t[-1] < .7:
        return 0.
    z=-8434.5*np.log(window[:,2]/window[0,2])
    t-=t.mean()
    return np.clip(t@z/(t@t),-1.,1.)

def features(acc,gyro,baro,t,lag):
    X=[]
    for tick in t:
        center=tick-.25
        deadline=tick+.5*lag
        a=view(acc,center,deadline,1.25)
        b=view(gyro,center,deadline,1.25)
        win=view(acc,center,deadline,2.)
        mini=view(acc,center,deadline,.5)
        # Include recently received samples only. On first pass the pressure
        # stream has a device-dependent delay; no fabricated future slope.
        h=height(view(baro,center,deadline,2.5))
        X.append(np.r_[summarize(a),summarize(mini),summarize(b),
                       step(win),abs(h),h,abs(height(view(baro,center,deadline,1.7)))])
    return np.asarray(X)

def encode(acc,gyro,baro,t,start=2.):
    if not np.array_equal(t,.5*np.arange(len(t))):
        raise ValueError("Expected 2 Hz clock starting at zero")
    return dict(head=estimate(acc,gyro,t,start),now=features(acc,gyro,baro,t,0),
                late=features(acc,gyro,baro,t,LAG),start=start)

def integrate(X,v0,v1):
    """Only the current output changes. Never edit past predictions."""
    a=np.where(np.arange(len(v0))>int(X["start"]*2),.5*X["head"],0j)
    out=np.cumsum(a*v0)
    out[LAG:]+=np.cumsum(a*(v1-v0))[:-LAG]
    return out

def labels(a):
    ids=a["ids"]
    valid=(ids>=0)&(ids==np.roll(ids,1))&(a["t"]>2)
    y=abs(np.diff(a["ref"],prepend=np.nan))*2
    return np.where(valid,y,np.nan)
