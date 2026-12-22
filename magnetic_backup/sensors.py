"""Device-frame sensor processing for devices with accelerometer and magnetic field."""
import numpy as np
from scipy.signal import lfilter
from tracking.motion import at
from heldout_sources.ipin2017 import archive,split_members,building_of

def parse(blob):
    # The RSS field is the last field of this edition. Skip both ID columns.
    m=[]
    scans={}
    for line in blob.splitlines():
        if line.startswith(b'MAGN;'):
            fields=line.split(b';')
            try:m.append([float(fields[i]) for i in (1,3,4,5)])
            except (IndexError,ValueError):continue
        elif line.startswith(b'WIFI;'):
            try:
                stamp=float(line[5:line.index(b';',5)])
                rss=float(line.rstrip(b';\r').rsplit(b';',1)[-1])
            except (ValueError,IndexError):continue
            if np.isfinite(stamp) and -120<=rss<0:
                scans.setdefault(stamp,[]).append(rss)
    a=np.asarray(m,float).reshape(-1,4)
    a=a[np.isfinite(a).all(axis=1)]
    h=[]
    for t,r in sorted(scans.items()):
        v=np.asarray(r)
        h.append([t,len(r),*(int((v>=k).sum()) for k in (-85,-75,-65)),*np.percentile(v,[10,50,90,100])])
    return a[np.argsort(a[:,0],kind='stable')],np.asarray(h,float).reshape(-1,9)

def signals():
    with archive() as z:
        files=split_members(z.namelist())
        for part in ('train','validation'):
            for i,name in enumerate(files[part]):
                code=f'{part}-{i:03d}'
                if part=='train' and building_of(code)!='UJIUB':continue
                if part=='validation' and i not in (0,6,7):continue
                yield code,parse(z.read(name))

def unit(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))

def smoothed(x,seconds):
    k=1-np.exp(-.5/seconds)
    fn=lambda v:lfilter([k],[1,k-1],v,axis=0)
    return fn(x)/fn(np.ones_like(x))

def observations(acc,mag,scans,t):
    times=t[:,None]-np.arange(25)[None,:]*.02
    a,good=at(acc,times,.16)
    m,has=at(mag,times,.24)
    # Cross products in device coordinates. Right-handed east/north/up frame.
    up=unit(smoothed(a.mean(1),.40))
    b=m.mean(1)
    east=unit(np.cross(b,up))
    north=np.cross(up,east)
    top=east[:,1]+1j*north[:,1]
    horizontal=np.linalg.norm(np.cross(b,up),axis=1)
    v=(b*up).sum(1)
    norm=np.linalg.norm(b,axis=1)
    ok=(good.mean(1)>.75)&(has.mean(1)>.7)&(norm>5)&(norm<110)&(horizontal>3)
    phase=smoothed(np.where(ok,top,0j),.70)
    direction=np.exp(1j*np.angle(phase))
    confidence=abs(phase)*ok
    amplitude=np.std(np.linalg.norm(a,axis=2),axis=1)
    base=np.c_[norm,horizontal,v,np.sum(np.std(m,axis=1),axis=1),amplitude]
    base[~ok]=0
    features=[base]
    for sec in (2.,7.):
        mean=smoothed(base,sec)
        features.extend([mean,np.sqrt(np.maximum(smoothed(base**2,sec)-mean**2,0))])
    x=np.column_stack(features)
    radio,valid=at(scans,t,5.)
    x2=np.c_[x,radio,valid,smoothed(radio,3.)]
    return direction,confidence,x,x2,ok

def posterior(score,levels,start):
    n=len(levels)
    if n==1:return np.full(len(score),levels[0])
    # Neutral evidence leaves the current choice unchanged.
    transition=np.eye(n)*.96
    for i in range(n):
        for j in (i-1,i+1):transition[i,np.clip(j,0,n-1)]+=.02
    prob=(levels==start).astype(float)
    if prob.sum()!=1:raise ValueError('bad start')
    seq=[]
    for p in score:
        prob=(prob@transition)*(.02+p)**.40
        prob/=prob.sum()
        seq.append(levels[np.argmax(prob)])
    return np.asarray(seq)
