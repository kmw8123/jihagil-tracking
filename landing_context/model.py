"""Directed transition context. No end time, route or evaluation marker in inference."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Bank:
    src: np.ndarray
    dst: np.ndarray
    enter: np.ndarray
    leave: np.ndarray
    ticks: np.ndarray
    walk: np.ndarray
    rise: np.ndarray


def make_bank(rows):
    # Each row joins two consecutive TRAINING markers on different levels.
    if not rows:
        return Bank(*(np.empty(0) for _ in range(7)))
    a,b,x,y,t,w,h=map(np.asarray,zip(*rows,strict=True))
    ok=(a!=b)&(t>=8)&(t<=160)&(w>=0)&np.isfinite(a+b+x+y+t+w)
    ok &= ~np.isfinite(h)|(h*(b-a)>0)
    return Bank(a[ok],b[ok],x[ok],y[ok],t[ok].astype(int),w[ok],h[ok])


def match(bank,screen,v,height,source,target):
    """At each tick evaluate only the specified pair. No validation labels."""
    n=len(screen)
    z=screen[:,0]+1j*screen[:,1]
    if (screen.shape!=(n,3) or any(np.shape(x)!=(n,) for x in (v,height,source,target))
            or not np.isfinite(v).all()):
        raise ValueError('Malformed half-second stream')
    anchor=np.zeros(n,complex)
    support=np.zeros(n)
    length=np.cumsum(abs(v))
    floor=screen[:,2]
    for a,b in set(zip(bank.src,bank.dst)):
        which=np.flatnonzero((source==a)&(target==b)&np.isfinite(z))
        if not len(which):continue
        k=(bank.src==a)&(bank.dst==b)
        total=np.zeros(len(which))
        center=np.zeros(len(which),complex)
        best=np.zeros(len(which))
        # Empirical directed enter/leave pairs, with moderate speed variation.
        for rate in (.8,1.,1.2):
            i=which[:,None]
            j=i-np.rint(bank.ticks[k]*rate).astype(int)
            past=j>=0
            j=np.maximum(j,0)
            walk=length[i]-length[j]
            d0=abs(z[j]-bank.enter[k])
            d1=abs(z[i]-bank.leave[k])
            dw=abs(walk-bank.walk[k])/np.maximum(3.,.3*bank.walk[k])
            dz=(height[i]-height[j])-bank.rise[k]
            valid=past&(floor[j]==a)&(d0<9.)&(d1<12.)&(dw<2.)
            valid &= ~np.isfinite(dz)|(abs(dz)<2.5)
            err=(d0/4.)**2+(d1/6.)**2+dw**2+np.where(np.isfinite(dz),(dz/1.5)**2,0.)
            m=np.where(valid,np.exp(-.5*err),0.)
            total+=m.sum(1)
            center+=(m*bank.leave[k]).sum(1)
            best=np.maximum(best,m.max(1))
        anchor[which]=center/np.maximum(total,1.e-12)
        support[which]=best
    return anchor,support


def recent(level):
    """Last observed transition within 12 s."""
    change=np.r_[False,level[1:]!=level[:-1]]
    i=np.arange(len(level))
    prev=np.maximum.accumulate(np.where(change,i,0))
    return np.where((prev>0)&(i-prev<=24),level[np.maximum(0,prev-1)],np.nan)


def adjust(screen,anchors,quality,ref):
    """Ease toward the nearby landing if a crossing has recently been observed."""
    result=screen.copy()
    delta=0j
    for i,(row,a,s) in enumerate(zip(screen,anchors,quality,strict=True)):
        if not np.isfinite(row).all():
            delta=0j
            continue
        pos=row[0]+1j*row[1]
        correction=(a-pos)*min(.6,s) if s>=.12 else 0j
        delta=.65*delta+.35*correction
        move=pos+delta-ref
        ref+=move*min(1.,1.5/max(.001,abs(move)))
        result[i,:2]=ref.real,ref.imag
    return result


def decide(level,valid,best,score,sign,strength,policy):
    """Require radio dominance, IMU direction and measured transition context."""
    if policy not in ('brief','confirm','persist'):
        raise ValueError('Unsupported policy')
    out=level.copy()
    previous=active=None
    since=age=lead=drop=0
    spent=False
    for i,base in enumerate(level):
        if not valid[i] or not np.isfinite(base) or previous!=base:
            previous=base if valid[i] else None
            active=None
            since=age=lead=drop=0
            spent=False
            continue
        since+=1
        alt=best[i]
        margin=score[i,alt]-score[i,int(base)]
        agrees=alt==base+sign[i] and abs(sign[i])==1
        if active is None:
            hit=agrees and margin>=.15 and strength[i]>=.12 and since>=24
            if hit and not spent:
                lead=1 if not lead or alt!=best[i-1] else lead+1
            else:lead=0
            if lead<4:continue
            active=alt
            spent=True
        # End on a sustained contradiction or timeout. Primary update ends
        # support immediately. Never keep a second, chained early transition.
        age+=1
        opposition=score[i,int(base)]-score[i,active]>.2
        drop=drop+1 if opposition else 0
        if (drop>=6 or age>60 or
            (policy=='brief' and age>16) or
            (policy=='confirm' and age>16 and best[i]!=active)):
            active=None
            continue
        out[i]=active
    return out
