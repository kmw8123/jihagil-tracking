"""Frozen unseen_site/static_map.locate with one additional pressure event update."""
import numpy as np
from unseen_site.static_map import wall


def targets(facilities, old, new, pressure):
    """Only consecutive mapped levels and fresh positive pressure observations."""
    if abs(old-new)!=1 or old not in facilities or new not in facilities:
        return []
    if len(pressure)!=2 or not np.all(np.isfinite(pressure)) or min(pressure)<=0:
        return []
    return [v for k,v in facilities[new].items() if k in facilities[old]]


def constrain(wt,pos,zones,gen):
    """A robust soft spatial constraint. Never copy a reference or a target path."""
    n=len(pos)
    anchors=np.asarray(zones,dtype=np.complex128)
    initial=abs(anchors[:,None]-pos)
    broad=np.exp(-.5*np.minimum(initial/10.,6.)**2)@wt
    # Allocate a small proposal mass to co-visible connections, like the radio
    # update. Old particles retain nonzero likelihood, even away from a link.
    m=n//20
    picked=gen.choice(n,m,replace=False)
    centre=gen.choice(anchors,size=m,p=broad/broad.sum())
    pos[picked]=centre+1.5*(gen.normal(size=m)+1j*gen.normal(size=m))
    wt[picked]=.12*wt.sum()/m
    distance=np.min(abs(anchors[:,None]-pos),axis=0)
    wt*=.01+.99*np.exp(-.5*(distance/2.5)**2)


def locate(w,raw,d,obs,facilities,seed=9147,n=768):
    """Bootstrap filter. No marker coordinates other than the start, no future observations."""
    rng=np.random.default_rng(seed)
    proposal=np.random.default_rng(seed+1)
    triggered=np.zeros(len(raw),dtype=bool)
    ph=w['phase'];gyro=bool(w['hasgyro'])
    turns=w['turn'];start=w['start']
    pos=.24*(rng.normal(size=n)+1j*rng.normal(size=n))
    offset=rng.normal(0,.55,n)
    stride=rng.normal(1,.13,n)
    wt=np.full(n,1/n)
    result=np.full_like(raw,np.nan)
    prev=0j;last=0j;last_az=None;az=None
    level=start[3]
    for i,row in enumerate(raw):
        if not np.isfinite(row).all():continue
        previous=level
        fl=row[2]
        if fl in d[0]:level=fl
        rot=d[1][min(d[1],key=lambda k:abs(k-level))][1]
        z=complex(*row[:2]);speed=min(1.5,abs(z-prev));prev=z
        if abs(ph[i])>.05:
            az=np.angle(ph[i])+w['phi'][i]-.5*turns[i]
        if az is None:continue
        if last_az is None:last_az=az
        turn=.5*(turns[i]+(turns[i-1] if i else 0))
        if gyro:
            offset+=turn+last_az-az
            offset=np.angle(np.exp(1j*offset))*.978+rng.normal(0,.054,n)
        else:
            offset=.91*offset+rng.normal(0,.12,n)
        last_az=az
        stride=np.clip(.99*stride+.01+rng.normal(0,.014,n),.55,1.45)
        ang=az+offset
        # A weak, reversible corridor-axis prior in the plan coordinate frame.
        error=np.angle(np.exp(8j*(ang+np.angle(rot))))/8
        ang=ang-.52*error
        step=speed*stride*np.exp(1j*ang)
        proposed=pos+step
        if speed>.03:
            clearance=np.minimum(wall(d,pos+.5*step,level),wall(d,proposed,level))
            bad=np.maximum(0,.36-clearance)
            wt*=np.exp(-6*bad-.025*(offset/.55)**2)
        pos=proposed
        obs_i=obs[i]
        if obs_i is not None:
            centre,floor,sigma=obs_i
            if level==floor:
                # New global hypotheses can re-enter after an accumulated drift.
                m=n//20
                ids=rng.choice(n,m,replace=False)
                pos[ids]=centre+sigma*.6*(rng.normal(size=m)+1j*rng.normal(size=m))
                wt[ids]=.12*wt.sum()/m
                gap=abs(pos-centre)/sigma
                wt*=np.exp(-.32*np.minimum(gap,6)**2)
        if fl==level and level!=previous:
            zones=targets(facilities, previous, level, w["p"][i:i+2])
            if len(zones):
                constrain(wt,pos,zones,proposal)
                triggered[i]=True
        wt/=wt.sum()
        best=pos[np.argmax(wt)]
        center=wt@pos
        if np.abs(center-best)>4:
            # Approximate local posterior mass at a fixed number of quantiles.
            anchors=pos[np.searchsorted(wt.cumsum(),(np.arange(12)+.5)/12)]
            dist=abs(anchors[:,None]-pos)
            local=np.exp(-.5*(dist/2.5)**2)*wt
            roww=local[np.argmax(local.sum(1))]
            center=roww@pos/roww.sum()
        dif=center-last
        last+=dif*min(1.,1.5/max(abs(dif),1.e-10))
        result[i]=(last.real,last.imag,level)
        if wt@wt>2./n:
            ids=np.searchsorted(wt.cumsum(),(np.arange(n)+rng.random())/n)
            pos=pos[ids]+.045*(rng.normal(size=n)+1j*rng.normal(size=n))
            offset=offset[ids];stride=stride[ids];wt.fill(1./n)
    return result,triggered
