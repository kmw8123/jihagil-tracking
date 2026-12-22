"""Distance-based field profiles. Only the survey atlas may use a reverse index."""
from dataclasses import dataclass
import numpy as np

LAGS = np.arange(11,dtype=float)
EPS = 1.e-6


@dataclass
class Trail:
    tick: np.ndarray
    mag: np.ndarray
    line: np.ndarray
    q: np.ndarray

    def select(self,mask):
        return Trail(*(getattr(self,k)[mask] for k in ('tick','mag','line','q')))


def unit(x):
    return x/np.maximum(abs(x),EPS)


def windows(distance):
    """Bracket trailing metre marks without looking beyond the current tick."""
    n = len(distance)
    target = distance[:,None]-LAGS
    right = np.minimum(distance.searchsorted(target),np.arange(n)[:,None])
    right[:,0] = np.arange(n)
    left = (right-1).clip(0)
    left[:,0] = right[:,0]
    w = (target-distance[left])/(distance[right]-distance[left]).clip(EPS)
    ok = (target[:,-1]>=distance[0]) & (np.arange(n)-left[:,-1]<=76)
    return left,right,np.clip(w,0.,1.),ok


def interpolate(x,a,b,w):
    if x.ndim==2:
        w = w[:,:,None]
    return (1.-w)*x[a]+w*x[b]


def profile(field,relative,heading,quality,*,atlas=None,reverse=False):
    # Keep the indexing path independent of a query's estimated map position.
    n = len(field)
    if (field.shape!=(n,6) or not n or any(np.shape(x)!=(n,) or not np.isfinite(x).all()
                          for x in (relative,heading,quality)) or (reverse and atlas is None)):
        raise ValueError('Expected a sensor stream in time order')
    tick = np.arange(n)
    dist = np.cumsum(abs(relative))
    path = np.cumsum(relative)
    if atlas is None:
        # A shared survey-only calibration would leak into inner-fold
        # examples. Use relative turns and a weak raw bearing instead.
        phase = unit(heading)*unit(relative).conj()
        c = np.cumsum(phase*(.1+quality))
        raw = c-np.r_[np.zeros(min(n,18)),c[:-18]]
        rotation = unit(raw)
        q = np.clip(abs(raw)/10.,0.,1.)
    else:
        z,floor,q = atlas
        if reverse:
            dist = dist[-1]-dist[::-1]
            field,path,z,floor,q,tick = (x[::-1] for x in (field,path,z,floor,q,tick))
    a,b,w,ok = windows(dist)
    mag = interpolate(field[:,:3],a,b,w)
    line = path[:,None]-interpolate(path,a,b,w)
    ok &= np.isfinite(mag).all(axis=(1,2))
    if atlas is not None:
        # Align the relative curve to the surveyed coordinates. Require
        # continuous same-floor support over the complete history.
        jump = (q<=0.) | (np.r_[False,np.diff(floor)!=0])
        bad = np.cumsum(jump)
        ok &= (q>0.) & (bad==bad[a[:,-1]]) & (q[a[:,-1]]>0.)
        actual = z[:,None]-interpolate(z,a,b,w)
        cross = (actual*line.conj()).sum(1)
        rotation = unit(np.where(np.isfinite(cross),cross,0j))
        ok &= np.isfinite(rotation)&(abs(rotation)>.5)
    line = line*rotation[:,None]
    ok &= np.isfinite(line).all(1)&(abs(line[:,-1])>1.)
    return Trail(tick[ok],mag[ok].astype('f4'),line[ok].astype('c8'),q[ok].astype('f4'))


def compact(x,geometry=True):
    # A common bias is downweighted in coarse retrieval.
    m = x.mag[:,:,:2]
    centred = m-m.mean(1,keepdims=True)
    flat = np.arcsinh(centred/6.).reshape(len(m),22)
    if not geometry:
        return flat
    h = x.line[:,2::2]
    return np.column_stack((flat, np.arcsinh(m.mean(1)/[50.,12.]),
                            h.real/5.,h.imag/5.)).astype('f4')


def nearest(a,b,n):
    if not len(b):
        return np.empty((len(a),0),int)
    # Fast coarse match in chunks. No statistics from future query rows.
    a,b = np.asarray(a,float),np.asarray(b,float)
    distance = np.round((b*b).sum(1)-2.*(a @ b.T),8)
    n = min(n,len(b))
    return np.argpartition(distance,n-1,axis=1)[:,:n]


def features(x,y,i,j):
    """Pair descriptors. No date, device, absolute XY or route indices."""
    a,b = x.mag[i],y.mag[j]
    delta = abs(a-b)
    f = [delta.mean(1), delta[:,0],delta.std(1),np.abs((a-b).mean(1))]
    for p,q in ((a,b),(np.diff(a,axis=1),np.diff(b,axis=1))):
        p = p-p.mean(1,keepdims=True)
        q = q-q.mean(1,keepdims=True)
        rms = ((p-q)**2).mean(1)**.5
        left,right = (p*p).mean(1)**.5,(q*q).mean(1)**.5
        f.extend([rms,left,right,(p*q).mean(1)/(2.+left*right),
                  abs(p-q)[:,:4].mean(1),rms/(2.+left+right)])
    u,v = x.line[i],y.line[j]
    diff = abs(u-v)
    heading = unit(u[:,2:])*unit(v[:,2:]).conj()
    angle = abs(np.angle(heading))
    bend = abs(np.angle(heading*unit(heading.sum(1))[:,None].conj()))
    direction = np.column_stack((diff.mean(1),diff[:,4],diff[:,-1],angle.mean(1),
                            angle.std(1),bend.mean(1),abs(u[:,-1]),abs(v[:,-1]),
                            abs(abs(u)-abs(v)).mean(1),x.q[i],y.q[j]))
    return np.round(np.column_stack(f+[direction]),4).astype('f4')


def batches(x,y,geometry_only=False):
    if not len(y.tick):
        return
    if geometry_only:
        def geom(x):
            return np.column_stack((x.line.real,x.line.imag))
        key0 = geom(y)
    else:
        keys = [compact(y,k) for k in [True,False]]
    for s in range(0,len(x.tick),96):
        sub = x.select(slice(s,s+96))
        if geometry_only:
            ids = nearest(geom(sub),key0,48)
        else:
            ids = np.column_stack([nearest(compact(sub,k),key,24)
                                   for k,key in zip([True,False],keys,strict=True)])
        # Deduplicate matches before scoring or training.
        fused = np.unique(ids+len(y.tick)*np.arange(len(ids))[:,None])
        i,j = np.divmod(fused,len(y.tick))
        values = features(sub,y,i,j)
        yield s+i,j,values[:,-11:] if geometry_only else values
