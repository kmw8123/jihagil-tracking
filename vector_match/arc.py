"""Causal magnetic observations at fixed distances. Forward and reverse surveys."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from field16 import prepare, survey
from field16.prepare import dev
from uah_trial import calibration
from . import sensors
from .sensors import sv

PITCH = .8
LAGS = (1, 3, 6)
N = 4


def unit(z):
    return z/np.maximum(.001, abs(z))


def profile(height, h, p):
    # A constant rotation cancels in the two horizontal components.
    # Resolve change in the frame of the earlier magnetic vector.
    out=[]
    for k in LAGS:
        i = np.maximum(0,np.arange(len(h))-k)
        r = (h-h[i])*unit(h[i]).conjugate()
        d = p-p[i]
        out.extend((height-height[i],abs(h)-abs(h[i]),r.imag))
    # The bearing comes from the measured or surveyed path, not the field.
    direction = unit(d)
    turn = unit(p-p[(np.arange(len(p))-2).clip(0)])*direction.conjugate()
    return np.column_stack(out+[direction.real,direction.imag,abs(d),turn.real,turn.imag,
                                 height,abs(h)])


@dataclass
class Bank:
    x: np.ndarray
    z: np.ndarray
    same: np.ndarray
    quality: np.ndarray
    group: np.ndarray


def pack(blocks):
    xx,zz,link,qq,groups=[],[],[],[],[]
    for group,x,z,q in blocks:
        if not len(x):
            continue
        xx.append(x)
        zz.append(z)
        qq.append(q)
        link.append(np.arange(len(x)))
        groups.append(np.full(len(x),group))
    if not xx:
        return None
    return Bank(np.vstack(xx).astype('f'),np.concatenate(zz),np.concatenate(link),
                np.concatenate(qq).astype('f'),np.concatenate(groups))


def training(i, origin, meta=None):
    # No query-dependent course fit or predicted floor in this survey.
    a = prepare.load(i)
    motion = calibration.load(i)
    marks = dev.load(i,meta or dev.ready())['reference']
    turn=a['turn']
    raw=abs(motion['v'])*np.exp(1j*(turn.cumsum()-.5*turn))
    z,f,q=survey.align(a['t'],marks,origin,raw)
    return a,sensors.load(i),z,f,q,raw


def survey_blocks(data, group):
    a,h,z,f,q,_=data
    valid=(q>0)&np.isfinite(f)&np.isfinite(z)&(abs(h)>0.)&np.isfinite(a['field'][:,0])
    for floor in range(4):
        edges=np.flatnonzero(np.diff(np.r_[0,valid&(f==floor),0]))
        for start,end in edges.reshape(-1,2):
            if end-start<7:
                continue
            u=z[start:end]
            arc=np.r_[0.,np.cumsum(abs(np.diff(u)))]
            for reverse in (False,True):
                # The reverse index is static, never applied to a live query.
                r=np.arange(0.,arc[-1],PITCH)
                if len(r)<=LAGS[-1]:
                    continue
                if reverse:
                    r=arc[-1]-r
                p=np.interp(r,arc,u)
                horizontal=np.interp(r,arc,h[start:end])
                vertical=np.interp(r,arc,a['field'][start:end,0])
                qual=np.interp(r,arc,q[start:end])
                x=profile(vertical,horizontal,p)
                cut=slice(LAGS[-1],None)
                yield floor,(group,x[cut],p[cut],qual[cut])


def index(pairs,origin):
    pieces={k:[] for k in range(4)}
    meta=dev.ready()
    for j,i in enumerate(pairs):
        for f,block in survey_blocks(training(i,origin,meta),j):
            pieces[f].append(block)
    return {k:pack(b) for k,b in pieces.items() if b}


class Samples:
    """Never interpolate beyond the newest received half-second interval."""
    def __init__(self):
        self.clear()

    def clear(self):
        self.distance=0.
        self.prev=None
        self.floor=None
        self.rows=deque(maxlen=1+LAGS[-1])

    def tick(self,f,height,h,step):
        if not np.isfinite(step) or not np.isfinite(f):
            raise ValueError('Invalid displacement or floor')
        if f!=self.floor or not np.isfinite(height) or not np.isfinite(h) or abs(h)==0:
            self.clear()
            if not np.isfinite(height) or not np.isfinite(h) or abs(h)==0:
                return []
        self.floor=f
        if self.prev is None:
            self.prev=(height,h,0j)
            self.rows.append(self.prev)
            return []
        y,g,p=self.prev
        out=[]
        length=abs(step)
        if length>2.5:
            raise ValueError('Displacement outside walking range')
        target=PITCH-self.distance
        while target<=length and length>0:
            r=target/length
            self.rows.append((y+r*(height-y),g+r*(h-g),p+r*step))
            if len(self.rows)==self.rows.maxlen:
                vert,hor,line=zip(*self.rows,strict=True)
                x=profile(np.array(vert),np.array(hor),np.array(line))[-1]
                out.append((x.astype('f'),(1.-r)*step))
            target+=PITCH
        self.distance=max(0.,min(PITCH-1.e-10,PITCH+length-target))
        self.prev=(height,h,p+step)
        return out
