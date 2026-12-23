"""Position-free causal agreement and map features. No truth timestamps."""
import numpy as np
from passability import segments
from route_transfer.online import cap,dot


def xy(b):
    return b[:,0]+1j*b[:,1]


def inputs(data):
    return {k:data[k] for k in ('t','base','v','raw_graph','raw_near','x_graph','x_near','fresh')}


def features(a,layers):
    n=len(a['t'])
    b=a['base']
    v=a['v']
    x,y=a['x_graph'],a['x_near']
    if (not n or b.shape!=(n,3) or v.shape!=(n,) or not np.isfinite(v).all()
            or not np.isfinite(a['t']).all() or np.any(abs(np.diff(a['t'])-.5)>1.e-6)
            or x.shape!=(n,6) or y.shape!=(n,6) or a['fresh'].shape!=(n,)
            or a['fresh'].dtype!=bool or np.any(np.isinf(b))
            or np.any(np.isfinite(b).all(1)!=np.isfinite(b).any(1))):
        raise ValueError('Invalid observation')
    ok=np.isfinite(b).all(1)
    for k in ('raw_graph','raw_near'):
        c=a[k]
        if (c.shape!=b.shape or not np.array_equal(c[:,2],b[:,2],equal_nan=True)
                or not np.array_equal(np.isfinite(c),np.isfinite(b))):
            raise ValueError('Mismatched floor or validity')
    z,u,r=[np.where(ok,xy(t),0j) for t in (a['raw_graph'],a['raw_near'],b)]
    same=np.r_[False,ok[1:]&ok[:-1]&(b[1:,2]==b[:-1,2])]
    j=np.arange(n)
    start=np.maximum.accumulate(np.where(same,0,j))
    origin=np.maximum(start,j-1)
    level=np.where(same,b[:,2],np.nan)
    maps=[]
    for pts in (z,r):
        geo=segments(layers,level,pts[origin],pts)
        maps.extend([geo['valid'].astype(float),np.nan_to_num(geo['outside']),
                     np.nan_to_num(geo['end_m']).clip(0.,5.)])
    chart=np.column_stack(maps)
    dist=abs(z-u)
    accum=np.cumsum(v)
    arc=np.cumsum(abs(v))
    signal=x[:,3]/np.maximum(x[:,4],.001)
    obs=np.c_[x[:,0],x[:,1],x[:,2],signal,x[:,3],dist.clip(0.,8.),abs(z-r).clip(0.,20.),
              a['fresh'],abs(v),abs(z-z[origin]).clip(0.,5.)]
    summary=np.cumsum(np.vstack((np.zeros(obs.shape[1]),obs)),axis=0)
    support=np.cumsum(np.vstack((np.zeros(chart.shape[1]),chart)),axis=0)
    fields=[x,y,dist,signal,abs(r-u),np.minimum(j-start,60),abs(v),a['fresh']]
    geom=[chart]
    for lag in (2,6,12,24):
        i=np.maximum(j-lag,start)
        d=accum-accum[i]
        length=arc-arc[i]
        err1,err2,err3=[abs(p-p[i]-d) for p in (z,u,r)]
        fields.extend([length,abs(d),err1,err2,err3,abs(z-z[i]),abs(r-r[i]),
                       abs((r-z)-(r[i]-z[i])),(summary[j+1]-summary[i])/(j-i+1)[:,None]])
        geom.append((support[j+1]-support[i])/(j-i+1)[:,None])
    plain=np.column_stack(fields).astype('f')
    full=np.column_stack([plain,*geom]).astype('f')
    if not np.isfinite(full).all():
        raise ValueError('Invalid features')
    return {'signal':plain,'drawing':full}


class Display:
    def __init__(self,cautious=False):
        self.cautious=cautious
        self.velocity=self.offset=0j
        self.gap=0
        self.shown=self.level=None
        self.score=0.

    def tick(self,b,v,z,q):
        if not np.isfinite([v,q]).all() or q<0 or q>1.00001:
            raise ValueError('Invalid reliability')
        self.gap+=1
        if not np.isfinite(b).all() or b[2]!=self.level:
            self.offset=self.velocity=0j
            self.score=0.
            self.level=b[2]
        if not np.isfinite(b).all():
            return None
        if not np.isfinite(z):
            raise ValueError('Invalid candidate')
        p=complex(*b[:2])
        self.score=.7*self.score+.3*q
        if self.shown is None:
            self.shown=p
            self.gap=0
            return p
        gap=abs(z-p)
        cutoff=.48 if gap<=5. else (.56 if gap<=12. else .64)
        if self.cautious:
            cutoff+=.16
        strength=min(1.,max(0.,(min(q,self.score)-cutoff)/.19))
        target=strength*(.44 if gap<=5. else .88)*cap(z-p,45.)
        self.offset+=cap(.32*(target-self.offset),.74)
        if not target and abs(self.offset)<.01:
            self.offset=0j
        d=p+self.offset-self.shown
        if self.offset and dot(self.velocity,d)<-.30*abs(self.velocity)*abs(d) and (
                abs(v)<.12 or dot(v,d)<.45*abs(v)*abs(d)):
            d=.20*d+.33*self.velocity+.30*v
        self.velocity=cap(d,1.5*self.gap)
        self.shown+=self.velocity
        self.gap=0
        return self.shown


def display(a,pred,cautious=False):
    b=a['base']
    if pred.shape!=(len(b),2) or not np.isfinite(pred).all() or np.any((pred<0.)|(pred>1.00001)):
        raise ValueError('Invalid probabilities')
    d=Display(cautious)
    scores=.8*pred[:,1]+.2*pred[:,0]
    out=b.astype(float,copy=True)
    for i,row in enumerate(zip(b,a['v'],xy(a['raw_graph']),scores,strict=True)):
        z=d.tick(*row)
        if z is not None:
            out[i,:2]=z.real,z.imag
    return out
