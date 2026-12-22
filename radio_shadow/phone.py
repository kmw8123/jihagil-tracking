"""Choose between two causal GNSS settings using a fixed magnetic visit scorer."""
import numpy as np
from wall_field.reversal import variants
from magnetic_visits import smooth
from magnetic_visits.locate import support
from visit_signal.display import series


def xy(s):
    return s[:,0]+1j*s[:,1]


def votes(gps,off,v,r,threshold=.60):
    # A residual compares uncorrected tracks. Do not score agreement with a point
    # to which a display was already moved by the same magnetic measurement.
    z,q,repeat=support(gps,v,series(r,'multi'),threshold)
    raw=np.clip((abs(xy(off)-z)-abs(xy(gps)-z))/6.,-1.,1.)
    strength=(q>=threshold)&(repeat>=2)
    tally=np.zeros(len(v))
    mass=0.
    for j in range(1,len(v)):
        if gps[j,2]!=gps[j-1,2]:
            mass=0.
        else:
            mass*=np.exp(-.5/12.)
            if j%2==0 and strength[j]:
                mass=np.clip(mass+raw[j],-4.,4.)
        tally[j]=mass
    return tally,(z,q,repeat)


def blend(gps,off,w):
    if w.shape!=(len(gps),) or not np.isfinite(w).all() or (w<0.).any() or (w>1.).any():
        raise ValueError('Invalid weight')
    out=off.copy()
    p=xy(off)[0]
    for j,goal in enumerate(xy(gps)*w+xy(off)*(1.-w)):
        delta=goal-p
        p+=delta*min(1.,1.5/max(abs(delta),1.e-9))
        out[j,:2]=p.real,p.imag
    return out


def resist(x,v,active):
    # At most two seconds of past motion on the same level. Only inhibit a
    # reversal when the IMU is still moving coherently and points the other way.
    out=x.copy()
    goal=xy(x)
    last=goal[0]
    start=0
    recent=-100
    u=v.cumsum()
    length=abs(v).cumsum()
    for j in range(1,len(x)):
        if x[j,2]!=x[j-1,2]:
            start=j
            recent=-100
        if active[j]:
            recent=j
        k=max(start,j-4)
        m=u[j]-u[k]
        step=goal[j]-last
        if (j-recent<24 and abs(v[j])>.15 and abs(m)>.8
                and abs(m)>.90*(length[j]-length[k]) and (m.conjugate()*v[j]).real>0.):
            unit=m/abs(m)
            step-=.8*min(0.,(unit.conjugate()*step).real)*unit
        last+=step*min(1.,1.5/max(abs(step),1.e-9))
        out[j,:2]=last.real,last.imag
    return out


def choose(gps,off,v,r):
    n=len(v)
    if (not n or gps.shape!=(n,3) or off.shape!=gps.shape or not np.isfinite(v).all() or
            not np.isfinite(gps).all() or not np.isfinite(off).all() or
            not np.array_equal(gps[:,2],off[:,2]) or abs(xy(gps)[0]-xy(off)[0])>3.00001 or
            r['radio'].any() or len(r['radio'])!=n):
        raise ValueError('Expected synchronized radio-free streams')
    mass,a=votes(gps,off,v,r)
    weak,_=votes(gps,off,v,r,.45)
    weights=dict(conservative=np.clip(mass/2.,0.,1.),midpoint=np.full(n,.5),
                 equal=1./(1.+np.exp(-mass)),loose=np.clip(weak/2.,0.,1.))
    result={}
    for name,base in dict(gps=gps,off=off,**{k:blend(gps,off,w) for k,w in weights.items()}).items():
        result[name]=smooth.adjust(base,v,a,damp=False,brake=True)
    active=(a[1]>=.60)&(a[2]>=2)
    for tag in ('off','conservative'):
        base=result[tag]
        result[tag+'_turn']=variants(base,v)['selective']
        result[tag+'_resist']=resist(base,v,active)
    return result,weights
