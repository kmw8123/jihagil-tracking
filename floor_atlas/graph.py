"""Forward filtering on a graph of surveyed measurements spanning several floors."""
import numpy as np
from scipy.spatial import cKDTree
from floors.model import smooth
from floorflow import v3
from . import check

BEAM=192
FEATURES=('v','turn','valid','prob','mag')
K=12


def observe(w):
    v=w['v']
    d=smooth(np.c_[v.real,v.imag],3)*2.
    rate=smooth(w['turn'][:,None],2).ravel()*2.
    p=smooth(w['prob'],4)
    mag=np.nan_to_num(w['mag'],nan=0.).astype(float)
    ok=np.isfinite(w['mag']).all(1)
    m=smooth(mag,2)/np.maximum(.5,smooth(ok[:,None],2))
    # Two horizontal magnetic components can be strongly correlated with the norm.
    fingerprint=np.c_[d/.62,np.clip(rate,-2,2)/1.05,(p[:,2]-p[:,0])/.67,
                 np.clip((m-[44.,-33.,22.])/[10.,10.,12.],-4.,4.)]
    fingerprint[~ok,4:]=0.
    fingerprint[~w['valid'],:4]=0.
    return fingerprint,ok


def survey(w,levels):
    # Only for other walks. Bridge between known endpoints, integrating relative
    # motion first, then apportion the endpoint residual by distance travelled.
    y=w['mark']
    ticks=w['t']
    v=w['v']
    left=y[0,0]
    check(np.all(np.diff(y[:,0])>0) and len(y)>1,'Bad survey timing')
    i=np.searchsorted(y[:,0],ticks,side='right').clip(1,len(y)-1)
    def at(path):
        return np.interp(y[:,0],np.r_[left,ticks],np.r_[0,path])
    distance=np.cumsum(abs(v)+.1)
    dist=at(distance)
    frac=np.clip((distance-dist[i-1])/np.maximum(.01,dist[i]-dist[i-1]),0.,1.)
    u=v.cumsum()
    err=w['z']-at(u)
    z=u+err[i-1]+frac*(err[i]-err[i-1])
    off=np.maximum(0.,ticks-y[-1,0])
    lev=np.searchsorted(levels,y[:,3])
    height=lev[i-1]+frac*(lev[i]-lev[i-1])
    # A non-adjacent pair never licenses a stop on an unobserved intermediate floor.
    height=np.where(np.abs(lev[i]-lev[i-1])>1,np.where(frac<.5,lev[i-1],lev[i]),height)
    x,ok=observe(w)
    residual=abs(err[i]-err[i-1])*(frac*(1.-frac))*2.
    return z,height,x,ok,residual+off


def points(z,h):
    return np.c_[z.real,z.imag,6.*h]


class Atlas:
    def __init__(self,walks,levels):
        self.levels=levels
        cols=[]
        for w in walks:
            z,f,x,ok,r=survey(w,levels)
            cut=w['t']<=w['mark'][-1,0]+.5
            for direction in (1,-1):
                take=np.flatnonzero(cut)[::direction]
                a=x[take].copy()
                a[:,:4]*=direction
                cols.append((z[take],f[take],a,ok[take],r[take]))
        z,f,x,good,r=[np.concatenate(c) for c in zip(*cols,strict=True)]
        self.z,self.h,self.x,self.good,self.r=z,f,x,good,r
        self.code=np.clip(np.rint(f).astype(int),0,len(levels)-1)
        self.global_tree=cKDTree(x)
        self.spatial=cKDTree(points(z,f))
        self.length=len(z)
        ends=np.cumsum([len(q[0]) for q in cols])
        i=np.arange(len(z))
        end=ends[np.searchsorted(ends,i,side='right')]-1
        onward=np.minimum(end[:,None],i[:,None]+[2,1,3,0,4])
        # Nearby measured positions allow changing to another walk at a junction.
        # An interpolated stair midpoint cannot create a link to an unrelated floor.
        loc=points(z,f)
        tree=cKDTree(np.c_[loc,x[:,:2]*.45])
        d,j=tree.query(np.c_[loc[onward[:,0]],x[onward[:,0],:2]*.45],k=10,workers=1)
        allow=(np.abs(j-i[:,None])>5)&(d<=2.4)&(abs(f[onward[:,0],None]-f[j])<.24)
        rho=np.exp(-.45*d**2)*allow
        rho*=.29/np.maximum(.1,rho.sum(1,keepdims=True))
        p=np.broadcast_to([.35,.13,.13,.06,.04],onward.shape)
        trans=np.c_[p,rho]
        self.next=np.c_[onward,j]
        self.trans=trans/trans.sum(1,keepdims=True)

    def initial(self,start,level):
        q=np.searchsorted(self.levels,level)
        check(q<len(self.levels) and self.levels[q]==level,'Unknown starting floor')
        d,j=self.spatial.query(points(np.atleast_1d(start),np.array([q])),k=min(BEAM,self.length))
        p=np.exp(-np.minimum((d[0]/2.5)**2,60.))
        return j[0],p/p.sum()

    def filter(self,w):
        x,good=observe(w)
        ix=np.arange(0,len(x),2)
        n=len(ix)
        nlevel=len(self.levels)
        mass=np.zeros((n,nlevel))
        position=np.full_like(mass,np.nan,dtype=complex)
        spread=np.full_like(mass,100.)
        confidence=np.zeros_like(mass)
        delta=np.zeros_like(mass)
        pick,weight=self.initial(w['begin'],w['level'])
        k=min(K,self.length)
        seeds=self.global_tree.query(x[ix],k=k,workers=1)[1].reshape(n,k)
        scratch=np.zeros(self.length)
        for j,t in enumerate(ix):
            # Do not advance templates or seed new states from absent motion samples.
            if not w['valid'][t]:
                if j:
                    for field in (mass,position,spread,confidence,delta):
                        field[j]=field[j-1]
                else:
                    home=np.searchsorted(self.levels,w['level'])
                    mass[0,home]=1.
                    position[0,home]=w['begin']
                continue
            if j:
                cand=self.next[pick].ravel()
                a=(weight[:,None]*self.trans[pick]).ravel()
                np.add.at(scratch,cand,a)
                np.add.at(scratch,seeds[j],.004/k)
                unique=np.unique(np.r_[cand[a>0],seeds[j]])
                prior=scratch[unique]
                scratch[unique]=0.
            else:
                unique=pick
                prior=weight
            e=self.x[unique]-x[t]
            kin=np.minimum(9.,np.einsum('ij,ij->i',e[:,:4],e[:,:4])) if w['valid'][t] else 0.
            mag=np.minimum(11.,np.einsum('ij,ij->i',e[:,4:],e[:,4:]))
            mag=np.where(self.good[unique],mag,3.) if good[t] else 0.
            posterior=prior*np.exp(-.48*kin-.45*mag)
            take=(np.argpartition(-posterior,BEAM-1)[:BEAM] if len(posterior)>BEAM
                  else np.arange(len(posterior)))
            pick=unique[take]
            weight=posterior[take]
            weight/=weight.sum()
            c=self.code[pick]
            z=self.z[pick]
            for f in range(nlevel):
                prob=weight*(c==f)
                m=prob.sum()
                if m<1.e-9:
                    continue
                mass[j,f]=m
                # Estimate inside the densest neighbourhood of the largest modes.
                core=np.argpartition(-prob,min(len(prob)-1,6))[:7]
                dist=abs(z[core,None]-z)
                local=np.maximum(0.,1.-(dist/6.)**2)*prob
                best=local[np.argmax(local.sum(1))]
                center=(best*z).sum()/best.sum()
                position[j,f]=center
                spread[j,f]=(prob*np.minimum(60.,abs(z-center))).sum()/m
                confidence[j,f]=best.sum()/m
                delta[j,f]=(prob*(self.h[pick]-f)).sum()/m
        return mass,position,spread,confidence,delta


def summarize(w,atlas):
    levels=atlas.levels
    config=v3.decision().copy()
    config.pop('tree_weight')
    config.pop('teacher_weight')
    base=v3.decode(w['prob'],w['valid'],w['level'],levels,w['turn'],**config)
    mass,z,spread,confidence,delta=atlas.filter(w)
    n,f=mass.shape
    ix=np.arange(n)*2
    change=np.r_[True,np.diff(base)!=0]
    age=(ix-np.maximum.accumulate(np.where(change,np.arange(len(base)),0))[ix])/2.
    curr=np.searchsorted(levels,base[ix])[:,None]
    offset=np.arange(f)[None,:]-curr
    idx=np.arange(n)
    views=[offset,abs(offset),offset==0,mass,spread,confidence,delta,confidence*mass]
    def broadcast(a):
        return np.broadcast_to(a[:,None],(n,f))
    def append(a):
        views.append(broadcast(a))
    for win in (1,4,10,20,40):
        q=smooth(mass,win)
        maximum=q.max(1)
        views.extend([q, q-maximum[:,None], q-q[idx,curr.ravel(),None]])
        append(maximum)
        append(np.sum(q*q,axis=1))
    for win in (4,12,24,48,96):
        p=smooth(w['prob'],win)[ix]
        append(p[:,0])
        append(p[:,2])
        views.append((p[:,2]-p[:,0])[:,None]*np.sign(offset))
        append(smooth(np.abs(w['turn'])[:,None],win)[ix,0])
    append(age)
    append(np.isfinite(w['mag'][ix]).all(1))
    append(w['valid'][ix])
    feat=np.stack(views,axis=-1)
    check(np.isfinite(feat).all(),'Invalid predictors')
    return dict(base=base,x=feat,z=z,mass=mass)
