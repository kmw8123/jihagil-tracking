"""Weakly supervised speed net. Optimize observed chords, never interpolate trajectory labels."""
import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix
from .source import TARGET,SITE,read_local,dump,sha
from .motion import encode,DT,median_pressure,norm

def xy(ref,origin):
    return (ref[:,[2,1]]-origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])),111320]

def features(part):
    for n,r in read_local(part):
        y=r.pop("POSI")
        if len(y)<2:raise ValueError(n)
        p=SITE/"features"/(n+".npz")
        p.parent.mkdir(parents=True,exist_ok=True)
        obs=encode(r,y[0,0])
        np.savez(p,**obs)
        yield n,r,y,obs

def segments(records,origin):
    X=[]; arcs=[]; lengths=[]; offsets=[]; weight=[]; base=0
    for n,r,y,obs in records:
        x=xy(y,origin)
        t=obs["t"]; X.append(obs["X"])
        angle=np.cumsum(obs["turn"])-.5*obs["turn"]
        for i,d in enumerate(norm(np.diff(x,axis=0))):
            dt=y[i+1,0]-y[i,0]
            if dt<3 or dt>125 or d/dt>3 or y[i,3]!=y[i+1,3]:continue
            ix=np.flatnonzero((t>y[i,0])&(t<=y[i+1,0]))
            if len(ix)<.92*dt/DT or obs["valid"][ix].mean()<.92:continue
            offsets.append(ix+base)
            arcs.append(np.exp(1j*angle[ix])*DT)
            lengths.append(d);weight.append(dt)
        base+=len(t)
    A=csr_matrix((np.concatenate(arcs),np.concatenate(offsets),np.r_[0,np.cumsum(list(map(len,arcs)))]),shape=(len(arcs),base))
    return np.vstack(X),A,np.array(lengths),np.array(weight)

def forward(par,data,grad=False):
    X,A,d,T=data
    h=np.tanh(X@par['W']+par['b'])
    s=expit(h@par['v']+par['c'])
    chord=A@(3*s)
    error=(abs(chord)-d)/T
    metrics=dict(mae_mps=float(abs(error).mean()),median_m=float(np.median(abs(error*T))))
    if not grad:return metrics
    # Pseudo-Huber, derivative through two-dimensional integral and distance.
    unit=chord/(abs(chord)+1e-8)
    dz=error/np.sqrt(1+(error/.17)**2)/T/len(T)
    ds=(A.conjugate().T@(unit*dz)).real*3*s*(1-s)
    dh=np.outer(ds,par['v'])*(1-h*h)
    return metrics,dict(v=h.T@ds,c=ds.sum(),W=X.T@dh,b=dh.sum(0))

def fit(train,val,width,seed,mean,std):
    rng=np.random.default_rng(seed)
    p=dict(W=rng.normal(0,.50/np.sqrt(len(mean)),(len(mean),width)),
           b=np.zeros(width),v=rng.normal(0,.2/np.sqrt(width),width),c=np.array(-.6))
    m={k:np.zeros_like(v) for k,v in p.items()}
    a={k:np.zeros_like(v) for k,v in p.items()}
    best=float("inf");history=[]
    for step in range(1,151):
        tr,g=forward(p,train,True)
        ev=forward(p,val)
        if step==1 or step%5==0:history.append(dict(epoch=step,train=tr,validation=ev))
        if ev["mae_mps"]<best:
            best=ev["mae_mps"]
            state=dict(**{k:v.copy() for k,v in p.items()},mean=mean,std=std)
            checkpoint=dict(epoch=step,train=tr,validation=ev,width=width,seed=seed)
        for k in p:
            u=g[k]+p[k]*.00006
            m[k]=.9*m[k]+.1*u
            a[k]=.999*a[k]+.001*u*u
            p[k]-=.008*(m[k]/(1-.9**step))/(np.sqrt(a[k]/(1-.999**step))+1e-8)
    return checkpoint,state,history

def train_site(records,origin):
    # Training links are positive support only, not traversal guarantees or walls.
    level=[];points=[];elev=[]
    for n,r,y,obs in records:
        coords=xy(y,origin); f=y[:,3]
        pres=median_pressure(r['PRES'],y[:,0])
        for i,(u,v) in enumerate(zip(coords[:-1],coords[1:])):
            delta=f[i+1]-f[i]
            if delta and np.isfinite(pres[i:i+2]).all():
                est=-8434.5*np.log(pres[i+1]/pres[i])/delta
                if 1.8<est<9:elev.append(est)
            level.extend(f[i:i+2])
            if not delta or np.linalg.norm(u-v)<35:
                points.append(np.linspace(np.r_[u,f[i]],np.r_[v,f[i+1]],max(2,int(norm(u-v)*1.5)+1)))
    levels=np.unique(level)
    if not len(elev):raise ValueError("Need measured floor spacing")
    height=np.median(elev)
    xyz=np.unique(np.round(np.vstack(points),2),axis=0)
    xyz[:,2]*=height
    landmarks=np.unique(np.vstack([np.c_[xy(y,origin),y[:,3]*height] for n,r,y,obs in records]),axis=0)
    np.savez(SITE/"map.npz",origin=origin,levels=levels,height=height,xyz=xyz,landmarks=landmarks)
    return dict(levels=len(levels),support_points=len(xyz),height_m=float(height),height_pairs=len(elev))

def main():
    train=list(features("train"))
    val=list(features("validation"))
    origin=train[0][2][0,1:3]
    geo=train_site(train,origin)
    a=segments(train,origin); b=segments(val,origin)
    mu=a[0].mean(0);std=a[0].std(0).clip(.025)
    for v in (a,b):v[0][:]=np.clip((v[0]-mu)/std,-5,5)
    candidates=[]
    for width,seed in [(16,123),(32,456),(48,789)]:
        top,params,curve=fit(a,b,width,seed,mu,std)
        candidates.append((top,params,curve))
        print(top,flush=True)
    top,state,_=min(candidates,key=lambda x:x[0]['validation']['mae_mps'])
    np.savez(TARGET/"speed.npz",**state)
    info=dict(geometry=geo,train_intervals=len(a[2]),validation_intervals=len(b[2]),selected=top,
             curves=[dict(best=c,history=h) for c,p,h in candidates],
             weights_sha256=sha(TARGET/"speed.npz"))
    dump(TARGET/"fit.json",info)
    print(geo,len(a[2]),len(b[2]))

if __name__=="__main__":main()
