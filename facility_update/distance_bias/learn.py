"""Learn an along-step correction using measured chord lengths only."""
from hashlib import sha256
from ..motion_fix.train import model,src,xy,course,np
from ..motion_uncertainty.learn import features
from ..anchor_guard.stream import Pair


def blocks(times,raw,marks):
    pos=xy(marks,marks[0,1:3])
    steps=course(raw)
    x=features(steps)
    j=times.searchsorted(marks[:,0],side='right')
    for i,(a,b) in enumerate(zip(j,j[1:])):
        dt=marks[i+1,0]-marks[i,0]
        target=np.linalg.norm(pos[i+1]-pos[i])
        if not 2<=dt<=40 or marks[i+1,3]!=marks[i,3] or target<2:continue
        if not np.isfinite(raw[a:b]).all():continue
        chord=sum(steps[a:b])
        if abs(chord)<2 or np.sum(abs(steps[a:b]))<2:continue
        scale=(steps[a:b]*np.conj(chord)/abs(chord)).real/dt
        yield x[a:b],scale,(target-abs(chord))/dt


def basis(x,mean,sd):
    z=np.clip((x-mean)/sd,-3.,3.)
    return np.column_stack((np.ones(len(z)),z,abs(z)))


def robust(x,y,w):
    coef=np.zeros(x.shape[1])
    for _ in range(12):
        residual=(x@coef-y)/.17
        left=x.T*(w/np.hypot(1.,residual))
        coef=np.linalg.solve(left@x+.1*np.eye(len(coef)),left@y)
    return coef


def fit(config):
    all_sites={k:[] for k in src.TRAIN}
    walks={k:0 for k in src.TRAIN}
    active={k:0 for k in src.TRAIN}
    for site,f in src.files(src.TRAIN):
        v=src.view(site,f)
        rows=list(blocks(v['t'],model.predict(v,*config),src.label(f)))
        walks[site]+=1
        active[site]+=int(bool(rows))
        all_sites[site].extend(rows)
    src.check(walks==src.TRAIN,'Training set mismatch')
    counts={k:len(s) for k,s in all_sites.items()}
    src.check(min(counts.values())>30,'Insufficient building support')
    frames=[np.vstack([item[0] for item in s]) for s in all_sites.values()]
    mean=np.mean([arr.mean(0) for arr in frames],axis=0)
    var=np.mean([((arr-mean)**2).mean(0) for arr in frames],axis=0)
    sd=np.maximum(.005,np.sqrt(var))
    x=[];y=[];wt=[]
    for s in all_sites.values():
        for matrix,project,value in s:
            x.append(project@basis(matrix,mean,sd))
            y.append(value)
            wt.append(1./(len(s)*len(all_sites)))
    coef=robust(np.vstack(x),np.array(y),np.array(wt))
    src.check(np.isfinite(coef).all(),'Bad coefficients')
    digest=sha256(np.concatenate((coef,mean,sd)).tobytes()).hexdigest()
    return (coef,mean,sd),dict(walks=walks,active=active,segments=counts,
                               params=len(coef),coefficient_digest=digest)

def scale(steps,model):
    coef,mean,sd=model
    ratio=1.+np.einsum('ij,j->i',basis(features(steps),mean,sd),coef,optimize=False)
    return np.minimum(np.clip(ratio,.8,1.2),1.5/np.maximum(abs(steps),1e-8))


def proposal(start,context,fitted):
    branch=Pair(start,True)
    vec=np.asarray([r[1] for r in context])
    factors=scale(vec,fitted)
    out=[];history=[]
    for c,k in zip(context,factors,strict=True):
        item=(c[0],c[1]*float(k),*c[2:])
        value,taken,blocked=branch.advance(item)
        out.append(value)
        history.append((taken,blocked,float(k)))
    return np.asarray(out),history,[]
