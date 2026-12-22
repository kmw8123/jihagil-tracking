"""Search using relative turns, then measure absolute heading error on retrieved pairs."""
import numpy as np
from stride_field.signature import unit,WIDTH,search,pair_features,pick,TOP


def local(q):
    """Keep field shape, field strength, and turns. Remove rotation from retrieval."""
    dr=q['course'].astype(complex)
    weight=.82**np.arange(dr.shape[1])
    axis=dr@weight
    fallback=dr[np.arange(len(dr)),np.argmax(abs(dr)>.05,axis=1)]
    axis=np.where(abs(axis)>.05,axis,fallback)
    centered=dr*axis.conj()[:,None]/abs(axis).clip(1.e-7)[:,None]
    travel=unit(np.c_[centered.real,centered.imag])
    emb=np.c_[q['emb'][:,:9*WIDTH],.74*travel].astype('f4')
    return dict(q,emb=emb)


def rotation(q,b,ix):
    """Complex travel alignment and concentration from the two survey histories."""
    a=q['course'][:,None].astype(complex)
    c=b['course'][ix].astype(complex)
    rel=c*a.conj()
    stats=[]
    for k in (3,7,WIDTH-1):
        sub=rel[:,:,:k]
        length=abs(sub).sum(2)
        direction=sub.sum(2)/length.clip(1.e-7)
        avg=angle=direction/abs(direction).clip(1.e-7)
        stats.extend([abs(direction),direction.real,abs(direction.imag),length,
            np.minimum(abs(a[:,:,:k].sum(2)),abs(c[:,:,:k].sum(2)))/k])
        if k==3:
            quick=angle
        else:
            stats.append((quick*avg.conj()).real)
    return np.stack(stats,axis=-1),direction


def query(q,bank):
    ix,use,s=search(q,bank)
    x,ok=pair_features(q,bank,ix,s,use)
    u,rot=rotation(q,bank,ix)
    z=bank['z'][ix]
    nearby=(abs(z[:,:,None]-z[:,None])<4.)&ok[:,None]
    consensus=(rot[:,None]*nearby).sum(2)/nearby.sum(2).clip(1)
    support=np.stack((abs(consensus),(consensus*rot.conj()).real),axis=-1)
    x=np.concatenate([x,u,support],axis=-1)
    return z,rot,ok&use,np.round(x,5).astype('f4')


def match(inputs,bank,model):
    n=len(inputs['ready'])
    points=np.zeros((n,TOP),complex)
    weight=np.zeros((n,TOP),'f4')
    rotation=np.zeros((n,TOP),'c8')
    where=np.flatnonzero(inputs['ready'])
    for off in range(0,len(where),192):
        r=where[off:off+192]
        z,rot,valid,x=query(pick(inputs,r),bank)
        points[r]=z
        rotation[r]=rot
        if valid.any():
            scores=np.zeros_like(weight[r])
            scores[valid]=model.predict(x[valid]).clip(0.,1.)
            weight[r]=scores
    return dict(z=points,route=weight,turn=rotation)
