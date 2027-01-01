"""Session-independent pace from rhythm, pressure and turning confidence."""
import numpy as np
from .motion import labels,integrate
from .learn import climbing,activity
from .state import transport

def motion(x,late):
    z,m=(x["late"],x["slow"]) if late else (x["now"],x["fast"])
    f=np.clip(z[:,15],1.45,2.25)
    # At weak rhythms prefer the previous local estimate to a spurious peak.
    trust=np.clip((z[:,18]-.35)/.6,0,1)
    f=f*trust+1.8*(1-trust)
    q=activity(z)
    slope=z[:,21] if late else abs(x["slope"])
    h=np.clip((slope-.08)/.18,0,1)
    turn=np.clip(m[:,21],0.,1.)
    return z,m,q,slope,h,turn,f

def train(raw,X,train):
    flat=[]
    stair=[]
    for k in train:
        z,m,q,s,h,r,f=motion(X[k],True)
        y=labels(raw[k])
        good=(q>.95)&(r<.4)&np.isfinite(y)&(z[:,18]>.65)
        flat.append(np.c_[f,y,z[:,0]][good&(s<.09)])
        stair.append(np.c_[f,y,z[:,0]][good&(s>.26)])
    a=np.concatenate(flat)
    b=np.concatenate(stair)
    # Estimate central step length and change in step length with cadence.
    f=a[:,0]
    X0=np.c_[np.ones(len(a)),f-1.8]
    p=a[:,1]/f
    w=np.ones(len(a))
    for _ in range(5):
        z=X0.T*w
        beta=np.linalg.solve(z@X0+np.diag([.01,1.]),z@p)
        w=np.minimum(1.,.05/np.maximum(.001,abs(p-X0@beta)))
    return beta,float(np.median(b[:,1]/b[:,0]))

def predict(model,x,turn=True):
    beta,step=model
    v=[]
    for delayed in (False,True):
        z,m,q,s,h,r,f=motion(x,delayed)
        normal=f*(beta[0]+beta[1]*(f-1.8))
        climb=f*step
        velocity=q*(normal*(1-h)+climb*h)
        if turn:
            velocity*=1-.25*r
        v.append(transport(velocity,z,s,np.sqrt(3.)))
    return integrate(x,*v)
