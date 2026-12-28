"""Causal residual velocity regression with interval endpoint supervision."""
import json, hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
from unseen_site import source as src, fit, model
from unseen_site.metrics import score, stats
from tracking.train import xy

HERE=Path(__file__).parent
read=lambda p:json.loads(p.read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def setup():
    lock=read(src.HERE/'fit.json')
    net={k:np.array(q['data'],dtype=q['dtype']) for k,q in read(src.HERE/'weights.json').items()}
    src.check(lock['inputs']==fit.code() and fit.digest(net)==lock['model_hash'],'Changed baseline')
    src.check(lock['train']==src.TRAIN and lock['val']==src.VAL,'Unexpected split')
    return net,lock['alpha']

def signals(w,net,alpha):
    gyro=bool(w['hasgyro'])
    phase=w['phase']
    filt=src.smooth(phase,alpha if gyro else .62)
    turn=w['turn']
    valid=w['valid']&(np.abs(filt)>.01)
    x=np.clip((w['x']-net['mu'])/net['sd'],-5,5)
    # A shrinkable GEMM tail changed a few float32 steps with batch length.
    # Keep the multiplication order per row constant for live/replay parity.
    hidden=np.tanh(np.einsum('ij,jk->ik',x,net['W'],optimize=False)+net['b'])
    speed=3*expit(np.einsum('ij,j->i',hidden,net['v'],optimize=False)+net['c'])
    phi=w['phi']-.5*turn
    z=np.where(valid,.5*speed*np.exp(1j*(phi+np.angle(filt))),0j)
    def avg(v):return src.smooth(v,.4)
    residual=np.angle(phase*np.conj(filt))
    delta=np.angle(filt*np.conj(np.r_[filt[0],filt[:-1]]))
    cols=[np.ones(len(z)),speed-1.25,speed-avg(speed),np.abs(filt)-.8,np.abs(phase)-.8,
          np.sin(residual),np.cos(residual)-1,np.sin(turn),np.abs(np.sin(turn)),np.sin(delta),
          avg(np.sin(turn)),avg(np.abs(np.sin(turn))),avg(np.sin(residual)),
          np.sin(phi-np.r_[phi[0],phi[:-1]]),np.clip(w['energy'],0,2)-.5]
    return z,valid,np.stack(cols,axis=1)

def intervals(config):
    blocks=[];counts={}
    for site,f in src.files(src.TRAIN):
        w=src.view(site,f)
        z,ok,x=signals(w,*config)
        y=src.label(f)
        loc=xy(y,y[0,1:3])
        idx=w['t'].searchsorted(y[:,0],side='right')
        counts.setdefault(site,0)
        for i,(lo,hi) in enumerate(zip(idx,idx[1:])):
            dt=y[i+1,0]-y[i,0]
            if y[i,3]!=y[i+1,3] or dt<2 or dt>60 or hi<=lo or hi-lo<1.84*dt:continue
            step=complex(*(loc[i+1]-loc[i]))
            if abs(step)>3*dt or not ok[lo:hi].all():continue
            segment=z[lo:hi]
            design=(x[lo:hi]*segment[:,None]).sum(0)/dt
            target=(step-segment.sum())/dt
            if not np.isfinite(design).all() or not np.isfinite(target):continue
            blocks.append((site,design,target))
            counts[site]+=1
    src.check(set(counts)==set(src.TRAIN) and min(counts.values())>0,'Incomplete support')
    weights=np.array([1./(len(counts)*counts[s]) for s,_,_ in blocks])
    return np.stack([r for _,r,_ in blocks]),np.array([t for _,_,t in blocks]),weights,counts

def train(design,target,weights,penalty):
    # The real and imaginary parts are corrections along and across travel.
    coef=np.zeros(design.shape[1],dtype=np.complex128)
    for _ in range(12):
        error=design@coef-target
        mass=weights/np.sqrt(1+(abs(error)/.17)**2)
        left=design.conj().T*mass
        coef=np.linalg.solve(left@design+np.eye(len(coef))*penalty,left@target)
    return coef
def adjust(w,config,coef):
    base=model.predict(w,*config)
    if coef is None:return base,w
    z,ok,x=signals(w,*config)
    ratio=1+(x*coef[None,:]).sum(1)
    direction=np.clip(np.angle(ratio),-np.pi/4,np.pi/4)
    amplitude=np.minimum(1.5,abs(z)*abs(ratio))
    delta=amplitude*np.exp(1j*(np.angle(z)+direction))
    p=np.cumsum(np.where(ok,delta,0j))
    out=base.copy()
    out[ok,0]=p[ok].real;out[ok,1]=p[ok].imag
    return out,{**w,'phase':w['phase']*np.exp(1j*direction)}

def coefficients(config):
    x,y,mass,counts=intervals(config)
    options={'base':None}
    for k in (.001,.01,.1):options[str(k)]=train(x,y,mass,k)
    return options,counts

def fit_only():
    config=setup()
    options,counts=coefficients(config)
    metrics={}
    val=[(src.view(site,f),src.label(f)) for site,f in src.files(src.VAL)]
    for k,c in options.items():
        v=stats([score(w['t'],adjust(w,config,c)[0],y) for w,y in val])
        metrics[k]=v
        print(k,v['hit5'],v['hit3'],v['median_m'])
    rank=lambda k:(metrics[k]['hit5'],metrics[k]['hit3'],-metrics[k]['median_m'])
    choice=max((k for k in options if k!='base'),key=rank)
    digest=hashlib.sha256(options[choice].tobytes()).hexdigest()
    doc=dict(train=src.TRAIN,val=src.VAL,segments=counts,metrics=metrics,
             choice=choice,preferred=max(options,key=rank),digest=digest,
             source={k:sha(HERE/k) for k in ('learn.py','PLAN.md','../../unseen_site/fit.json')})
    src.check(metrics['base']==read(src.HERE/'fit.json')['validation']['60-0.25'],'Baseline changed')
    src.save_json(HERE/'fit.json',doc)
    # Keep weights outside the worktree; the file is regenerated from training only.
    save=src.CACHE/('direction-'+digest+'.npy')
    if not save.exists():
        with save.open('xb') as g:np.save(g,options[choice],allow_pickle=False)
    np.testing.assert_array_equal(np.load(save,allow_pickle=False),options[choice])
    print('samples',counts,'best residual',choice,'selected',doc['preferred'])

def load():
    doc=read(HERE/'fit.json')
    src.check(all(sha(HERE/k)==v for k,v in doc['source'].items()),'Training change')
    path=src.CACHE/('direction-'+doc['digest']+'.npy')
    coef=np.load(path,allow_pickle=False)
    src.check(hashlib.sha256(coef.tobytes()).hexdigest()==doc['digest'],'Wrong residual coefficients')
    return coef

if __name__=='__main__':fit_only()
