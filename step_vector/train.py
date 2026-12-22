"""Train on measured chords only. Full inference and selection are separate."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from tracking.motion import predict,encode
from tracking.attitude import propagate
from tracking.train import xy
from tracking.source import LOCAL,ROOT,dump
from tracking.score import checksum
from heading_drift.train import inputs
from heading_drift.run import verify
from floor_integral.run import speed
from .model import prepare,standardized,network,HERE

SEED=21707
def unpack(job):
    yr,name,r=job
    if yr=='2018':
        assert name.startswith('train-')
        y=r['POSI']
        a=r['AHRS']
        raw={k:r[k] for k in ('ACCE','GYRO','PRES','GNSS')}
        o=encode(raw,y[0,0])
    else:
        assert name.startswith('train-')
        def get(sub):
            with np.load(LOCAL/yr/sub/name,allow_pickle=False) as f:return dict(f)
        raw=get('train')
        y=raw.pop('POSI')
        a=get('ahrs')['a']
        o=get('features')
    old=predict(o,speed())
    t=o['t']
    turn=propagate(raw,y[0,0],t)
    x,hd,amp,ok=prepare(o,turn,old,a)
    ixs=np.searchsorted(t,y[:,0],side='right')
    u,v=xy(y,y[0,1:3]).T
    chunks=[]
    for a,b,delta,dt,rise in zip(ixs[:-1],ixs[1:],np.diff(u+1j*v),np.diff(y[:,0]),np.diff(y[:,3])):
        if not (2<=dt<=110 and abs(delta)<=3.8*dt and b>a and
                o['valid'][a:b].mean()>=.90 and ok[a:b].mean()>=.80):continue
        chunks.append((yr,x[a:b],hd[a:b],old[a:b],amp[a:b],delta,dt,int(rise!=0)))
    return chunks

def pack(rows):
    reasons=Counter(r[0] for r in rows)
    weights=np.array([reasons[r[0]]**-.5 for r in rows])
    weights/=weights.mean()
    x=np.vstack([r[1] for r in rows])
    mu=x.mean(axis=0,dtype=float).astype('f')
    sd=x.std(axis=0,dtype=float).clip(.025).astype('f')
    z=standardized(x,mu,sd)
    n=np.array([len(r[1]) for r in rows])
    indexes=np.r_[0,np.cumsum(n)]
    arrays=(z,*[np.concatenate([r[i] for r in rows]) for i in (2,3,4)])
    y,dt=[np.array([r[i] for r in rows]) for i in (5,6)]
    return mu,sd,(arrays,indexes,y,dt,weights)

def batch(data,i,j):
    arrays,idx,y,dt,w=data
    sel=slice(idx[i],idx[j])
    return (*(a[sel] for a in arrays),np.diff(idx[i:j+1]),y[i:j],dt[i:j],w[i:j])

def objective(z,hd,old,amp,n,y,dt,weights,p):
    h,off=network(z,p)
    v=old+amp*.60*(off[:,0]+1j*off[:,1])
    pred=.5*np.add.reduceat(v*hd,np.r_[0,np.cumsum(n[:-1])])
    # Robust vector loss and a separate speed term (metres / second).
    denom=dt+1.
    vec=(pred-y)/denom
    dist=(abs(pred)-abs(y))/denom
    unit=pred/(abs(pred)+1.e-8)
    c1=np.sqrt(1+(abs(vec)/.23)**2)
    c2=np.sqrt(1+(dist/.15)**2)
    grad=weights/len(n)/denom*(vec/c1+.85*unit*dist/c2)
    dv=np.repeat(grad,n)*.5*np.conj(hd)
    # Shrink large corrections in segments with weak labels.
    df=np.c_[dv.real,dv.imag]*(.6*amp[:,None])+.006*off/len(h)
    dz=df.astype('f')*(1-off**2)
    dh=(dz@p['R'].T)*(1-h*h)
    g=dict(R=h.T@dz,c=dz.sum(0),W=z.T@dh,b=dh.sum(0))
    return g, float(np.mean(abs(vec)))

def train(rows):
    mu,sd,data=pack(rows)
    rng=np.random.default_rng(SEED)
    p=dict(W=rng.normal(0,.033,(len(mu),32)).astype('f'),b=np.zeros(32,'f'),
           R=rng.normal(0,.012,(32,2)).astype('f'),c=np.zeros(2,'f'))
    m={k:np.zeros_like(v) for k,v in p.items()}
    s={k:v.copy() for k,v in m.items()}
    ranges=[(i,min(i+96,len(rows))) for i in range(0,len(rows),96)]
    log=[]
    step=0
    for epoch in range(36):
        loss=[]
        rng.shuffle(ranges)
        for i,j in ranges:
            step+=1
            grad,err=objective(*batch(data,i,j),p)
            loss.append(err)
            for k in p:
                u=grad[k]+.00015*p[k]
                m[k]=.9*m[k]+.1*u
                s[k]=.999*s[k]+.001*u*u
                rate=.003 if epoch<24 else .0009
                p[k]-=rate*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.999**step))+1.e-8)
        log.append(round(float(np.mean(loss)),6))
    return dict(mu=mu,sd=sd,**p),log

def signature():
    files=['step_vector/'+i for i in ('train.py','model.py','PLAN.md')]
    files+=['tracking/motion.py','tracking/attitude.py','compass/features.py',
            'heading_drift/train.py','heading_drift/arbiter.py','models/ipin2025/speed.npz']
    return {k:checksum(ROOT/k) for k in files}

def main():
    out=HERE/'weights.npz'
    if out.exists():raise FileExistsError('Fit in an independent worktree')
    verify(HERE/'train_lock.json',signature())
    jobs=list(inputs())
    assert len(jobs)==311
    rng=np.random.default_rng(SEED)
    with ProcessPoolExecutor(max_workers=3) as pool:
        items=list(pool.map(unpack,jobs))
    rows=[r for batch_rows in items for r in batch_rows]
    rng.shuffle(rows)
    info=dict(seed=SEED,sessions=len(jobs),used_sessions=sum(bool(v) for v in items),
              intervals=len(rows),by_source=dict(Counter(r[0] for r in rows)),
              transitions=sum(r[-1] for r in rows),frames=sum(len(r[1]) for r in rows))
    print(info,flush=True)
    w,log=train(rows)
    tmp=HERE/'weights.part'
    with tmp.open('wb') as f:np.savez_compressed(f,**w)
    tmp.replace(out)
    info.update(epoch_batch_error_mps=log,features=len(w['mu']),sha256=checksum(out))
    dump(HERE/'training.json',info)
    print('first and last train vector error',log[0],log[-1],flush=True)
if __name__=='__main__':main()
