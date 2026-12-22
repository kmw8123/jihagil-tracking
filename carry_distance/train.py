"""Fixed architecture and paired optimizer runs. No held-out evaluation reader."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from carry_distance import model,sources
from carry_distance.metrics import report
import numpy as np

SEEDS=(7201,7202,7203)


def objective(error,mask,method):
    """Return loss and its derivative with respect to per-second predictions."""
    if method not in model.NAMES:raise ValueError('Unknown method')
    n=mask.sum()
    if not n:raise ValueError('Empty batch')
    grad=np.where(mask,error,0.)
    loss=np.sum(grad*grad)
    if method=='multi_scale':
        for k in (10,30):
            complete=mask.reshape(-1,k).all(1)
            delta=error.reshape(-1,k).mean(1)*complete
            loss+=2*k*np.sum(delta*delta)
            grad.reshape(-1,k)[:]+=2*delta[:,None]
    return loss/(2*n),grad/n


def pack(rows,mu,sd):
    X=[];Y=[];M=[]
    for _,_,x,y in rows:
        z=np.clip((x-mu)/sd,-6,6)
        n=(-len(y))%30
        X.append(np.pad(z,((0,n),(0,0))))
        Y.append(np.pad(y,(0,n)))
        M.append(np.pad(np.ones(len(y),bool),(0,n)))
    return (np.vstack(X).reshape(-1,30,len(mu)).astype('f4'),
            np.concatenate(Y).reshape(-1,30).astype('f4'),
            np.concatenate(M).reshape(-1,30))


def fit(batch,seed,method):
    rng=np.random.default_rng(seed)
    X,Y,M=batch
    layers=[X.shape[-1],48,16,1]
    pars=[]
    for a,b in zip(layers,layers[1:]):
        pars.extend([rng.normal(0.,np.sqrt(2/(a+b)),size=(a,b)).astype('f4'),np.zeros(b,dtype='f4')])
    first=[np.zeros_like(p) for p in pars]
    second=[np.zeros_like(p) for p in pars]
    tick=0
    for epoch in range(24):
        order=rng.permutation(len(X))
        for off in range(0,len(order),8):
            pick=order[off:off+8]
            x=X[pick].reshape(-1,layers[0])
            a,b,c,d,e,f=pars
            h=np.maximum(x@a+b,0.)
            q=np.maximum(h@c+d,0.)
            error=(q@e+f).reshape(-1,30)-Y[pick]
            _,delta=objective(error,M[pick],method)
            dy=delta.reshape(-1,1).astype('f4')
            dq=(dy@e.T)*(q>0)
            dh=(dq@c.T)*(h>0)
            grad=[x.T@dh, dh.sum(0), h.T@dq,dq.sum(0),q.T@dy,dy.sum(0)]
            tick+=1
            lr=.001 if epoch<18 else .0003
            for p,m,v,g in zip(pars,first,second,grad):
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*(g*g)
                p-=lr*(m/(1.-.9**tick))/(np.sqrt(v/(1.-.999**tick))+1e-8)
    return [p.astype(float).round(8).tolist() for p in pars]


def save(name,obj):
    (model.HERE/name).write_text(json.dumps(obj,indent=2 if name!='weights.json' else None,
        allow_nan=False,separators=(',',':') if name=='weights.json' else None)+'\n',encoding='utf8',newline='\n')


def main():
    train,people,seen=sources.wudataset('train')
    x=np.vstack([r[2] for r in train])
    mu=x.mean(0,dtype='f8')
    sd=x.std(0,dtype='f8').clip(min=1e-4)
    state=dict(mean=mu.tolist(),std=sd.tolist())
    batch=pack(train,mu,sd)
    print('Train',len(train),len(x),flush=True)
    for name in model.NAMES:
        state[name]=[fit(batch,n,name) for n in SEEDS]
        print(name,'trained',flush=True)
    save('weights.json',state)
    model.weights.cache_clear()
    dev,held,blocks=sources.wudataset('development')
    if people&held or seen&blocks:raise ValueError('Cross-split overlap')
    ox=sources.oxford()
    result=dict(seed=list(SEEDS),numpy=np.__version__,train=dict(people=len(people),sessions=len(train),
        seconds=len(x),blocks10=sum(len(r[-1])//10 for r in train),
        blocks30=sum(len(r[-1])//30 for r in train)),development_people=len(held),
        shared_people=0,shared_aligned_blocks=0)
    for key,rows in [('training_fit',train),('wu_development',dev),('ox_transfer',ox)]:
        result[key]=report(rows,model.weights(),key)
        print(key,[(n,[round(stats['mae'],4) for stats in result[key]['all'][n]['ensemble'].values()])
                      for n in model.NAMES],flush=True)
    save('results.json',result)
    files=('model.py','sources.py','train.py','metrics.py','PLAN.md','results.json','weights.json')
    save('lock.json',{f:hashlib.sha256((model.HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
                      for f in files})

if __name__=='__main__':main()
