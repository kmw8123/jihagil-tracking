"""Follow-up C: short IMU history appended to the causal 1s estimator."""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from functools import lru_cache
import hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from carry_distance import train,sources,model,metrics


def contextual(x):
    # First 60 columns are the last second only. 6 signal types per statistic.
    idx=list(range(6,12))+list(range(24,30))+[base+k for base in range(30,60,6) for k in (0,3)]
    u=x[:,idx].astype(float)
    stop=np.arange(1,len(x)+1)
    start=np.maximum(0,stop-8)
    def mean(v):
        sums=np.vstack([np.zeros(v.shape[1]),v.cumsum(0)])
        return (sums[stop]-sums[start])/(stop-start)[:,None]
    avg=mean(u)
    sd=np.sqrt(np.maximum(0.,mean(u[:,:12]**2)-avg[:,:12]**2))
    return np.column_stack([x,avg,sd]).astype('f4')


@lru_cache(maxsize=1)
def weights():
    return json.loads((model.HERE/'history_weights.json').read_text(encoding='utf8'))


def distance(accgyro,ends):
    """Integer seconds after the first sample, up to the requested times only."""
    t=np.asarray(ends,float)
    if not len(t):return np.empty(0)
    if t.ndim!=1 or not np.all(np.isfinite(t)) or np.any(t<1) or np.any(t!=np.floor(t)):
        raise ValueError('Positive integer elapsed seconds required')
    grid=np.arange(1,int(t.max())+1)+accgyro[0,0]
    x=contextual(model.inputs(accgyro,grid))
    return model.predictions(x[t.astype(int)-1],weights(),'history').mean(0)


def transform(rows):
    return [(p,s,contextual(x),y) for p,s,x,y in rows]


def report(rows,key):
    states=weights()
    errors=[model.predictions(x,states,'history').astype(float)-y[None,:] for _,_,x,y in rows]
    groups={'all':range(len(rows))}
    for place in ('hand','pocket'):
        groups[place]=[i for i,r in enumerate(rows) if r[0]==place]
        for pace in ('normal','fast') if key!='ox_transfer' else ('walking','running'):
            idx=[i for i,r in enumerate(rows) if r[:2]==(place,pace)]
            if idx:groups[place+'_'+pace]=idx
    results={}
    for tag,idx in groups.items():
        residual=[errors[i].mean(0) for i in idx]
        results[tag]=dict(sessions=len(idx),ensemble={str(k):metrics.decompose(residual,k) for k in (1,10,30)},
            seed_mae_30=[metrics.decompose([errors[i][j] for i in idx],30).get('mae')
                         for j in range(len(train.SEEDS))])
    return results


def main():
    rows,subjects,seen=sources.wudataset('train')
    rows=transform(rows)
    x=np.vstack([r[2] for r in rows])
    mu=x.mean(axis=0,dtype='f8')
    sd=x.std(axis=0,dtype='f8').clip(min=1e-4)
    batch=train.pack(rows,mu,sd)
    state=dict(mean=mu.tolist(),std=sd.tolist(),
               history=[train.fit(batch,n,'per_second') for n in train.SEEDS])
    train.save('history_weights.json',state)
    weights.cache_clear()
    result=dict(train_seconds=len(x),num_features=len(mu),seeds=list(train.SEEDS))
    dev,people,parts=sources.wudataset('development')
    if subjects&people or seen&parts:raise ValueError('Overlapping splits')
    for key,group in [('training_fit',rows),('wu_development',transform(dev)),('ox_transfer',transform(sources.oxford()))]:
        result[key]=report(group,key)
        print(key,[round(r['mae'],4) for r in result[key]['all']['ensemble'].values()],flush=True)
    train.save('history_results.json',result)
    train.save('history_lock.json',{f:hashlib.sha256((model.HERE/f).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        for f in ('history.py','HISTORY_PLAN.md','history_weights.json','history_results.json','lock.json')})


if __name__=='__main__':main()
