"""Train paired rankers on disjoint survey and query sessions within IPIN training."""
from collections import Counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingRegressor
from stride_field.train import aligned,xy,split_indices,sessions,hashes,train_fixes
from .collect import OUT,HERE,YEARS,hashfile,pm,local,prepared,get,manifest,read,save,signature as sensors
from .pattern import spatial,encode,query,stack,pick

ARMS=('power','turn')
MODEL=OUT/'rankers.joblib'


def signature():
    return dict(fields=sensors(),base=hashes(),**{k:hashfile(HERE/(k+'.py')) for k in ('pattern','train')})


def example(d,y,obs):
    v=d['active']
    t=d['t']
    f=d['prior'][:,2]
    fw=spatial(v,f,obs)
    backward=spatial(np.r_[0j,-v[:0:-1]],f[::-1],pick(obs,slice(None,None,-1)))
    bw=pick(backward,slice(None,None,-1))
    _,loc,ok,w,dt,_=aligned(dict(d,v=v),y)
    i=t.searchsorted(y[1:,0],side='right')-1
    valid=(i>=0)&(y[1:,0]-t[i]<=.501)&(f[i]==y[1:,3])
    i=i[valid]
    x=xy(y[1:][valid],d['origin'])
    z=x[:,0]+1j*x[:,1]
    eligible=ok&(dt<=7.)&(f==loc[:,2])&(np.arange(len(f))%2==0)
    eligible[i]=True
    p=loc[:,0]+1j*loc[:,1]
    p[i]=z
    w[i]=1.
    bank=[]
    for k,r in enumerate((fw,bw)):
        use=eligible&r['ready']
        bank.append(dict(pick(r,use),z=p[use],weight=w[use],mirror=np.full(use.sum(),k)))
    return stack(bank),pick(fw,i),z


def name(year):
    if year not in YEARS:
        raise ValueError('Invalid venue')
    return OUT/f'atlas-{year}.npz'


def build(year,obs,data):
    labels=list(train_fixes(year))
    rows=[]
    for i,y in enumerate(labels):
        job=(year,'train',i)
        rows.append(example(get(job,data),y,local(job,obs)))
    ref=stack([r[0] for r in rows])
    np.savez(name(year),**ref)
    stats=dict(walks=len(rows),labels=sum(len(y)-1 for y in labels),points=len(ref['z']),
               atlas=hashfile(name(year)),counts={})
    blocks={}
    for label,split in (('route',split_indices),('session',sessions)):
        seen=set()
        for _,bank_ids,ids in split(labels):
            if set(bank_ids)&set(ids) or seen&set(ids) or len(ids)+len(bank_ids)!=len(rows):
                raise ValueError('Training overlap')
            seen.update(ids)
            bank=stack([rows[j][0] for j in bank_ids])
            q=stack([rows[j][1] for j in ids])
            z=np.concatenate([rows[j][2] for j in ids])
            for key in ARMS:
                model=label+'_'+key
                angles=key=='turn'
                p,ok,x=query(encode(q) if angles else q,encode(bank) if angles else bank,angles)
                dist=abs(p-z[:,None])
                reward=np.exp(-.5*(dist/3.)**2)
                blocks.setdefault(model,[]).append((x[ok],reward[ok]))
                stats['counts'].setdefault(model,Counter()).update(
                    labels=len(z),pairs=int(ok.sum()),possible=int(((dist<=5.)&ok).any(1).sum()))
        if len(seen)!=len(labels):
            raise ValueError('Missing training query')
    return blocks,stats


def trained():
    m=read('training')
    if m['source']!=signature() or hashfile(MODEL)!=m['weights']:
        raise ValueError('Stale model')
    return m,joblib.load(MODEL)


def survey(year,meta):
    if hashfile(name(year))!=meta['sites'][year]['atlas']:
        raise ValueError('Changed survey')
    return pm.load(name(year))


def main():
    obs=prepared()
    data=manifest()
    training=dict(source=signature(),sites={},features={})
    blocks={}
    for year in YEARS:
        xy,stats=build(year,obs,data)
        training['sites'][year]=stats
        print(year,stats['points'],stats['counts'],flush=True)
        for key,val in xy.items():
            blocks.setdefault(key,[]).extend(val)
    models={}
    for key,samples in blocks.items():
        x,y=(np.concatenate(parts) for parts in zip(*samples))
        if not np.isfinite(x).all():
            raise ValueError('Missing model input')
        models[key]=HistGradientBoostingRegressor(learning_rate=.085,max_leaf_nodes=15,
            max_iter=75,min_samples_leaf=55,l2_regularization=3.,
            early_stopping=False,random_state=42831).fit(x,y)
        training['features'][key]=x.shape[1]
        print(key,x.shape,flush=True)
    if (sum(m['walks'] for m in training['sites'].values())!=311 or
            sum(m['labels'] for m in training['sites'].values())!=4032 or signature()!=training['source']):
        raise ValueError('Data or code changed')
    joblib.dump(models,MODEL,compress=3)
    training['weights']=hashfile(MODEL)
    save('training',training)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
