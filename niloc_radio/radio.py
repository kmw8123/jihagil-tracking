"""Signal-only training pairs. Every query is compared to a different site survey walk."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from . import scans, SITES


def dense(scans_,keys):
    a=np.zeros((len(scans_),len(keys)),dtype=np.float32)
    for j,r in enumerate(scans_):
        for key,db in r.values.items():
            if key in keys:
                a[j,keys[key]]=min(60.,max(1.,db+90.))
    return a


def search(a,b,block=None):
    # Cosine, missing/extra AP energy and matched strength differences.
    x,y=(a>0).astype('f'),(b>0).astype('f')
    c=x@y.T
    ab=a@b.T
    aa=np.sum(a*a,1)[:,None]
    bb=np.sum(b*b,1)[None,:]
    ca=(a*a)@y.T
    cb=x@(b*b).T
    u=x.sum(1)[:,None]
    v=y.sum(1)[None,:]
    overlap=c/np.maximum(u+v-c,1.)
    cosine=ab/np.sqrt(np.maximum(aa*bb,1.))
    common=np.sqrt(np.maximum(0.,ca+cb-2.*ab)/np.maximum(c,1.))
    l2=np.sqrt(np.maximum(0.,aa+bb-2.*ab)/np.maximum(u+v-c,1.))
    similarity=cosine+.25*overlap-.014*l2
    score=np.where((c>=3)&(cosine>.08),similarity,-10.)
    if block is not None:
        score[:,block]=-10.
    k=min(28,len(b))
    indices=np.argsort(-score,axis=1,kind='stable')[:,:k]
    ii=np.arange(len(a))[:,None]
    def take(val):
        return np.broadcast_to(val,c.shape)[ii,indices]
    ranking=take(score)
    valid=ranking>-9.
    common_cos=ab/np.sqrt(np.maximum(ca*cb,1.))
    feature=np.stack([take(val) for val in (c,u,v,overlap,cosine,common,l2,common_cos,
              ca/aa.clip(1),cb/bb.clip(1),similarity,(aa+bb)/np.maximum(u+v,1.))]
              +[ranking-ranking[:,:1],np.broadcast_to(ranking[:,:1],ranking.shape)],axis=2)
    return indices,feature,valid


def prepare(rows):
    maps={}
    for site in SITES:
        cases=[(s,k) for s,k,_ in rows if s==site]
        records=[]
        coords=[]
        groups=[]
        for j,(s,k) in enumerate(cases):
            obs=[r for r in scans.load(s,k) if len(r.values)>=3]
            if not obs:
                continue
            refs=scans.survey(s,k,obs)
            records.extend(obs)
            coords.extend(refs)
            groups.extend([j]*len(refs))
        frequencies=Counter(key for r in records for key in r.values)
        keys={k:j for j,k in enumerate(sorted(k for k,n in frequencies.items() if n>1))}
        maps[site]=dict(signal=dense(records,keys),pos=np.array(coords),keys=keys,
                        group=np.array(groups),visits=len(cases))
    return maps


def fit(maps):
    features=[]
    distance=[]
    stats={}
    for site,m in maps.items():
        x=m['signal']
        z=m['pos']
        steps=0
        close=0
        for group in np.unique(m['group']):
            own=m['group']==group
            ix,values,ok=search(x[own],x,own)
            if np.any(own[ix[ok]]):
                raise ValueError('Query matched itself')
            d=abs(z[ix]-z[own,None])[ok]
            features.append(values[ok])
            distance.append(d)
            steps+=len(d)
            close+=int((d<=5).sum())
        stats[site]=dict(walks=m['visits'],usable=len(np.unique(m['group'])),points=len(x),
                         pairs=steps,near=close)
    a=np.vstack(features)
    d=np.concatenate(distance)
    if not np.isfinite(a).all() or not np.isfinite(d).all():
        raise ValueError('Training row mismatch')
    y=.6*np.exp(-.5*(d/3.5)**2)+.4*(d<=5.)
    net=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=12,min_samples_leaf=90,
          learning_rate=.07,l2_regularization=5.,early_stopping=False,random_state=719).fit(a,y)
    return net,stats


def predict(m,net,obs):
    ix,feat,good=search(dense(obs,m['keys']),m['signal'])
    q=np.zeros_like(feat[:,:,0],dtype=float)
    if good.any():
        q[good]=net.predict(feat[good]).clip(.005,1.)
    return m['pos'][ix],q
