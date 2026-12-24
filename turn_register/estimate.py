"""Robust calibration of the distance clock from training-only marker pairs."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from signal_match.score import seq,undirected
from . import cache,read,save,check,stamp


def version():
    return stamp('GEOMETRY.md estimate.py inputs.json ../signal_match/score.py')


def boundaries(f):
    return np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],np.arange(len(f)),0))


def window(v,gyro,lo,hi):
    def sum_over(x):
        u=np.r_[x.dtype.type(0),x.cumsum()]
        return u[hi]-u[lo]
    n=hi-lo
    check(np.all((n>0)&(lo>=0)&(hi<=len(v))),'Past windows')
    a=abs(v)
    length=sum_over(a)
    mean=length/n
    chord=abs(sum_over(v))
    # No pair is formed through the boundary of the interval.
    variation=np.r_[0.,abs(np.diff(v))]
    rot=(sum_over(variation)-variation[lo])/length.clip(.01)
    coherence=chord/length.clip(.01)
    sigma=np.sqrt(np.maximum(0.,sum_over(a*a)/n-mean**2))
    g=np.full_like(mean,float(gyro))
    x=np.column_stack([1.+0.*mean,mean,sigma,rot,coherence,g,g*mean,g*coherence])
    return x,length


def samples(w):
    m=w['mark']
    t=w['t']
    k=t.searchsorted(m[:,0],side='right')
    target=abs(np.diff(w['z']))
    use=(np.diff(m[:,3])==0)&(target>=1.5)&(target<=40.)&(np.diff(k)>=4)
    x,a=window(w['v'],w['gyro'],k[:-1][use],k[1:][use])
    keep=a>.5
    return x[keep],a[keep],target[use][keep]


def fit(rows):
    x,a,d,w=[np.concatenate(v) for v in zip(*[(x,a,d,np.ones(len(a))/max(1,len(a)))
                                               for x,a,d in rows],strict=True)]
    y=(d/a).clip(.45,1.55)
    w/=w.mean()
    beta=np.zeros(x.shape[1])
    beta[0]=1.
    for _ in range(12):
        weight=w*np.minimum(1.,.16/abs(y-x@beta).clip(.01))
        left=x.T*weight
        reg=np.diag([.01,4.,4.,4.,4.,4.,4.,4.])
        beta=np.linalg.solve(left@x+reg,left@y)
    check(np.isfinite(beta).all(),'Invalid calibration')
    return beta


def rate(x,beta):
    return (x@beta).clip(.62,1.35)


def clock(v,f,gyro,beta):
    hi=np.arange(len(v))+1
    lo=np.maximum(boundaries(f),hi-16)
    x,_=window(v,gyro,lo,hi)
    return abs(v)*rate(x,beta)


def main():
    check(read('inputs')['source']==cache.version(),'Changed input')
    src=version()
    rows=[]
    groups=[]
    idx=cache.site.ready()
    for s in cache.site.SITES:
        for w in cache.site.training(s,idx):
            rows.append(samples(w))
            groups.append((s,undirected(seq(w['mark']))))
    summary={}
    for s in cache.site.SITES:
        raw=[]
        adj=[]
        n=0
        for key in dict.fromkeys(groups):
            if key[0]!=s:
                continue
            n+=1
            beta=fit([r for r,k in zip(rows,groups,strict=True) if k!=key])
            for (x,a,d),k in zip(rows,groups,strict=True):
                if k==key:
                    raw.extend(abs(a-d))
                    adj.extend(abs(rate(x,beta)*a-d))
        summary[s]=dict(folds=n,links=len(raw),raw_mae=round(float(np.mean(raw)),5),
                        calibrated_mae=round(float(np.mean(adj)),5))
    check(version()==src and sum(a['folds'] for a in summary.values())==8 and len(rows)==25,
          'Unexpected folding')
    print('Held route chord diagnostics',summary,flush=True)
    save('distance',dict(source=src,walks=len(rows),sites=summary,beta=fit(rows).tolist()))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
