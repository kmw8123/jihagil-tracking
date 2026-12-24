"""Compare the upstream floor and the upper bound from 20 grid observations."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .audit import HERE,source,check,read,load_pair,aligned


def stamp():
    names=('reference.py','aggregate.json','../corridor_posterior/audit.py')
    return {**source(),**{k:sha256((HERE/k).read_bytes()).hexdigest() for k in names}}


def exchange(a,b,s,r,valid):
    check(a.shape==b.shape==s.shape==r.shape==valid.shape and a.ndim==1 and
          all(x.dtype==np.bool_ for x in (s,r,valid)) and ((~s&~r)|valid).all(),'Invalid floor overlap')
    count=lambda x:int(np.count_nonzero(x))
    stats=Counter(n=len(a),old=count(s),ref=count(r),gained=count(~s&r),lost=count(s&~r),
                  unresolved=count(~valid))
    for name,d in (('base',a),('graph',b),('either',np.minimum(a,b))):
        good=(d<=5)&valid
        stats[name+'_before']=count(good&s)
        stats[name+'_after']=count(good&r)
        stats[name+'_gain']=count(good&~s&r)
        stats[name+'_loss']=count(good&s&~r)
    return stats


def prepare():
    from corridor_posterior import inputs, audit as grid
    pairs,_=load_pair()
    rows={}
    index=inputs.ready()
    for s,i,d in inputs.rows('external',index):
        t,a,b,origin,gyro=pairs[s,i]
        np.testing.assert_array_equal(a,d['base'])
        r=d['reference']
        v=d['v']
        ok,first=grid.ranges(d)
        u=np.cumsum(np.where(np.isfinite(v),v,0j))
        rows[s,i]=(t,a,b,r,origin,gyro,d,ok,first,u)
    check(set(rows)==set(pairs) and index==inputs.ready(),'Incomplete reference cache')
    return rows


def main():
    from corridor_posterior import audit as grid
    from route_transfer import evaluate as ev
    from tracking.train import xy
    sig=stamp()
    original=read('aggregate.json')
    check(source()==original['source'],'Stale comparison')
    rows=prepare()
    totals={}
    for (s,i),(t,a,b,r,origin,gyro,d,ok,first,u) in rows.items():
        y=ev.truth(s,i)
        left,right,_=aligned(t,a,b,origin,y,ev.evaluate)
        ix=t.searchsorted(y[1:,0],side='right')-1
        valid=np.isfinite(left[:,0])
        current=left[:,1]==1
        ref=(r[ix]==y[1:,3])&valid
        z=xy(y[1:],origin)
        xy_hit=np.minimum(left[:,0],right[:,0])<=5.
        change=left[:,2]==1
        avail=np.zeros((len(ix),3),bool)
        keys=('latest','eight','twenty')
        for j,k in enumerate(ix):
            if current[j] and not xy_hit[j]:
                c=grid.coverage(d,ok,first,u,k,complex(*z[j]))
                avail[j]=[bool(c[name]) for name in keys]
        for name,sel in [('all',True),('gyro',gyro),('no_gyro',not gyro),('CAR',s=='CAR'),
                         ('other',s!='CAR'),('change',change),('stable',~change)]:
            mask=np.broadcast_to(sel,(len(ix),))
            z0=exchange(left[mask,0],right[mask,0],current[mask],ref[mask],valid[mask])
            z0['different']=int((mask&valid&(a[ix,2]!=r[ix])).sum())
            for key,cov in zip(keys,avail.T,strict=True):
                z0[key+'_extra']=int(cov[mask].sum())
                z0[key+'_bound']=z0['either_before']+z0[key+'_extra']
            totals.setdefault(name,Counter()).update(z0)
    for name,c in totals.items():
        prior=original['groups'][name]['5']
        check(c['old']==prior['floor'] and c['either_before']==prior['hit_pair']['either']
              and c['latest_bound']<=c['eight_bound']<=c['twenty_bound']<=c['old'],'Bound integrity')
        for k in ('base','graph','either'):
            check(c[k+'_before']+c[k+'_gain']-c[k+'_loss']==c[k+'_after'],'Switch accounting')
    check(stamp()==sig,'Changed inputs')
    doc=dict(source=sig,groups=totals)
    p=HERE/'reference.json'
    if p.exists():
        check(doc==read(p.name),'Reference changed')
    else:
        with p.open('x',encoding='utf8',newline='\n') as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write('\n')
    print(totals['all'])
    for k,v in totals.items():
        print(k,v['old'],v['ref'],v['different'],v['base_after'],v['graph_after'],v['twenty_bound'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
