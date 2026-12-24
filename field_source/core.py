"""Frozen trajectories and retrospective stage counts. No marker inputs to replay."""
from collections import Counter
import numpy as np
from field_timing import proxy

NAMES=('prior','registered','positive','top3','top1','isolated','steer','smooth')


def check(ok,message):
    if not ok:
        raise ValueError(message)


def replay(d,pts,p,n):
    check(set(d)=={'t','prior','start','ref','active'},'Unexpected model input')
    q=dict(start=d['start'],ref=d['ref'],t=d['t'][:n],v=d['active'][:n],prior=d['prior'][:n])
    p=p[:n]
    check(pts.ndim==2 and pts.shape[1]==3 and p.shape==(n,len(pts)) and
          np.isfinite(pts).all() and np.isfinite(p).all() and (p>=0).all() and
          not np.isinf(q['prior']).any(),'Malformed candidates')
    target=proxy.isolated(q,pts,p)
    middle=proxy.steer(q,target,'adaptive')
    screen=proxy.smooth(q,middle)
    for a in (middle,screen):
        level=np.where(np.isfinite(q['prior']).all(1),q['prior'][:,2],np.nan)
        check(np.array_equal(a[:,2],level,equal_nan=True),'Floor changed')
    z=lambda a:a[:,0]+1j*a[:,1]
    return np.column_stack([z(q['prior']),target,z(middle),z(screen)])


def judge(t,floors,view,pts,p,times,level,truth):
    j=t.searchsorted(times,side='right')-1
    n=len(j)
    check(n and times.shape==truth.shape==level.shape==(n,) and (j>=0).all() and
          (times-t[j]<=.501).all() and (np.diff(times)>0).all(),'Marker timing')
    pred=floors[j]
    same=pred==level
    close=abs(pts[:,0]+1j*pts[:,1]-truth[:,None])<=5.
    covered=close&(pts[:,2]==level[:,None])
    q=np.where(pts[:,2]==pred[:,None],p[j],0.)
    ok=(q>0)&covered
    order=np.argsort(-q,axis=1,kind='stable')
    rank=np.take_along_axis(ok,order,axis=1)
    ready=(abs(view[j]-truth[:,None])<=5.)&same[:,None]
    masks=dict(prior=ready[:,0],registered=same&covered.any(1),positive=ok.any(1),
               top3=rank[:,:3].any(1),top1=rank[:,0],
               isolated=ready[:,1],steer=ready[:,2],smooth=ready[:,3])
    num=lambda a:int(np.count_nonzero(a))
    result=Counter(walks=1,ticks=len(t),n=n,same=num(same),physical=num(covered.any(1)),
                   silent=num(same&~(q>0).any(1)),zero_row=num(~(p[j]>0).any(1)))
    for name,hit in masks.items():
        result[name]=num(hit)
    for a,b in (('prior','isolated'),('top3','isolated'),('isolated','steer'),('steer','smooth'),
                ('prior','smooth')):
        result[a+'_'+b+'_gain']=num(~masks[a]&masks[b])
        result[a+'_'+b+'_loss']=num(masks[a]&~masks[b])
    lost=masks['prior']&~masks['smooth']
    wrong=same&~masks['prior']
    for name,mask in [('lost',lost),('wrong',wrong),('won',wrong&masks['smooth'])]:
        result[name+'_n']=num(mask)
        for stage in NAMES:
            result[name+'_'+stage]=num(mask&masks[stage])
    explain(result)
    return result


def explain(c):
    check(c['top1']<=c['top3']<=c['positive']<=c['registered']<=c['same']<=c['n']
          and c['registered']<=c['physical']<=c['n'] and c['lost_n']==c['prior_smooth_loss']
          and c['wrong_n']==c['same']-c['prior'] and c['won_n']==c['prior_smooth_gain']
          and c['smooth']==c['prior']-c['lost_n']+c['won_n'],'Integrity')
    for a,b in (('prior','isolated'),('top3','isolated'),('isolated','steer'),('steer','smooth')):
        check(c[a]-c[a+'_'+b+'_loss']+c[a+'_'+b+'_gain']==c[b],'Transition counts')
