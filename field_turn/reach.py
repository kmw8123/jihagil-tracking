"""Post hoc reachability. No part of this module feeds the controller or training."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool import score
from track_pool.score import ctl,verified,fit,MODES
from . import evaluate,near,predict
from .collect import HERE,read,save,manifest,get,pm,hashfile


def signature():
    return dict(eval=evaluate.signature(),near=near.signature(),reach=hashfile(HERE/'reach.py'))


def count(views,w,q,f,i,arms):
    s=views['baseline']
    t=np.arange(len(s))
    same=s[i,2]==f
    p=ctl.pos(s)
    dist=abs(p[i]-q)
    any_view=same&np.logical_or.reduce([abs(ctl.pos(v)[i]-q)<=5. for v in views.values()])
    # Elapsed time, layer continuity and the prior display bound opportunities.
    # A forced change is hypothetical. We never move the replay to a true position.
    valid=(w['level']==s[:,2])&~w['take']
    reset=~valid[1:]|~valid[:-1]|(s[1:,2]!=s[:-1,2])
    start=np.maximum.accumulate(np.where(np.r_[True,reset],t,0))
    lag=np.arange(41)
    j=(i[:,None]-lag).clip(0)
    permitted=(i[:,None]>=lag)&(j>=start[i,None])&valid[i,None]
    reachable=permitted&(abs(p[j]-q[:,None])<=5.+lag*1.5)
    motion=np.cumsum(w['active'])
    moved=motion[i,None]-motion[j]
    reference=q[:,None,None]
    possible={}
    top={}
    for key,a in arms.items():
        ok=(a['route'][j]>0.)&(a['level'][j][:,:,None]==f[:,None,None])
        z=a['z'][j]+moved[:,:,None]
        good=ok&reachable[:,:,None]&(abs(z-reference)<=5.)
        possible[key]=good.any(2)
        top[key]=np.take_along_axis(good,a['route'][j].argmax(2)[:,:,None],2)[:,:,0]
    all_candidates=np.logical_or.reduce(list(possible.values()))
    prior=possible['original']|possible['relative']
    out={}
    for k,mask in [('errors',same&(dist>5.)),('far',same&(dist>=10.))]:
        c=Counter(count=int(mask.sum()),other_view=int((any_view&mask).sum()))
        for name,ages in [('now',lag==0),('past1to3',(lag>=2)&(lag<=6)),
                         ('past4to12',(lag>=8)&(lag<=24)),('past13to20',lag>=26),('whole',lag>=0)]:
            def exists(a):
                return a[:,ages].any(1)&mask
            for method,x in [('reachable',reachable),('all',all_candidates),('previous',prior),
                             ('turn',possible['turn']),('top',top['turn'])]:
                c[name+'_'+method]=int(exists(x).sum())
            c[name+'_new']=int((exists(possible['turn'])&~exists(prior)).sum())
        out[k]=c
    return out


def main():
    meta=read('evaluation')
    matches=predict.matches()
    sig=signature()
    if meta['source']!=evaluate.signature():
        raise ValueError('Changed replay')
    controls=ctl.load_control()
    rel,_=score.verified_matches()
    _,old=ctl.setup()
    files=manifest()
    total={m:{} for m in MODES}
    for job in pm.jobs():
        d=get(job,files)
        arms={a:verified(predict.path(job,a),matches['files']) for a in predict.ARMS}
        arms.update(original=ctl.prediction(job,old),relative=verified(fit.path(job),rel))
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,q=pm.clock(d,y)
        for m in MODES:
            views=verified(evaluate.path(job,m),meta['files'])
            w=verified(ctl.path(job,m),controls)
            counts=count(views,w,q,y[1:,3],i,arms)
            for k,c in counts.items():
                total[m].setdefault(k,Counter()).update(c)
    for m,counts in total.items():
        d=meta['modes'][m]
        if counts['errors']['count']!=d['scores']['baseline']['wrong_xy_only']:
            raise ValueError('Different baseline')
        for group,c in counts.items():
            if c['now_reachable'] or c['whole_all']>c['count']:
                raise ValueError('Invalid opportunity')
        print(m,'errors',counts['errors']['count'],'alternatives',counts['errors']['other_view'],
              'ever',counts['errors']['whole_all'],flush=True)
    if sig!=signature():
        raise ValueError('Source changed')
    save('reach',dict(source=sig,modes=total))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
