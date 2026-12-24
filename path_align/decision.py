"""Audit what happens between a valid recommendation and a bounded display."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
import sys
from . import evaluate as e,model as m,stamp,save,read,check

STEPS=('absent','wrong_selection','score_rejected','not_confirmed','limited','recovered')


def stages(d,v,choice,cut,screen):
    p,q,_=choice
    accepted=(q>cut)
    use=accepted&np.r_[False,accepted[:-1]&(abs(p[1:]-p[:-1]-v[1:])<=3.)]
    use&=np.arange(len(v))>d['begin']
    instant=np.where(use,p,d['z'])
    raw=np.where(np.isfinite(q),p,d['z'])
    return dict(base=d['base'],screen=m.coord(screen),z=d['z'],pick=raw,
                allowed=accepted,use=use,instant=instant,points=d['points'][:,1:])


def replay(mode):
    wts=read('weights')
    data=[]
    for (s,i,w),(site,j,a,_,base,origin,_) in zip(e.cache.walks(mode),e.prepare.inputs(mode),strict=True):
        check((site,j)==(s,i),'Wrong forecast order')
        np.testing.assert_array_equal(base,w['base'])
        d=m.features(*e.fit.args(w,a,len(w['t'])))
        q=m.choices(d,lambda x:e.trees.predict(wts['model'],x))['joint']
        screen,n=m.display(d,w['v'],q,wts['threshold'])
        trace=stages(d,w['v'],q,wts['threshold'],screen)
        check(int(trace['use'].sum())==n,'Different confirmations')
        data.append((s,i,w['t'],origin,trace))
    return data


def classify(d,j,truth,floor):
    out=Counter()
    for k,target,f in zip(j,truth,floor,strict=True):
        if d['base'][k,2]!=f:
            out.update(floor_failed=1)
            continue
        old=abs(d['z'][k]-target)
        after=abs(d['screen'][k]-target)
        raw=abs(d['pick'][k]-target)
        possible=(abs(d['points'][k]-target)<=5.).any()
        yes=d['use'][k]
        unrestricted=abs(d['instant'][k]-target)
        out.update(same=1,before=int(old<=5.),after=int(after<=5.),
                   teleport_gain=int(old>5. and unrestricted<=5.),
                   teleport_loss=int(old<=5. and unrestricted>5.))
        if old>5.:
            reason=('recovered' if after<=5. else 'absent' if not possible else
                    'wrong_selection' if raw>5. else 'score_rejected' if not d['allowed'][k] else
                    'not_confirmed' if not yes else 'limited')
            out.update([reason])
            if after>5.:
                out.update(closer=int(after<old-.01),further=int(after>old+.01))
        elif after>5.:
            out.update(lost=1,near_boundary=int(old>4.),lost_on_release=int(not yes),
                       lost_with_wrong_target=int(yes and raw>5.),
                       lost_with_right_target=int(yes and raw<=5.))
    for k in STEPS+('lost','lost_on_release','lost_with_wrong_target','lost_with_right_target'):
        out[k]+=0
    return out


def main(mode):
    check(mode in ('research','none'),'Comparisons')
    def version():
        return e.version(mode)|stamp('decision.py result-'+mode+'.json')
    src=version()
    paths=replay(mode)
    groups={k:Counter() for k in ('all','multi','single')}
    for s,i,t,origin,d in paths:
        y=e.ev.truth(s,i)
        z=e.xy(y[1:],origin)
        j=t.searchsorted(y[1:,0],side='right')-1
        c=classify(d,j,z[:,0]+1j*z[:,1],y[1:,3])
        tag='multi' if np.any(np.diff(y[:,3])!=0) else 'single'
        groups[tag].update(c)
        groups['all'].update(c)
    check(len(paths)==63 and src==version(),'Changed replay')
    result=read('result-'+mode)
    for k,c in groups.items():
        ref=result['diagnosis'][k]
        check((c['recovered'],c['lost'],sum(c[x] for x in STEPS))==
              (ref['shown'],ref['lost'],ref['same_wrong']),'Decision totals')
    save('decision-'+mode,dict(source=src,mode=mode,groups=groups))
    print(mode,dict(groups['multi']),dict(groups['all']),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
