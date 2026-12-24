"""Only this scoring process reads post-launch labels. No feedback to prediction."""
from collections import Counter,defaultdict
import numpy as np
from tracking.filter import xy
from route_transfer import evaluate as ev
from corridor_posterior import evaluate as metrics
from . import replay,model,stamp,check,save


def version():
    return stamp('evaluate.py freeze.json ../corridor_posterior/evaluate.py ../yaw_anchor/evaluate.py '
                 '../tracking/filter.py ../tracking/evaluate.py ../route_transfer/evaluate.py '
                 '../signal_match/score.py ../route_transfer/site17.py ../floor_atlas/conditional.py')


def details(t,b,y,origin,scans):
    e=ev.evaluate(t,b,y,origin)
    loc=xy(y,origin)
    z=loc[:,0]+1j*loc[:,1]
    step=np.diff(z)
    ix=t.searchsorted(y[1:,0],side='right')-1
    f=y[1:,3]
    q=b[:,0]+1j*b[:,1]
    failure=(e[:,0]>10.)&(e[:,1]==1.)
    hit=(e[:,0]<=5.)&(e[:,1]==1.)
    errors=(q[ix]-z[1:])*step.conj()/abs(step).clip(.01)
    axis=(e[:,2]==0)&(abs(step)>=2.)
    lateral=axis&(abs(errors.imag)>abs(errors.real))
    ahead=axis&~lateral&(errors.real>0.)
    behind=axis&~lateral&~ahead
    def match(sign):
        limit=np.r_[ix[1:]-1,len(t)-1] if sign==1 else np.r_[0,ix[:-1]+1]
        active=failure.copy()
        found=np.zeros(len(ix),bool)
        for k in range(1,21):
            j=ix+sign*k
            active&=(limit-j)*sign>=0
            j=j.clip(0,len(t)-1)
            active&=(b[j,2]==f)&np.isfinite(q[j])&(abs(t[j]-t[ix])<=10.001)
            found|=active&(abs(q[j]-z[1:])<=5.)
        return found
    before,after=match(-1),match(1)
    prior=np.r_[False,failure[:-1]]&(e[:,2]==0.)
    prevok=np.r_[True,hit[:-1]]
    stale=t[ix]-np.r_[-np.inf,scans][scans.searchsorted(t[ix],side='right')]>5.
    flags=dict(behind=behind,ahead=ahead,sideways=lateral,unclear=~axis,
               earlier=before&~after,later=after&~before,both=before&after,neither=~before&~after,
               repeated=prior,from_hit=prevok,stale=stale)
    out=Counter(points=len(hit),hits=int(hit.sum()),over10=int(failure.sum()),gap=int(stale.sum()))
    out.update({k:int((v&failure).sum()) for k,v in flags.items()})
    return out,hit,failure


def audit(data):
    site=replay.cache.site
    idx=site.ready()
    totals=defaultdict(lambda:defaultdict(Counter))
    for s,i,d,paths in data:
        y=ev.truth(s,i)
        w=site.load(s,site.codes(s,'validation')[i],idx)
        scans=np.unique(w['time'][(w['age']<=5.)&(w['kind']==0)])
        for k in model.ARMS:
            c,hit,bad=details(d['t'],paths[k],y,d['origin'],scans)
            if k=='previous':
                orig=bad
            c.update(recovered=int((orig&hit).sum()),reduced=int((orig&~bad&~hit).sum()),
                     introduced=int((bad&~orig).sum()))
            for g in ('all',s,'gyro' if d['gyro'] else 'no_gyro'):
                totals[g][k].update(c)
    return totals


def run():
    src=version()
    data=list(replay.frozen())
    result=metrics.compare(data)
    metrics.report('external',result)
    report=audit(data)
    for g,x in report.items():
        print(g,[(k,v['over10'],v['recovered'],v['introduced'],v['hits']) for k,v in x.items()])
    print(report['all']['previous'])
    check(version()==src and report['all']['previous']['over10']==33,'Reference')
    save('scores',dict(source=src,scores=result,audit=report))


if __name__=='__main__':
    run()
