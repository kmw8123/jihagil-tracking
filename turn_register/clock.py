"""Online response-delay selection from demeaned motion, without any marker data."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from temporal_vote import replay as current
from corridor_posterior import inputs,evaluate as ev
from route_evidence.motion import follow
from . import backtest,cache,delay,pace,estimate,stamp,read,check,save

ARMS=('previous','inertial','vector','speed')


def version():
    return stamp('CLOCK.md clock.py backtest.json backtest.py pace.py pace-scores.json '
             '../corridor_posterior/evaluate.py ../temporal_vote/replay.py ../route_evidence/motion.py')


def coefficients(v,b,speed=False):
    i=np.arange(len(v))
    level=b[:,2]
    start=estimate.boundaries(level)
    z=b[:,0]+1j*b[:,1]
    u=v.cumsum()
    dx=np.where(np.isfinite(z),z-z[np.maximum(start,i-3)],0j)
    du=u-u[np.maximum(start,i-3)]
    if speed:
        dx=abs(dx)
        du=abs(du)
    def average(y,n):
        first=np.maximum(i-n+1,start)
        s=np.r_[y.dtype.type(0),np.cumsum(y)]
        return (s[i+1]-s[first])/(i-first+1)
    lo=np.maximum(i-59,start+9)
    n=i-lo+1
    def moment(y):
        s=np.r_[y.dtype.type(0),np.cumsum(y)]
        return (s[i+1]-s[np.minimum(lo,i+1)])/n.clip(1)
    centre=moment(dx)
    spread=(moment(abs(dx)**2)-abs(centre)**2).clip(0.)
    corr=[]
    for lag in range(7):
        y=du[np.maximum(i-lag,0)]
        mean=moment(y)
        var=(moment(abs(y)**2)-abs(mean)**2).clip(0.)
        cov=moment(dx*y.conj())-centre*mean.conj()
        r=(cov.real if speed else abs(cov))/np.sqrt(((var+.02)*(spread+.02)).clip(.0004))
        corr.append(np.round(r,6))
    c=np.column_stack(corr)
    k=c.argmax(1)
    highest=c[i,k]
    clip=lambda a:np.clip(a,0.,1.)
    signal=clip((highest-.25)/.30)*clip((highest-c[:,0]-.035)/.10)*clip(k/2.)
    return average(signal*(n>=16),10).clip(0.,1.)


def apply(b,v):
    check(np.isfinite(v).all(),'Missing displacement')
    out={'previous':b}
    a=pace.offsets(b,v)['inertial']
    a*=np.minimum(1.,2.4/abs(a).clip(.01))
    for k in ARMS[1:]:
        w=np.ones(len(b)) if k=='inertial' else coefficients(v,b,k=='speed')
        target=b.copy()
        target[:,0]+=w*a.real
        target[:,1]+=w*a.imag
        out[k]=follow(b,target,'heading')
    return out


def rows(key):
    if key=='external':
        for s,i,d,a in delay_rows():
            yield s,i,d['t'],d['origin'],a['previous'],d['v']
    else:
        for (s,i,d,p),(a,j,w) in zip(current.frozen(key),inputs.rows(key,inputs.ready()),strict=True):
            check((s,i)==(a,j),'Mismatched campaigns')
            np.testing.assert_array_equal(w['t'],d['t'])
            yield s,i,w['t'],w['origin'],p['cautious'],w['v']


def delay_rows():
    for (s,i,d),(a,j,_,views) in zip(cache.rows(),pace.frozen(),strict=True):
        check((s,i)==(a,j),'External order')
        yield s,i,d,views


def main():
    src=version()
    screens={}
    for key in ('research','external'):
        items=[]
        for s,i,t,o,b,v in rows(key):
            n=len(v)//2
            paths=apply(b,v)
            for tag,r in apply(b[:n],v[:n]).items():
                cache.study.validate_display(b,paths[tag])
                np.testing.assert_allclose(paths[tag][:n],r,atol=1.e-6,rtol=0.,equal_nan=True)
            items.append((s,i,dict(t=t,origin=o,base=b),paths))
        screens[key]=items
        print(key,len(items),'prefixes',flush=True)
    check(src==version() and tuple(map(len,screens.values()))==(63,9),'Screen scope')
    out={}
    for key,items in screens.items():
        result=ev.compare(items)
        ev.report(key,result)
        ref=(read('backtest')['results'][key] if key=='research' else read('pace-scores')['result'])
        for tag in ('previous','inertial'):
            check(result['groups']['all'][tag]==ref['groups']['all'][tag],'Changed score')
        out[key]=result
    check(src==version(),'Changed input')
    save('clock',dict(source=src,results=out,cuts=72))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
