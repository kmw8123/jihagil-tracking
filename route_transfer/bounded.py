"""Limit corrections when the underlying track agrees with the map."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import policy,consensus,evaluate,followup,infer
from .train import code,dump,HERE,jsonfile

PARAMS={'research':(.70,12,5.,.45),'phone':(.80,6,35.,.90),'external':(.50,6,35.,.90)}


def version():
    return followup.version()|code('BOUNDS.md','bounded.py','followup.json')


def offset(s,v,c,mode):
    threshold,hold,cap,w=PARAMS[mode]
    x=policy.xy(s)
    valid=c['ok']
    i=np.arange(len(s))
    on=np.zeros(len(s),bool)
    on[::2]=(c['quality']>=threshold)&valid[::2]&(i[::2]>c['start'][::2])
    if mode=='research':
        on[::2]&=abs(c['z']-x[::2])<=18.
    last=np.maximum.accumulate(np.where(on,i,-1))
    lag=i-last
    active=(last>=c['start'])&(lag<hold*4)&valid
    k=last.clip(0)
    u,arc=v.cumsum(),abs(v).cumsum()
    d=np.where(active,c['z'][k//2]+u-u[k]-x,0j)
    shift=d*w*np.minimum(1.,cap/np.maximum(abs(d),1.e-8))*np.clip(2.-lag/(hold*2.),0.,1.)
    ramp=np.clip((abs(d)-3.)*.5,0.,1.)
    dist=np.clip(2.-(arc-arc[k])/15.,0.,1.)
    return on,shift,ramp,dist


def dot(a,b):
    return (a*b.conjugate()).real


def damp(s,v,c):
    z=policy.xy(s)
    same=c['ok']&(np.arange(len(s))>c['start'])
    y=np.where(same,np.diff(z,prepend=z[0]),0j)
    prev=np.r_[0j,y[:-1]]
    turn=(abs(y)>.25)&(abs(prev)>.25)&(dot(y,prev)<-.5*abs(y)*abs(prev))
    supported=(abs(v)>.15)&(dot(v,y)>.5*abs(v)*abs(y))
    adj=np.where(turn&~supported,-.7*y,0j)
    i=np.arange(len(s))
    j=(i-4).clip(0)
    u,arc=v.cumsum(),abs(v).cumsum()
    step=u-u[j]
    dist=arc-arc[j]
    eligible=c['ok']&(i-c['start']>=4)
    walk=np.where(eligible,z-z[j],0j)
    forward=eligible&(dist>1.)&(abs(step)>.9*dist)&(abs(walk)>1.)&(
        dot(walk,step)>.85*abs(step)*abs(walk))&(abs(v)>.15)&~turn
    lead=np.where(forward,step/4.,0j)
    return adj,lead


def render(s,c,adjustment):
    x=policy.xy(s)
    out=s.copy()
    prev=None
    pos=0j
    for i in range(len(s)):
        if not c['ok'][i]:
            continue
        if prev is None:
            pos=x[i]
        else:
            q=x[i]+adjustment[i]-pos
            pos+=q*min(1.,1.5*(i-prev)/max(abs(q),1.e-8))
            out[i,:2]=pos.real,pos.imag
        prev=i
    return out


def choose(s,v,r,mode):
    c=consensus.centers(s,v,r)
    active,shift,ramp,dist=offset(s,v,c,mode)
    views={'baseline':s}
    for key,factor in [('main',ramp),('refresh',1.),('distance',ramp*dist)]:
        views[key]=consensus.follow(s,c['start'],c['ok'],shift*factor)
    adjust,lead=damp(views['main'],v,c)
    views['smooth']=render(views['main'],c,adjust)
    views['lead']=render(views['main'],c,adjust+lead)
    return views,{k:active for k in views if k!='baseline'}


def main():
    sig=version()
    files=infer.frozen()
    results={}
    old=jsonfile(HERE/'metrics.json')['modes']
    for mode in infer.MODES:
        results[mode]=evaluate.compare(mode,files,lambda s,v,r:choose(s,v,r,mode))
        if results[mode]['scores']['baseline']!=old[mode]['scores']['baseline']:
            raise ValueError('Baseline mismatch')
    if sig!=version() or files!=infer.frozen():
        raise ValueError('Replays changed')
    dump(HERE/'bounds.json',dict(source=sig,modes=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
