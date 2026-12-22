"""Separate motion-supported turns from backtracking caused by corrections."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import policy,consensus,evaluate,bounded,infer
from .train import code,dump,HERE,jsonfile


def version():
    return bounded.version()|code('MOTION.md','motion.py','bounds.json')


def course(s,v,c):
    i=np.arange(len(v))
    x=policy.xy(s)
    u,arc=v.cumsum(),abs(v).cumsum()
    old=np.maximum(i-4,c['start'])
    step,length=u-u[old],arc-arc[old]
    screen=x-x[old]
    recent=u-u[np.maximum(c['start'],i-2)]
    straight=c['ok']&(i-old==4)&(length>1.)&(abs(step)>.85*length)&(abs(v)>.15)&(
        bounded.dot(step,screen)>.7*abs(step)*abs(screen))&(
        bounded.dot(step,recent)>.7*abs(step)*abs(recent))&(
        bounded.dot(step,v)>.7*abs(step)*abs(v))
    axis=np.where(straight,step/np.maximum(abs(step),1.e-9),0j)
    j=np.maximum(i-6,c['start'])
    divergence=np.where(c['ok'],abs((x-x[j])-(u-u[j])),0.)
    return axis,.5+.5*np.clip((divergence-1.)/3.,0.,1.)


def forward(s,v,c,axis,brake=True,turn=True):
    x=policy.xy(s)
    out=s.copy()
    pos=prev=0j
    last=None
    for i in range(len(x)):
        if not c['ok'][i]:
            prev=0j
            continue
        if last is None:
            pos=x[i]
            last=i
            continue
        if i==c['start'][i]:
            prev=0j
        step=x[i]-pos
        if brake:
            step-=.85*min(0.,bounded.dot(axis[i],step))*axis[i]
        if (turn and abs(step)>.25 and abs(prev)>.25 and
                bounded.dot(step,prev)<-.5*abs(step)*abs(prev) and
                not (abs(v[i])>.15 and bounded.dot(step,v[i])>.5*abs(step)*abs(v[i]))):
            step*=.30
        prev=step*min(1.,1.5*(i-last)/max(abs(step),1.e-8))
        pos+=prev
        last=i
        out[i,:2]=pos.real,pos.imag
    return out


def choose(s,v,r,mode):
    c=consensus.centers(s,v,r)
    active,shift,_,_=bounded.offset(s,v,c,mode)
    axis,trust=course(s,v,c)
    def display(delta):
        return consensus.follow(s,c['start'],c['ok'],delta)
    normal=display(shift)
    target=shift-.85*np.minimum(0.,bounded.dot(shift,axis))*axis
    views=dict(baseline=s,refresh=normal,main=forward(normal,v,c,axis),
               brake=forward(normal,v,c,axis,turn=False),turn=forward(normal,v,c,axis,brake=False),
               target=forward(display(target),v,c,axis),drift=forward(display(shift*trust),v,c,axis))
    return views,{key:active for key in views if key!='baseline'}


def main():
    sig=version()
    files=infer.frozen()
    results={}
    old=jsonfile(HERE/'bounds.json')['modes']
    for mode in infer.MODES:
        results[mode]=evaluate.compare(mode,files,lambda s,v,r:choose(s,v,r,mode))
        if any(results[mode]['scores'][k]!=old[mode]['scores'][k] for k in ('baseline','refresh')):
            raise ValueError('Baseline mismatch')
    if sig!=version() or files!=infer.frozen():
        raise ValueError('Replays changed')
    dump(HERE/'motion.json',dict(source=sig,modes=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
