"""Scale the correction by decayed spatial agreement without using future marker times."""
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import evaluate as e,predict as markers
from . import base as b,control,evaluate


def consensus(s,v,r):
    n=len(s)
    now=np.arange(n)
    j=now//2
    u=v.cumsum()
    start=b.before(s[:,2])
    x=b.xy(s)
    # Each one-second prediction may cast at most one vote.
    val=np.clip((r['score']-.30)/.50,0.,1.)*np.clip((r['gain']+.10)/.45,0.,1.)*r['ok']
    top=val.argmax(1)
    ticks=np.arange(len(val))
    a=r['z'][ticks,top]-u[2*ticks]
    weights=val[ticks,top]
    k=j[:,None]-np.arange(10)
    same=2*k>=start[:,None]
    k=k.clip(0)
    points=a[k]+u[:,None]
    decay=np.exp(-np.arange(10)/5.)
    power=weights[k]*same*decay/decay.sum()
    dist=abs(points[:,:,None]-points[:,None])
    local=np.exp(-.5*(dist/3.5)**2)*power[:,None,:]
    strength=local.sum(2)*(power>0)
    best=strength.argmax(1)
    q=strength[now,best]
    w=local[now,best]
    z=np.where(q>0,(points*w).sum(1)/q.clip(1.e-8),x)
    return z,q


def smooth(s,z,w,radius):
    base=b.xy(s)
    delta=z-base
    goal=delta*np.minimum(1.,radius/abs(delta).clip(1.e-6))*w
    out=s.copy()
    adj=0j
    for i,row in enumerate(s):
        if i==0 or row[2]!=s[i-1,2]:
            adj=0j
        else:
            adj=.65*adj+.35*goal[i]
        aim=base[i]+adj
        if i==0:
            p=base[i]
        else:
            dx=aim-p
            p+=dx*min(1.,1.5/max(1.e-8,abs(dx)))
        out[i,:2]=p.real,p.imag
    return out


def choose(s,v,r,old):
    z,q=consensus(s,v,r)
    w=.80*np.clip(q/.55,0.,1.)
    def support(point):
        return (old['valid']*old['score']*np.exp(-.5*(abs(point[:,None]-old['z'])/3.)**2)).max(1)
    gap=support(z)-support(b.xy(s))
    radio=.8*np.clip(q/.55+gap*.75,0.,1.)*(q>0)
    views=dict(baseline=s,adaptive=smooth(s,z,w,6.),short=smooth(s,z,w,3.),
               long=smooth(s,z,w,14.),radio=smooth(s,z,radio,6.))
    points,valid,_,_=control.expand(s,v,r)
    return views,dict(z=points,ok=valid,goal=z,accept=q>0,valid=q>0,strength=q)


def version():
    return dict(core=evaluate.version(),external=markers.version(),
                blend=b.p.hashfile(b.HERE/'blend.py'))


def main():
    src=version()
    past=markers.ready()
    def run(job,m,s,v,r):
        old=e.stream(past,job,m)
        return choose(s,v,r,{k:x[:len(s)] for k,x in old.items()})
    obj=evaluate.replay(run,src,attach_job=True)
    if obj['checks']!=252 or src!=version():
        raise ValueError('Changed controller')
    obj['weights']=past['weights']
    b.dump('blend',obj)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
