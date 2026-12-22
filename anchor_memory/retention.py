"""Age alternative offsets while comparing the current location against separate signal evidence."""
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import evaluate as e,predict as markers
from signal_sequence.control import follow
from . import base as b,control,evaluate


def evidence(s,v,d,old):
    u=v.cumsum()
    t=np.arange(len(v))
    base=b.xy(s)
    k=t[:,None]-np.arange(0,20,2)
    valid=(k>=b.before(s[:,2])[:,None])
    k=k.clip(0)
    z=d['goal'][k]+u[:,None]-u[k]
    discount=np.exp(-(t[:,None]-k)/14.)
    weak=valid&d['loose'][k]
    strong=valid&d['once'][k]
    vote=weak*(.5*d['quality'][k]+.5*d['gain'][k])*discount
    dist=abs(z[:,:,None]-z[:,None])
    consensus=((dist<=4.)&weak[:,None]).sum(2)
    weight=(np.exp(-.5*(dist/3.5)**2)*vote[:,None]).sum(2)
    sim=old['score']*old['valid']
    prior=(np.exp(-.5*(abs(base[:,None]-old['z'])/3.)**2)*sim).max(1)
    alt=(np.exp(-.5*(abs(z[:,:,None]-old['z'][:,None])/3.)**2)*sim[:,None]).max(2)
    cancel=(prior[:,None]>.55)&(prior[:,None]-alt>=.15)
    # Once vetoed, a time-specific proposal cannot be reused in the next even update.
    for col in range(1,len(k[0])):
        cancel[2:,col]|=cancel[:-2,col-1]
    tags=dict(hold=strong,guard=strong&~cancel,
          repeat=weak&(consensus>=3)&~cancel,
          confirm=weak&(consensus>=2)&(alt>.45)&(alt>prior[:,None]+.1)&~cancel)
    return z,tags,vote+.55*weight


def choose(s,v,r,old):
    _,d=control.choose(s,v,r)
    z,tags,w=evidence(s,v,d,old)
    views=dict(baseline=s)
    i=np.arange(len(v))
    for k,mask in tags.items():
        j=np.where(mask,w,-1.).argmax(1)
        active=mask[i,j]&(i%2==0)
        goal=z[i,j]
        # The 1 s decision remains fully active for both half-second display updates.
        if k=='guard':
            views['faded']=follow(s,v,goal,active,blend=.8,limit=14.,hold=2)
        t=i-i%2
        u=v.cumsum()
        keep=active[t]&(s[:,2]==s[t,2])
        views[k]=follow(s,v,goal[t]+u-u[t],keep,blend=.8,limit=14.,hold=2)
        d[k]=active
    d['accept']=d['guard']
    d['goal']=z[i,np.where(tags['guard'],w,-1.).argmax(1)]
    d['valid']=d['guard']
    return views,d


def version():
    return dict(core=evaluate.version(),external=markers.version(),
                retention=b.p.hashfile(b.HERE/'retention.py'))


def main():
    src=version()
    past=markers.ready()
    # Attach a separate marker stream keyed by the same job. No identities or times from POSI.
    def run(job,m,s,v,r):
        old=e.stream(past,job,m)
        return choose(s,v,r,{k:x[:len(s)] for k,x in old.items()})
    obj=evaluate.replay(run,src,attach_job=True)
    if obj['checks']!=252 or src!=version():
        raise ValueError('Changed controller')
    obj['weights']=past['weights']
    b.dump('retention',obj)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
