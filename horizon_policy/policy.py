"""A bounded causal action changes the display without modifying the underlying beam."""
from collections import Counter
import math
import numpy as np
from corridor_consensus import rank
from graph_walker import pace
from map_filter.evaluate import require

H=4
STEP=.75
WIDTH=rank.WIDTH+10
POLICIES=('base','four','one','positive')


def project(paths,current,yaw,advance):
    net=paths.net
    e,u=current
    remaining=advance
    for _ in range(32):
        available=max(0.,net.length[e]-u)
        if remaining<=available:
            return e,min(net.length[e],u+remaining)
        remaining-=available
        options=net.next[e]
        options=options[(options>=0)&(options!=paths.reverse[e])]
        if not len(options):
            return e,net.length[e]
        turn=abs(pace.wrap(net.heading[options]-yaw))
        k=int(turn.argmin())
        if turn[k]>math.pi/4:
            return e,net.length[e]
        e,u=options[k],0.
    raise ValueError('Invalid connected advance')


def rollout(paths,alternative,yaw,speed):
    require(np.isfinite(yaw) and 0<speed<=3.,'Action outside motion model')
    steps=[alternative]
    for _ in range(H-1):
        steps.append(project(paths,steps[-1],yaw,.25*speed))
    return steps


def compatible(frame,heading,initial):
    return bool(frame.valid and frame.moving and np.isfinite(heading)
                and abs(pace.wrap(heading-initial))<=math.pi/4)


def move(paths,pose,target):
    q,d=paths.move(pose,target,STEP)
    require(np.isfinite(d),'Disconnected proposal')
    require(np.linalg.norm(paths.position(*q)-paths.position(*pose))<=STEP+1.e-6,
            'Display bound')
    return q


def shadow(paths,origin,frames):
    poses=[paths.nearest(origin)]
    gaps=[]
    for q in frames:
        before=poses[-1]
        after=move(paths,before,q.base) if q.moving and q.valid else before
        gaps.append(float(np.linalg.norm(paths.position(*after)-paths.position(*q.base))))
        poses.append(after)
    return poses,np.array(gaps)


def describe(paths,q,i,yaw,speed,gaps):
    if not q.rivals:
        return np.empty((0,WIDTH))
    a=max(0,i-4)
    span=yaw[a:i+1]
    delta=np.abs(pace.wrap(np.diff(span)))
    delta=delta[np.isfinite(delta)]
    # The baseline at the current tick is fully known before choosing a display.
    state=(float(delta.sum()),float(delta.max(initial=0.)),float(np.mean(speed[a:i+1])),
           float(np.std(speed[a:i+1])),float(gaps[i]),float(gaps[a:i+1].max()))
    net=paths.net
    e,u=q.base
    k=np.array([p[0] for p in q.rivals])
    v=np.array([p[1] for p in q.rivals])
    common=np.broadcast_to(state+(min(10.,net.length[e]-u),int(sum(net.next[e]>=0))),
                           (len(k),8))
    x=np.column_stack((q.features,common,np.minimum(10.,net.length[k]-v),(net.next[k]>=0).sum(axis=1)))
    require(x.shape==(len(q.rivals),WIDTH) and np.isfinite(x).all(),'Action features')
    return x


def records(paths,values,speed):
    _,_,yaw,_,origin=values
    frames=list(rank.walk(paths,values,speed))
    base,gaps=shadow(paths,origin,frames)
    x=[describe(paths,q,i,yaw,speed,gaps) for i,q in enumerate(frames)]
    return frames,base,x


def predictions(frames,x,model):
    require(len(frames)==len(x),'Clock')
    flat=np.concatenate(x)
    scores=model.predict(flat) if len(flat) else np.empty(0)
    require(np.isfinite(scores).all(),'Missing utility')
    out=[]
    cursor=0
    for q in frames:
        n=len(q.rivals)
        if n:
            j=int(scores[cursor:cursor+n].argmax())
            out.append((q.rivals[j],float(scores[cursor+j])))
        else:
            out.append((None,0.))
        cursor+=n
    require(cursor==len(scores),'Action count')
    return out


def replay(paths,frames,base,ranked,yaw,speed,mode):
    require(mode in POLICIES and len(base)==len(frames)+1,'Policy')
    out=np.full((len(frames),2),np.nan)
    state=base[0]
    queue=[]
    stats=Counter(starts=0,affected=0,aborted=0,withheld=0,completed=0,truncated=0,
                  missingFrames=0,fast=0,disconnected=0)
    flags=np.zeros(len(frames),dtype=bool)
    for i,(q,(alternative,margin),theta,v) in enumerate(zip(frames,ranked,yaw,speed,strict=True)):
        cancelled=bool(queue) and not compatible(q,theta,anchor)
        if cancelled:
            queue=[]
            stats['aborted']+=1
        if not q.valid:
            stats['missingFrames']+=1
            continue
        if q.moving:
            allowed=margin>0. if mode=='positive' else margin>=.25
            if not queue and not cancelled and mode!='base' and alternative is not None and allowed:
                if paths.move(state,base[i],0.)[1]<=STEP+1.e-7:
                    anchor=theta
                    queue=rollout(paths,alternative,theta,v)
                    if mode=='one':
                        queue=queue[:1]
                    stats['starts']+=1
                else:
                    stats['withheld']+=1
            target=q.base
            if queue:
                target=queue.pop(0)
                flags[i]=True
                stats['affected']+=1
                if not queue:
                    stats['completed']+=1
            state=move(paths,state,target)
        out[i]=paths.position(*state)
    stats['truncated']=int(bool(queue))
    require(stats['starts']==stats['aborted']+stats['truncated']+stats['completed'],'Terminal action')
    return out,flags,stats
