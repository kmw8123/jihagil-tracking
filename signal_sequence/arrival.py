"""Require independent times, though possibly overlapping receptions, before full corrections."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import control as c,prepare as p,early,early_eval,forecast,fusion,evaluate as e,predict


def version():
    return dict(previous=early_eval.version(),arrival=p.hashfile(p.HERE/'arrival.py'))


def carry(s,v,z,goal,use):
    result=s.copy()
    left=0
    move=0j
    pos=z[0]
    for i,base in enumerate(z):
        if not i or s[i,2]!=s[i-1,2]:
            left=0
        elif use[i]:
            move=goal[i]
            left=10
        elif left:
            move+=v[i]
            if abs(move-base)<=3.:
                left=0
        desired=move if left else base
        pos+=c.cap(desired-pos,1.5)
        result[i,:2]=pos.real,pos.imag
        left=max(0,left-1)
    return result


def gates(s,v,lead,goal,trust):
    start=early.before(s[:,2])
    z=s[:,0]+1j*s[:,1]
    i=np.arange(len(s))
    t=i-early.LEAD
    u=np.cumsum(v)
    moved=u-u[np.maximum(t,start)]
    forward=((abs(moved)>=1.)&(((goal-z)*moved.conj()).real>=abs(moved)*abs(goal-z)/np.sqrt(2.)))
    k=t.clip(0)
    j=lead['score'][k].argmax(1)
    mature=(t>=start)&lead['valid'][k,j]&(lead['score'][k,j]>=.5)&(abs(lead['z'][k,j]-goal)<=5.)
    return trust&forward,trust&mature


def solve(s,v,r,lead):
    d=fusion.vote(s,v,r)
    use=d['trust']
    z=s[:,0]+1j*s[:,1]
    goal=d['goal']
    forward,paired=gates(s,v,lead,goal,use)
    def follow(mask):
        return c.follow(s,v,goal,mask,blend=1.,limit=20.,hold=4)
    views=dict(baseline=s,direct=follow(use),forward=follow(forward),
               paired=follow(paired),carry=carry(s,v,z,goal,paired))
    return views,dict(d,forward=forward,paired=paired)


def main():
    src=version()
    meta=predict.ready()
    new=forecast.ready()
    def run(job,m,s,v):
        r=e.stream(meta,job,m)
        ahead=early_eval.stream(new,job,m,r)
        views,d=solve(s,v,r,ahead)
        n=len(s)//2
        a,b=solve(s[:n],v[:n],{k:x[:n] for k,x in r.items()},{k:x[:n] for k,x in ahead.items()})
        e.prefix(views,d,a,b,n)
        return r,views,d
    out=e.replay(run,src)
    if out['checks']!=252 or src!=version():
        raise ValueError('Incomplete paired replay')
    (p.HERE/'arrival.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
