"""Limit display lag by damping only unexpected reversals, with a separate motion lead."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.glide import cap
from turn_arrival.evaluate import measure
from . import control as c,train,score


def dot(a,b):
    return (a*b.conjugate()).real


def variants(s,v):
    z=s[:,0]+1j*s[:,1]
    y=np.diff(z,prepend=z[0])
    prev=np.r_[0j,y[:-1]]
    level=s[:,2]
    same=np.r_[False,level[1:]==level[:-1]]
    reverse=(abs(y)>.25)&(abs(prev)>.25)&(dot(y,prev)<-.5*abs(y)*abs(prev))&same
    # Retain true reversals if the step also changes course.
    supported=(abs(v)>.15)&(dot(v,y)>.5*abs(v)*abs(y))
    jump=reverse&~supported
    target=z-np.where(jump,.7*y,0j)
    i=np.arange(len(z))
    j=(i-4).clip(0)
    cum=v.cumsum()
    length=abs(v).cumsum()
    step=cum-cum[j]
    walked=length-length[j]
    screen=z-z[j]
    ready=(i>=4)&(np.cumsum(~same)[i]==np.cumsum(~same)[j])
    good=ready&(walked>1.)&(abs(step)>.9*walked)&(abs(screen)>1.)&(
        dot(screen,step)>.85*abs(step)*abs(screen))&(abs(v)>.15)&~reverse
    lead=np.where(good,step/4.,0j)

    def render(goal):
        pos=z[0]
        out=s.copy()
        for i,g in enumerate(goal):
            pos+=cap(g-pos,1.5)
            out[i,:2]=pos.real,pos.imag
        return out
    return dict(baseline=s,reverse=render(z-np.where(reverse,.7*y,0j)),
        selective=render(target),forward=render(z+lead),combined=render(target+lead))


def main():
    src=c.hashfile(c.HERE/'reversal.py')
    ctrl,_=train.check()
    rows={m:[] for m in c.MODES}
    stats={m:{} for m in c.MODES}
    screen={m:{} for m in c.MODES}
    checks=0
    for job in c.pm.jobs():
        w=c.inputs(job,ctrl['files'])
        for j,m in enumerate(c.MODES):
            a=w[m]
            v=w['v'][j]
            results=variants(a,v)
            n=len(a)//2
            for k,part in variants(a[:n],v[:n]).items():
                np.testing.assert_array_equal(part,results[k][:n])
            checks+=1
            measure(dict(screen=a,active=v),results,stats[m],screen[m])
            rows[m].append(c.ctl.score_walk(job,w,results))
    out=dict(source=src,modes={},checks=checks)
    prev=score.prior()
    for m in c.MODES:
        r=c.ctl.summary(rows[m])
        if any(r['baseline'][k]!=a for k,a in prev[m]['scores']['propagated'].items()
               if k!='vs_baseline'):
            raise ValueError('Control changed')
        for name,x in r.items():
            a=stats[m][name]
            a['ratio']=round(a.pop('distance')/a.pop('imu'),6)
            print(m,name,x['pass3'],x['pass5'],x['changes_joint'],a['reverse'],a['reverse_2s'])
        out['modes'][m]=dict(scores=r,motion=stats[m])
    if checks!=252 or c.hashfile(c.HERE/'reversal.py')!=src:
        raise ValueError('Rebuild')
    (c.HERE/'reversal.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
