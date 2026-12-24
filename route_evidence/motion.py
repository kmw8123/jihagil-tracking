"""Display re-anchoring with velocity feed-forward."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from local_radio17 import study
from route_transfer.online import cap
from yaw_anchor.motion import reverse
from corridor_posterior import evaluate as ev
from . import read,stamp,save,check

ARMS=('previous','fused','heading','coast','momentum')


def version():
    return stamp('MOTION.md motion.py scores.json ../local_radio17/aggregate.json '
           '../local_radio17/smooth.json ../local_radio17/study.py ../local_radio17/model.py '
           '../route_transfer/online.py ../yaw_anchor/motion.py ../corridor_posterior/evaluate.py')


def follow(b,q,mode):
    check(mode in ARMS[2:] and b.shape==q.shape and b.ndim==2 and b.shape[1]==3
          and np.array_equal(np.isfinite(b),np.isfinite(q)) and
          np.array_equal(b[:,2],q[:,2],equal_nan=True),'Mismatched frames')
    out=b.copy()
    last=None
    vel=step=0j
    for i,a in enumerate(b):
        if not np.isfinite(a).all():
            continue
        base=complex(*a[:2])
        if last is None:
            pos=base
        elif last!=i-1 or a[2]!=b[last,2]:
            vel=step=0j
            pos+=cap(base-pos,1.5*(i-last))
        else:
            move=base-old
            error=complex(*q[i,:2])-pos-move
            limited=mode!='coast'
            limit=min(.55,max(.05,.75*abs(move))) if limited else .55
            correction=.50*vel+.25*error if mode=='momentum' else .42*error
            next_step=cap(move+cap(correction,limit),1.5)
            if limited and reverse(step,next_step) and not reverse(step,move):
                next_step=cap(move,1.5)
            step=next_step
            vel=step-move
            pos+=step
        out[i,:2]=pos.real,pos.imag
        old=base
        last=i
    return out


def length(b,r):
    delta=lambda x:np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1)
    ok=np.isfinite(b).all(1)
    use=ok[:-1]&ok[1:]&(b[:-1,2]==b[1:,2])
    dist=delta(r)
    idle=use&(delta(b)<=.1)
    return Counter(bounded=int(use.sum()),idle=int(idle.sum()),metres=float(dist[use].sum()),
                   quiet_metres=float(dist[idle].sum()))


def main():
    src=version()
    models,_,index=study.train()
    rows,_=study.prepare(models,index)
    output=[]
    travel={k:Counter() for k in ARMS}
    for s,i,d,views in rows:
        b,q=views['protected'],views['fused']
        n=len(b)//2
        out=dict(previous=b,fused=q)
        for k in ARMS[2:]:
            a=follow(b,q,k)
            study.validate_display(b,a)
            np.testing.assert_array_equal(a[:n],follow(b[:n],q[:n],k))
            out[k]=a
        for k,r in out.items():
            travel[k].update(length(b,r))
        output.append((s,i,dict(t=d['t'],origin=d['origin'],base=b),out))
    check(len(output)==9 and src==version(),'Control coverage')
    print('Complete prefix replay',flush=True)
    result=ev.compare(output)
    ev.report('external',result)
    for name,x in travel.items():
        for k in ('metres','quiet_metres'):
            x[k]=round(x[k],3)
        print(name,result['display'][name]['within_two'],x,flush=True)
    check(src==version(),'Motion sources')
    save('motion',dict(source=src,result=result,travel=travel))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
