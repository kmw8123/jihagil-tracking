"""Cross-model confirmation using only past and present frames."""
import sys
from collections import deque
import numpy as np
from corridor_posterior import inputs,evaluate
from route_transfer.online import cap
from . import replay,check,read,stamp,save

ARMS=('agree','follow','screen')
FEATURES=('v','previous','augmented','raw_previous','raw_augmented','q_previous','q_augmented')


def version(mode):
    return replay.version(mode)|stamp('FUSION.md fusion.py freeze-'+mode+'.json '
          '../corridor_posterior/inputs.py ../corridor_posterior/inputs.json '
          '../corridor_posterior/evaluate.py ../route_transfer/online.py ../route_transfer/evaluate.py '
          '../yaw_anchor/motion.py ../yaw_anchor/evaluate.py ../tracking/evaluate.py '
          '../floor_atlas/conditional.py ../signal_match/score.py')


def strong(x):
    mass,competitor,_,evidence,top,_=x
    return mass>.40 and competitor<.46 and evidence>.024 and evidence>.22*top


def apply(b,d,arm):
    check(set(d)==set(FEATURES) and arm in ARMS,'Incorrect input')
    check(all(len(w)==len(b) for w in d.values()),'Length')
    out=b.copy()
    history=deque(maxlen=6)
    ref=None
    until=-1
    shift=u=0j
    drawn=None
    last=-1
    for i,base in enumerate(b):
        new=d['raw_augmented'][i]
        old=d['raw_previous'][i]
        valid=(np.isfinite(base).all() and np.isfinite(new).all() and np.isfinite(old).all()
               and new[2]==base[2]==old[2] and np.isfinite(d['v'][i]))
        if not valid or not i or b[i-1,2]!=base[2]:
            history.clear()
            ref=None
            until=-1
            shift=u=0j
        if not np.isfinite(base).all():
            continue
        here=complex(*base[:2])
        goal=here
        if valid:
            u+=d['v'][i]
            a=complex(*new[:2])
            c=complex(*old[:2])
            if arm=='screen':
                goal=complex(*d['augmented'][i,:2])
            else:
                ok=strong(d['q_augmented'][i])
                if arm=='agree':
                    ok=ok and strong(d['q_previous'][i]) and abs(a-c)<=4.
                    a=(a+c)*.5
                candidate=a-u
                history.append(candidate if ok else None)
                if ok:
                    anchors=[r for r in history if r is not None and abs(r-candidate)<=4.]
                    if len(anchors)>=4:
                        ref=.5*candidate+.5*sum(anchors)/len(anchors)
                        until=i+(3 if arm=='agree' else 6)
                raw=ref+u-here if ref is not None and i<=until else 0j
                if arm=='agree':
                    target=.42*cap(raw,10.)
                else:
                    target=.81*cap(raw,38.)
                shift+=cap(.42*(target-shift),.85)
                if not target and abs(shift)<.01:
                    shift=0j
                goal=here+shift
        if drawn is None:
            drawn=here
        else:
            drawn+=cap(goal-drawn,1.5*(i-last))
        last=i
        out[i,:2]=(drawn.real,drawn.imag)
    return out


def run(mode):
    idx=inputs.ready() if mode=='research' else None
    rows={}
    if idx is not None:
        rows={(s,i):(d['t'],d['origin'],d['base']) for s,i,d in inputs.rows(mode,idx)}
    samples=[]
    for s,i,w in replay.rows(mode):
        if mode=='external':
            b=w['previous']
        else:
            t,origin,b=rows.pop((s,i))
            np.testing.assert_allclose(t,w['t'],rtol=0.,atol=1.e-7)
            np.testing.assert_allclose(origin,w['origin'],rtol=0.,atol=1.e-7)
        paths={'previous':b}
        n=len(b)//2
        d={k:w[k] for k in FEATURES}
        for arm in ARMS:
            r=apply(b,d,arm)
            early=apply(b[:n],{k:a[:n] for k,a in d.items()},arm)
            np.testing.assert_allclose(early,r[:n],rtol=0.,atol=1.e-8,equal_nan=True)
            paths[arm]=r
        samples.append((s,i,dict(t=w['t'],base=b,origin=w['origin']),paths))
    check(not rows,'Unmatched baseline')
    return samples


def main(mode):
    src=version(mode)
    paths=run(mode)
    result=evaluate.compare(paths)
    target=661 if mode=='research' else 357
    check(result['groups']['all']['previous']['pass5']==target and src==version(mode),'Mismatch')
    save('fusion-'+mode,dict(source=src,**result))
    evaluate.report(mode,result)


if __name__=='__main__':
    main(sys.argv[1])
