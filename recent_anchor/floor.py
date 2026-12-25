"""Post-hoc development policy, gated only by previously observed stable floor changes."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import run
from recovery_map import replay,controller,study
from altitude_transfer.pressure import require
from tracking.evaluate import evaluate


def permit(b):
    """At 2 Hz. No elapsed time, site, true layer, or eventual destination features."""
    pending=stable=None
    n=0
    change=None
    flags=np.zeros((len(b),2),bool)
    for i,row in enumerate(b):
        if not np.isfinite(row).all():
            pending=None
            n=0
            continue
        f=row[2]
        n=n+1 if pending==f else 1
        pending=f
        if n<5:continue
        if stable is not None and f!=stable:change=i
        stable=f
        if change is not None:
            flags[i]=[True,i-change<120]
    return flags


def corrected(b,v):
    result={}
    for k,use in zip(('after_transition','within_minute'),permit(b).T,strict=True):
        # show() is causal even when the first valid change occurs in a later block.
        out=controller.show(b,np.where(use[:,None],v,b))
        idx=np.flatnonzero(use)
        start=idx[0] if len(idx) else len(b)
        out[:start]=b[:start]
        result[k]=out
    return result


def prepare():
    before=run.prepare()
    proof=json.loads((run.HERE/'freeze.json').read_text('utf8'))
    require(run.signature(before)==proof['signature'],'Unmatched predictions')
    h=sha256()
    shifts=defaultdict(Counter)
    rows=[]
    for s,i,d,v in before:
        b=v['weak_hybrid']
        q=v['confirmed']
        arms=corrected(b,q)
        for n in (len(b)//3,2*len(b)//3):
            for key,o in corrected(b[:n],q[:n]).items():
                np.testing.assert_allclose(o,arms[key][:n],rtol=0,atol=1e-7,equal_nan=True)
        for key,o in arms.items():
            replay.old.validate_display(b,o)
            shifts[key].update(replay.old.activity(b,o))
            o.setflags(write=False)
            h.update(np.nan_to_num(o).round(6).astype('<f8').tobytes())
        rows.append((s,i,d,dict(weak_hybrid=b,**arms)))
    freeze=dict(base=proof['signature'],outputs=h.hexdigest(),motion=dict(shifts),
                source=replay.stamp('../recent_anchor/floor.py ../recent_anchor/FLOOR_PLAN.md'))
    replay.old.save(run.HERE/'floor_freeze.json',freeze)
    return rows,freeze


def grade(rows,freeze):
    require(json.loads((run.HERE/'floor_freeze.json').read_text('utf8'))==freeze,'Unsealed')
    scores=defaultdict(list)
    group=[]
    labels={}
    for s,i,d,v in rows:
        y=study.truth(s,i)
        key=labels.setdefault((s,study.undirected(study.seq(y))),len(labels))
        group.extend([(key,np.any(np.diff(y[:,3])),int(d['gyro']))]*(len(y)-1))
        for k,a in v.items():
            require(not a.flags.writeable,'Open prediction')
            scores[k].append(evaluate(d['t'],a,y,d['origin']))
    x={k:np.vstack(v) for k,v in scores.items()}
    b=x['weak_hybrid']
    order,m,g=np.asarray(group).T
    masks=dict(all=order>=0,multi=m==1,single=m==0,first=b[:,2]==1,same=b[:,2]==0,gyro=g==1,without=g==0)
    def summary(t):return {k:study.compare(b[t],v[t]) for k,v in x.items()}
    out=dict(groups={k:summary(t) for k,t in masks.items()},
             routes=[summary(order==k) for k in range(len(labels))],signature=freeze['outputs'])
    prior=json.loads((run.HERE/'report.json').read_text('utf8'))
    for k,r in out['groups'].items():require(prior['groups'][k]['weak_hybrid']==r['weak_hybrid'],'Control changed')
    for a,r in zip(prior['routes'],out['routes'],strict=True):require(a['weak_hybrid']==r['weak_hybrid'],'Route changed')
    replay.old.save(run.HERE/'floor.json',out)
    for k,v in out['groups']['all'].items():print(k,v)


if __name__=='__main__':
    with threadpool_limits(limits=1):grade(*prepare())
