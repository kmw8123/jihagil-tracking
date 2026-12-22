"""Post-hoc trajectory diagnostics. Markers enter only after display coordinates are frozen."""
from collections import Counter
import numpy as np
from route_vote.audit import clock,source
from .prepare import HERE,ROOT,MODES,jobs,cache,load,verify,checksum
from .joint import result,KEYS
from .landing import output


def returns(level):
    ok=np.isfinite(level)
    edit=np.flatnonzero((level[1:]!=level[:-1])&ok[1:]&ok[:-1])+1
    a,b=edit[:-1],edit[1:]
    gaps=np.cumsum(~ok)
    same=(level[b]==level[a-1])&(gaps[a]==gaps[b])
    return dict(changes=len(edit),**{str(t)+'s':int((same&(b-a<=2*t)).sum()) for t in (5,10,15,20,30)})


def positions(d,q,y):
    i,truth=clock(d,y)
    level=y[1:,3]
    good=q[i,2]==level
    success=good&(abs(q[i,0]+1j*q[i,1]-truth)<=5.)
    old=d['view'][i]
    base=good&(abs(old[:,0]+1j*old[:,1]-truth)<=5.)
    goal=good&(abs(d['z'][i]-truth)<=5.)
    change=level!=y[:-1,3]
    assert np.array_equal(old[:,2],q[i,2])
    a=np.flatnonzero(change&~success&base)
    steps=abs(np.diff(q[:,0]+1j*q[:,1]))
    slow=abs(d['active'][1:])<.2
    return dict(correct=int(success.sum()),goal=int(goal.sum()),
           goal_lost=int((goal&~success).sum()),screen_gain=int((~goal&success).sum()),
           transition_gain=int((change&~base&success).sum()),transition_loss=len(a),
           transition_loss_goal=int(goal[a].sum()),slow_ticks=int(slow.sum()),
           slow_imu_mm=int(np.round(1000*abs(d['active'][1:][slow]).sum())),
           slow_screen_mm=int(np.round(1000*steps[slow].sum())),
           slow_over_m=int((steps[slow]>1.).sum()),ticks=len(q))


def lock():
    return {n:checksum(ROOT/n) for n in ('gap_control/ledger.py','gap_control/landing.json',
        'gap_control/landing_lock.json','gap_control/joint.json','gap_control/joint_lock.json')}


def main():
    verify(HERE/'ledger_lock.json',lock())
    bounce={k:Counter() for k in ('prior',*KEYS)}
    counts={m:{} for m in MODES}
    for job in jobs():
        for k,v in load(result(job)).items():
            if k in bounce:bounce[k].update(returns(v[:,2]))
        with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
        for m in MODES:
            d=load(cache(job,m))
            for key,q in load(output(job,m)).items():
                counts[m].setdefault(key,Counter()).update(positions(d,q,y))
    print(bounce)
    for k,c in counts.items():
        print(k,[(s,r['correct'],r['transition_gain'],r['transition_loss'],r['slow_over_m'])
              for s,r in c.items()])
    verify(HERE/'ledger.json',dict(bounce=bounce,profiles=counts))


if __name__=='__main__':main()
