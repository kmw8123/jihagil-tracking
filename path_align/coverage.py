"""Audit distinct input timestamps on the original development sampling grid."""
from collections import Counter
import numpy as np
from recorder_channels import replay as r
from tracking.motion import N,DT
from radio_gate import prepare
from . import read,save,stamp,check,SITES


def version():
    return stamp('coverage.py ../field_integrity/audit.py ../tracking/motion.py '
                 '../radio_gate/inputs-research.json ../recorder_channels/replay.py ../tracking/source.py')


def count(t,source):
    check(len(t)>0 and (abs(np.diff(t)-DT)<1.e-6).all(),'Clock')
    now=np.rint(t*1.e9).astype(np.int64)
    values=[]
    duplicates={}
    for key in ('ACCE','GYRO'):
        q=source[key][:,0]
        check(np.isfinite(q).all() and (np.diff(q)>=0).all(),'Invalid sensor times')
        clock=np.rint(q*1.e9).astype(np.int64)
        ticks=[]
        for x in (clock,np.unique(clock)):
            j=x.searchsorted(now,side='right')
            ticks.append(j-x.searchsorted(now-round(DT*1.e9),side='right'))
        duplicates[key]=int((ticks[0]-ticks[1]).sum())
        values.append(ticks)
    rows,distinct=np.minimum.reduce(values)
    check((rows>=distinct).all(),'Counting error')
    enough=distinct>.7*N
    low=int((~enough).sum())
    return Counter(walks=1,ticks=len(now),under_rate=low,empty=int((distinct==0).sum()),
                   rows_pass_only=int(((rows>.7*N)&~enough).sum()),affected=int(low>0),
                   at_least_99pct=int(low*100<=len(now)),at_least_95pct=int(low*20<=len(now)),
                   duplicate_acc=duplicates['ACCE'],duplicate_gyro=duplicates['GYRO'])


def main():
    src=version()
    sites={s:Counter() for s in SITES}
    for s,i,w in prepare.walks('research'):
        with np.load(r.source(s,i),allow_pickle=False) as f:
            raw={key:f[key] for key in ('ACCE','GYRO')}
        sites[s].update(count(w['t'],raw))
    total=sum(sites.values(),Counter())
    check(total['walks']==63 and total['ticks']==56533 and src==version(),'Coverage changed')
    doc=dict(source=src,minimum=int(.7*N)+1,sites=sites,total=total,has_measured_latency=False)
    save('coverage',doc)
    for s,a in sites.items():
        print(s,dict(a),flush=True)
    print('all',dict(total))


if __name__=='__main__':
    main()
