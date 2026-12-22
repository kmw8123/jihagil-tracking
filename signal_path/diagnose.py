"""Audit only after the streams have been stored; never send references to inference."""
import numpy as np
from signal_match.score import grade,success
from route_vote.audit import source,clock
from signal_gaps.measure import sequence
from .prepare import HERE,ROOT,load,cache,signals,jobs,checksum,verify
from .sequence import select


def one(job):
    d=signals(job)
    base=load(cache(job))
    after=load(cache(job,'best'))['view']
    shift=load(cache(job,'scores'))
    chosen=select(d,base['raw'],shift)['slight']
    _,_,sc,g,_=grade(job,d,dict(prior=base['view'],live=after))
    with np.load(source(job),allow_pickle=False) as f:marks=f['POSI']
    i,z=clock(d,marks)
    old,new=sc['prior'],sc['live']
    lag=sequence(new[:,0],new[:,1]==1,marks[1:,0])
    e=new[:,0]
    raw=abs(chosen[i]-z)
    g.update(raw_close=raw<=5.,same=~g['change'],xy_only=lag['xy_only'],
             near=(e>5.)&(e<=7.),middle=(e>7.)&(e<=15.),far=e>15.,prev=lag['prev_bad'],
             raw_reached=(raw<=5.)&(new[:,1]==1),
             hand=np.full(len(i),job[0] in ('2018','2019')),backup=d['take'][i],
             lost=success(old)&~success(new),gained=~success(old)&success(new))
    return job[0],sc,g


def group(rows):
    s={k:np.vstack([p[k] for _,p,_ in rows]) for k in rows[0][1]}
    g={k:np.concatenate([q[k] for _,_,q in rows]) for k in rows[0][2]}
    def record(m):
        e,f,c=s['live'][m].T
        same=f==1
        return dict(n=int(m.sum()),before=int(success(s['prior'][m]).sum()),
            pass5=int((same&(e<=5.)).sum()),pass3=int((same&(e<=3.)).sum()),
            horizontal=int((e<=5.).sum()),floor=int(same.sum()),
            only_xy=int((same&(e>5.)).sum()),only_floor=int((~same&(e<=5.)).sum()),
            both=int((~same&(e>5.)).sum()),gain=int((g['gained']&m).sum()),
            loss=int((g['lost']&m).sum()))
    result={k:record(g[k]) for k in ('all','change','same','previous_xy_miss','after_change',
       'missing_pressure','unseen_pair','unregistered','hand','backup','gained','lost')}
    fail=g['xy_only']
    result['failed_xy']={k:int((fail&g[k]).sum()) for k in
                 ('near','middle','far','prev','raw_close','change','backup','unseen_pair')}
    return result


def lock():
    return {n:checksum(ROOT/n) for n in ('signal_path/diagnose.py','signal_path/replay.json',
          'signal_path/replay_lock.json','signal_match/score.py','signal_gaps/measure.py')}


if __name__=='__main__':
    verify(HERE/'diagnose_lock.json',lock())
    rows=[one(job) for job in jobs()]
    out={'all':group(rows)}
    for yr in sorted({r[0] for r in rows}):
        out[yr]=group([r for r in rows if r[0]==yr])
    print(out['all']['all'],out['all']['failed_xy'],flush=True)
    verify(HERE/'diagnostic.json',out)
