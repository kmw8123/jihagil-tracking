"""Retrospective cross-tabulation. Measure proposed versus actually delivered repairs."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from stride_field.records import OUT as PRIOR,pm,manifest,get,hashfile,read
from stride_field.replay import prediction,control,previous,version
from stride_field.merge import display,align,proposal
from aihub71420.transfer_eval import score_walk,summary
from aihub71420.brake_eval import motion
from .crossfit import OUT


def pos(screen):
    return screen[:,0]+1j*screen[:,1]


def admissible(w,a):
    s=w['screen']
    return (np.isfinite(s).all(1)&(w['level']==s[:,2])&(a['level']==s[:,2])
            &~w['take']&np.isfinite(w['goal'])&np.isfinite(a['position']))


def pursuit(screen,goal):
    """Same physical display speed cap, without extra damping."""
    out=screen.copy()
    old=None
    for i,z in enumerate(goal):
        if not np.isfinite(screen[i]).all():
            old=None
            continue
        if old is None:
            old=complex(*screen[i,:2])
        else:
            dz=z-old
            old+=dz*min(1.,1.5/max(abs(dz),.001))
        out[i,:2]=old.real,old.imag
    return out


def replays(w,a):
    s=w['screen']
    x=pos(s)
    p=proposal(w,a)
    allowed=admissible(w,a)&a['ok']
    return dict(baseline=s,route=display(w,a),undamped=pursuit(s,x+p),
                raw=pursuit(s,np.where(allowed,a['position'],x)))


def failures(i,y,truth,w,a,data,views):
    base=pos(w['screen'])
    actual=pos(views['route'])
    g=proposal(w,a)
    f=w['screen'][:,2]
    same=f[i]==y
    before=same&(abs(base[i]-truth)<=5.)
    after=same&(abs(actual[i]-truth)<=5.)
    match=a['ok'][i]&(a['level'][i]==y)&(abs(a['position'][i]-truth)<=5.)
    possible=~before&match
    c=Counter(right_on_miss=int(possible.sum()),recovered=int((possible&after).sum()),
        recovered_without_current_match=int((~match&~before&after).sum()),
        lost=int((before&~after).sum()),still_wrong=int((possible&~after).sum()))
    pending=possible&~after
    same_pending=pending&same
    allowed=admissible(w,a)
    blocked=~allowed[i]
    dist=abs(a['position'][i]-base[i])
    # First applicable reason partitions the remaining failures.
    rules=[('floor',~same),('blocked',blocked),('distance',dist>=22.),
           ('confidence',a['confidence'][i]<=.2),('partial',abs(base[i]+g[i]-truth)>5.),
           ('display',np.ones(len(i),bool))]
    for name,mask in rules:
        c[name]=int((pending&mask).sum())
        pending=pending&~mask
    c['only_floor_can_block']=int((possible&~same).sum())
    c['over_cap_even_full_weight']=int((same_pending&(abs(base[i]-truth)>12.)).sum())
    for name in ('raw','undamped'):
        c[name+'_rescues']=int((same_pending&(abs(pos(views[name])[i]-truth)<=5.)).sum())
    travel=np.cumsum(data['v'])
    fchange=np.cumsum(np.r_[True,(f[1:]!=f[:-1])|(a['level'][1:]!=a['level'][:-1])])
    for sec in (2,5,8,12):
        j=(i-2*sec).clip(0)
        far=abs(base[j]-truth)>5.+1.5*(i-j)
        early=(i>=sec*2)&(fchange[j]==fchange[i])&allowed[j]&a['ok'][j]
        right=early&(abs(a['position'][j]+travel[i]-travel[j]-truth)<=5.)
        c[f'impossible_{sec}s']=int((same_pending&far).sum())
        c[f'early_good_{sec}s']=int((same_pending&right).sum())
        c[f'early_good_reachable_{sec}s']=int((same_pending&right&~far).sum())
    return c


def file(job,mode):
    if job not in pm.jobs() or mode not in pm.MODES:
        raise ValueError('Development only')
    return OUT/f'view-{mode}-{job[0]}-{job[2]}.npz'


def setup():
    meta=json.loads((PRIOR/'replay.json').read_text('utf8'))
    if meta['code']!=version() or meta['diagnostic_arm']!='route':
        raise ValueError('Changed historical results')
    pred=json.loads((PRIOR/'predictions.json').read_text('utf8'))
    if pred['model']!=meta['training']['model']:
        raise ValueError('Load original predictions')
    return meta,pred


def main():
    OUT.mkdir(exist_ok=True)
    old,p=setup()
    inputs=manifest()
    timing=read('timing')
    _,members=previous()
    rows={k:[] for k in pm.MODES}
    totals={k:Counter() for k in pm.MODES}
    smooth={k:{} for k in pm.MODES}
    report=dict(source=hashfile(Path(__file__)),model=p['model'],modes={})
    digests={}
    for job in pm.jobs():
        d=get(job,inputs)
        data=prediction(job,p)
        a=align(data,'route')
        for mode in pm.MODES:
            w=control(job,mode,timing,members)
            views=replays(w,a)
            for k,v in views.items():
                smooth[mode].setdefault(k,Counter()).update(motion(w,v))
            dst=file(job,mode)
            np.savez(dst,**{k:w[k] for k in ('screen','active','level','take','goal')},route=views['route'])
            digests[dst.name]=hashfile(dst)
            rows[mode].append(score_walk(job,d,views))
            with np.load(pm.source(job),allow_pickle=False) as src:
                y=src['POSI']
            i,truth=pm.clock(d,y)
            totals[mode].update(failures(i,y[1:,3],truth,w,a,data,views))
    for mode,c in totals.items():
        scores=summary(rows[mode])
        ref=old['modes'][mode]
        if any(ref['scores'][k]!=scores[k] for k in ('baseline','route')):
            raise ValueError('Failed original replay')
        if (c['right_on_miss']!=ref['diagnostics']['right_on_failure'] or
                c['right_on_miss']!=c['recovered']+c['still_wrong'] or
                sum(c[k] for k in ('floor','blocked','distance','confidence','partial','display'))!=c['still_wrong']):
            raise ValueError('Unattributed failures')
        for stats in smooth[mode].values():
            stats['ratio']=round(stats.pop('distance')/stats.pop('imu'),6)
        print(mode,dict(c),flush=True)
        print({k:(v['pass5'],v['vs_baseline']['5m']['gain'],v['vs_baseline']['5m']['loss']) for k,v in scores.items()})
        report['modes'][mode]=dict(counts=c,scores=scores,motion=smooth[mode])
    if report['source']!=hashfile(Path(__file__)):
        raise ValueError('Audit changed')
    (OUT/'views.json').write_text(json.dumps(digests,indent=2),'utf8')
    (OUT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
