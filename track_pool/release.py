"""Compare failures due to continuing a stale target vs failure to return in time."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing.audit import file as initial
from motion_consistency.difference import apply
from motion_consistency.evaluate import summarize
from . import score,follow,evaluate
from .score import ctl,MODES,hashfile,HERE,OUT,read,verified


def signature():
    return dict(eval=evaluate.signature(),release=hashfile(HERE/'release.py'),
                smooth=hashfile(HERE.parent/'motion_consistency'/'difference.py'))


def operate(w,p,policy,release):
    if release not in ('normal','recover','expire'):
        raise ValueError('No such release rule')
    d=follow.decision(p,policy)
    prior=.5*(p['route'][:,-1]+p['session'][:,-1])
    tracker=follow.Follow()
    s=w['screen']
    out=np.empty_like(s)
    aim=ctl.pos(s)
    chasing=np.zeros(len(s),bool)
    for i,(x,v,valid,ready,z,g,base) in enumerate(zip(s,w['active'],p['usable'],
            d['select'],d['z'],d['gain'],prior,strict=True)):
        if tracker.locked and not ready and (release=='expire' or (release=='recover' and base>=.65)):
            tracker.reset()
        view,_,active=tracker.step(x,v,valid,ready,z,g)
        out[i]=view
        if active:
            aim[i]=tracker.goal
            chasing[i]=True
    return out,aim,chasing,d['select']


def diagnose(base,view,i,q,level):
    new,aim,chasing,select=view
    same=base[i,2]==level
    before=same&(abs(ctl.pos(base)[i]-q)<=5.)
    goal=same&(abs(aim[i]-q)<=5.)
    actual=same&(abs(ctl.pos(new)[i]-q)<=5.)
    c=Counter()
    for label,mask in [('gain',~before&actual),('loss',before&~actual),('miss',~before&~actual&same)]:
        c[label]=int(mask.sum())
        c[label+'_chasing']=int((mask&chasing[i]).sum())
        c[label+'_target_correct']=int((mask&goal).sum())
        c[label+'_new_proposal']=int((mask&select[i]).sum())
        c[label+'_previous_only']=int((mask&chasing[i]&~select[i]).sum())
    return c


def comparisons(w,p,slower,mode):
    s=w['screen']
    views=dict(baseline=s)
    states={}
    first=apply(w,slower,'far' if mode=='fast' else 'linear')
    views['context']=first
    for policy in ('pool','single'):
        states[policy]=operate(w,p,policy,'normal')
        normal=states[policy][0]
        views[policy]=normal
        for rel in ('recover','expire'):
            views[policy+'_'+rel]=operate(w,p,policy,rel)[0]
        views[policy+'_smooth']=apply(dict(w,screen=normal),s,'linear')
        # Filter only the movement added by the final layer. Preserve the earlier display.
        delta=views[policy+'_smooth']-s
        goal=first+delta
        proposal=ctl.pos(goal)
        now=proposal[0]
        for j in range(1,len(goal)):
            now+=follow.cap(proposal[j]-now,1.5)
            goal[j,:2]=now.real,now.imag
        views[policy+'_both']=goal
    return views,states


def main():
    signature0=signature()
    previous=read('evaluation')
    files=score.predictions()
    controls=ctl.load_control()
    before=ctl.read('views')
    inputs=ctl.manifest()
    log=dict(source=signature0,modes={})
    for mode in MODES:
        motion={}
        stats={k:Counter() for k in ('pool','single')}
        rows=[]
        for job in ctl.pm.jobs():
            w=verified(ctl.path(job,mode),controls)
            d=ctl.get(job,inputs)
            p=verified(score.file(job,mode,False),files)
            if mode=='fast':
                slower=verified(ctl.path(job,'full'),controls)['screen']
            else:
                slower=verified(initial(job,mode),before)['route']
            views,states=comparisons(w,p,slower,mode)
            with np.load(ctl.pm.source(job),allow_pickle=False) as f:
                y=f['POSI']
            i,q=ctl.pm.clock(d,y)
            for key,st in states.items():
                stats[key].update(diagnose(w['screen'],st,i,q,y[1:,3]))
            for key,v in views.items():
                motion.setdefault(key,Counter()).update(ctl.motion(w,v))
            rows.append(ctl.score_walk(job,d,views))
        print(mode)
        result=summarize(rows,motion)
        for k in ('baseline','pool','single'):
            for name in ('motion','scores','hands'):
                if result[name][k]!=previous['modes'][mode][name][k]:
                    raise ValueError('Changed policy')
        print(dict(stats['pool']),flush=True)
        log['modes'][mode]=dict(result,breakdown=stats)
    if signature()!=signature0:
        raise ValueError('Changed code')
    (OUT/'release.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
