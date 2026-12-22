"""Paired check of movement-based search, angular transport, and inertial smoothing."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing.audit import admissible,file
from .control import (HERE,OUT,ARMS,pm,hashfile,get,manifest,load_control,read,verified,path,
                     setup,prediction,result,pos,motion,score_walk,summary,adjust)
from . import fit
from .align import alternatives
from .filter import apply


def sources():
    return {k:hashfile(HERE/(k+'.py')) for k in ('control','diagnose','align','filter','evaluate')}


def retrieved(job,d,ref,new,proposals,view):
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    i,truth=pm.clock(d,y)
    same=view[i,2]==y[1:,3]
    wrong=same&(abs(pos(view)[i]-truth)>5.)
    def near(r):
        return ((abs(r['z'][i]-truth[:,None])<=5.)&(r['route'][i]>0.)
                &(r['level'][i,None]==y[1:,3,None])).any(1)
    a,b=near(ref),near(new)
    c=Counter()
    for label,mask in [('all',np.ones(len(i),bool)),('on_miss',wrong)]:
        for k,flag in [('old',a),('new',b),('either',a|b),('new_only',b&~a),('old_only',a&~b)]:
            c[label+'_'+k]=int((mask&flag).sum())
        for k,u in proposals.items():
            ok=u['ok'][i]&(u['level'][i]==y[1:,3])&(abs(u['position'][i]-truth)<=5.)
            c[label+'_'+k+'_selected']=int((mask&ok).sum())
            c[label+'_'+k+'_strong']=int((mask&ok&(u['confidence'][i]>.57)).sum())
    return c


def alt_screen(w,a):
    eligible=admissible(w,a)&a['ok']&(abs(a['position']-pos(w['screen']))>=.75)
    return adjust(w,w['route'],a,eligible,False)


def render(w,early,proposals):
    s=w['screen']
    views=dict(baseline=s)
    for policy in ('mean','trend','brake'):
        views[policy]=apply(w,s,policy)
    if early is not None:
        for k,u in proposals.items():
            v=alt_screen(early,u)
            if k=='absolute':
                np.testing.assert_allclose(v,s,rtol=0.,atol=1.e-7)
                continue
            views[k]=v
        views['fused_brake']=apply(w,views['fused'],'brake')
    return views


def summarize(rows,activity):
    stats=summary(rows)
    hands=summary([r for r in rows if r[0][0] in ('2018','2019')])
    for key,v in activity.items():
        if v['ticks']!=56533 or stats[key]['references']!=691:
            raise ValueError('Partial replay')
        v['ratio']=round(v.pop('distance')/v.pop('imu'),6)
        m=stats[key]
        print(key,m['pass3'],m['pass5'],m['changes_joint'],m['p90_m'],
              v['reverse'],v['reverse_2s'],v['low_motion_jump'],
              m['vs_baseline']['5m']['gain'],m['vs_baseline']['5m']['loss'],flush=True)
    return dict(scores=stats,motion=activity,hands=hands)


def inputs():
    sig=result('matched')
    model=fit.model()[0]
    if sig['model']!=model['model'] or sig['survey']!={y:u['sha256'] for y,u in fit.trained()[0]['sites'].items()}:
        raise ValueError('Stale match')
    return sig['files'],model


def main():
    newfiles,model=inputs()
    _,old=setup()
    log=dict(source=sources(),training=model,diagnosis=result('audit'),modes={})
    filelist=load_control()
    history=read('views')
    sig=manifest()
    rows={m:[] for m in ARMS}
    smooth={m:{} for m in ARMS}
    notes={m:Counter() for m in ARMS}
    for i,job in enumerate(pm.jobs()):
        d=get(job,sig)
        r=prediction(job,old)
        u=verified(fit.path(job),newfiles)
        a=alternatives(r,u)
        for mode in ARMS:
            w=verified(path(job,mode),filelist)
            early=verified(file(job,mode),history) if mode!='fast' else None
            views=render(w,early,a)
            for k,v in views.items():
                smooth[mode].setdefault(k,Counter()).update(motion(w,v))
            rows[mode].append(score_walk(job,d,views))
            notes[mode].update(retrieved(job,d,r,u,a,w['screen']))
        if i%15==14:
            print('walks',i+1,flush=True)
    for mode in ARMS:
        print(mode)
        s=summarize(rows[mode],smooth[mode])
        if s['scores']['baseline']!=log['diagnosis']['modes'][mode]['score']:
            raise ValueError('Old control mismatch')
        log['modes'][mode]=dict(s,coverage=notes[mode])
        if mode=='full':
            print('candidate',dict(notes[mode]))
    if log['source']!=sources() or log['diagnosis']['source']!=sources()['diagnose']:
        raise ValueError('Source changed')
    (OUT/'evaluation.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
