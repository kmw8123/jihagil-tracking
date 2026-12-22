"""Apply frozen timing decisions to every frame. Open real markers only for scoring."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from stride_field.records import pm,get,manifest,hashfile
from stride_field.replay import prediction,score_walk,summary,motion
from .train import read,trained,verified,HERE,OUT
from .audit import file,setup,pos
from .evidence import predict
from .steer import POLICIES,render


def replay(w,data,models):
    a,eligible,scores=predict(w,data,models)
    original=w['route']
    views={'baseline':original}
    events={}
    for key in POLICIES:
        view,fire,tracking=render(w,original,a,eligible,scores,key)
        views[key]=view
        events[key]=(fire,tracking)
    return views,events,a


def diagnose(inputs,job,w,a,views):
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    i,z=pm.clock(inputs,y)
    floor=y[1:,3]
    def hit(p):
        return (p[i,2]==floor)&(abs(pos(p)[i]-z)<=5.)
    field=a['ok'][i]&(a['level'][i]==floor)&(abs(a['position'][i]-z)<=5.)
    base=hit(views['baseline'])
    pre=hit(w['screen'])
    goal=field&~base&~pre
    wrong=~field&base&a['ok'][i]
    totals={}
    for key in POLICIES:
        final=hit(views[key])
        c=Counter(missed_despite_match=int(goal.sum()),repaired=int((goal&final).sum()),
                  gains_other=int((~base&~goal&final).sum()),wrong_anchor_loss=int((wrong&~final).sum()),
                  candidate_conflict=int(wrong.sum()))
        totals[key]=c
    return totals


def source():
    return {n:hashfile(HERE/n) for n in ('evaluate.py','steer.py','PLAN.md')}


def check():
    sig=manifest()
    ref,p=setup()
    meta,models=trained()
    files=read('views')
    audit=read('audit')
    if audit['source']!=hashfile(HERE/'audit.py') or audit['model']!=p['model']:
        raise ValueError('Check baseline')
    report=dict(source=source(),training=meta,modes={})
    for mode in pm.MODES:
        data=[]
        moves={k:Counter() for k in ('baseline',*POLICIES)}
        diagnostics={k:Counter() for k in POLICIES}
        for job in pm.jobs():
            d=get(job,sig)
            raw=prediction(job,p)
            w=verified(file(job,mode),files)
            views,events,a=replay(w,raw,models)
            for k,v in views.items():
                stats=motion(dict(w,screen=w['route']),v)
                if k in events:
                    fire,take=events[k]
                    stats.update(accepted=int(fire.sum()),pursuit=int(take.sum()))
                moves[k].update(stats)
            data.append(score_walk(job,d,views))
            for k,c in diagnose(d,job,w,a,views).items():
                diagnostics[k].update(c)
        scores=summary(data)
        hands=summary([r for r in data if r[0][0] in ('2018','2019')])
        for name,values in [('scores',scores),('hands',hands)]:
            old=ref['modes'][mode][name]['route']
            for k,v in old.items():
                if k!='vs_baseline' and values['baseline'][k]!=v:
                    raise ValueError('Baseline changed')
        for k,s in moves.items():
            s['ratio']=round(s.pop('distance')/s.pop('imu'),6)
            v=scores[k]
            if k in diagnostics:
                c=diagnostics[k]
                if c['missed_despite_match']!=audit['modes'][mode]['counts']['still_wrong']:
                    raise ValueError('Denominator drift')
                if c['repaired']+c['gains_other']!=v['vs_baseline']['5m']['gain']:
                    raise ValueError('Incompatible gains')
            print(mode,k,v['pass3'],v['pass5'],v['changes_joint'],v['median_m'],v['p90_m'],
                  s['reverse'],s.get('accepted',0),v['vs_baseline']['5m']['gain'],
                  v['vs_baseline']['5m']['loss'],flush=True)
        report['modes'][mode]=dict(scores=scores,hands=hands,motion=moves,diagnostics=diagnostics)
    if source()!=report['source'] or trained()[0]!=meta:
        raise ValueError('Evaluation changed')
    (OUT/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
