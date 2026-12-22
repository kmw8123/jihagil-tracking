"""Score all displays at the original markers. Never use labels in event generation."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn import audit
from gap_control.ledger import returns
from . import replay,predict,winding
from .imu import counts
from .storage import (SITE,HERE,MODES,save,read,pm,version,get,manifest,features,
                      ctl,verified,ref)


def signature():
    return dict(version('evaluate'),replay=replay.signature())


def prior():
    return json.loads((HERE.parent/'correction_value'/'metrics.json').read_text('utf8'))['adaptive']


def summary(rows,people,pressure,stats,screen):
    scopes={'scores':rows,'hands':[r for r in rows if r[0][0] in ('2018','2019')],
            'site':[r for r in rows if r[0][0]==SITE]}
    for condition,label in [(False,'absent'),(True,'present')]:
        scopes[label]=[r for r,p in zip(rows,pressure,strict=True) if p==condition]
    out={name:ctl.summary(group) for name,group in scopes.items()}
    for name,s in stats.items():
        s['ratio']=round(s.pop('distance')/s.pop('imu'),6)
    out.update(strata=audit.aggregate(rows,people),switches=screen,motion=stats)
    return out


def measure(w,views,stats,screen):
    for key,s in views.items():
        # The motion-only checker expects the same floor. Keep the actual new floors
        # for the transition counter and all positional metrics.
        ref=w['screen'].copy()
        ref[:,2]=s[:,2]
        stats.setdefault(key,Counter()).update(ctl.motion(dict(w,screen=ref),s))
        c=screen.setdefault(key,Counter())
        c.update(returns(s[:,2]))
        c.update(changed_ticks=int((s[:,2]!=w['screen'][:,2]).sum()))


def diagnostics(job,y,d,data,raw,turn,stats):
    end,sign=ref(y,d['t'])
    spin=winding.signs(d['t'],y,features(job,d['t'])[1])[1]
    for k,p in [('direction',raw),('turn',turn),('direct_map',data['directlink']),
                ('turn_map',data['turnlink'])]:
        s=counts(p,end,spin if k=='turn' else sign)
        stats.setdefault(k,Counter()).update(s)
        mode='present' if data['pressure'] else 'absent'
        stats.setdefault(k+'_'+mode,Counter()).update(s)


def main():
    src=signature()
    log=dict(source=src,modes={})
    frozen=read('replay')
    if frozen['source']!=replay.signature():
        raise ValueError('Stale display')
    refstats=prior()
    raw=predict.predictions()
    turn=read('wind_pred')
    people=[]
    pressure=[]
    rows={m:[] for m in MODES}
    stats={m:{} for m in MODES}
    screen={m:{} for m in MODES}
    diag={m:{} for m in MODES}
    sig=manifest()
    for job in pm.jobs():
        d=get(job,sig)
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        idx,_=pm.clock(d,y)
        if np.any(y[1:,0]-d['t'][idx]>.501):
            raise ValueError('Measurement stale')
        if job[0]==SITE:
            a=verified(predict.path(job),raw['files'])['signal']
            b=verified(winding.path(job),turn['files'])['signal']
        for m in MODES:
            data=verified(replay.path(job,m),frozen['files'])
            views={k:data.get(k,data['baseline']) for k in ('baseline',*replay.NAMES)}
            if job[0]==SITE:
                if not set(views).issubset(data):
                    raise ValueError('Missing branch')
                diagnostics(job,y,d,data,a,b,diag[m])
            w=pm.load(pm.cache(job,'full' if m=='fast' else m))
            w=dict(w,screen=data['baseline'])
            if m=='full':
                people.append(audit.details(job,d,w,y))
                pressure.append(bool(data['pressure']) if job[0]==SITE else None)
            measure(w,views,stats[m],screen[m])
            rows[m].append(ctl.score_walk(job,d,views))
    for m in MODES:
        out=summary(rows[m],people,pressure,stats[m],screen[m])
        for k in ('scores','hands','strata'):
            a,b=out[k]['baseline'].copy(),refstats['modes'][m][k]['persistent'].copy()
            a.pop('vs_baseline',None)
            b.pop('vs_baseline',None)
            if a!=b:
                raise ValueError('Base drift '+k)
        out.update(events=diag[m])
        log['modes'][m]=out
        print(m,'5m, 3m, floor, first, changes, 10s, gain, loss')
        for key,r in out['scores'].items():
            c=out['switches'][key]
            print(key,r['pass5'],r['pass3'],r['floor_count'],r['changes_joint'],c['changes'],c['10s'],
                  r['vs_baseline']['5m']['gain'],r['vs_baseline']['5m']['loss'],flush=True)
    print(diag['fast'],flush=True)
    if src!=signature():
        raise ValueError('Changed code')
    save('evaluation',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
