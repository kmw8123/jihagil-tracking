"""Use floorplan calibration and training-only outside readings. Score indoor and outside apart."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import replay,evaluate,outline,exterior,guard
from .storage import (SITE,pm,verified,get,manifest,read,save,ctl,version,train_fixes,MODES)


def signature():
    return dict(version('outline','exterior','guard','map_eval'),score=evaluate.signature())


def coverage(y,q,idx,view,spin,seen,plan):
    z=np.r_[q[0],q]
    z[0]=spin
    stats=Counter()
    for j in np.flatnonzero(np.diff(y[:,3])):
        key=tuple(y[j,1:])+(y[j+1,3],)
        outer=bool(plan.outside(z[j])>0 and plan.outside(z[j+1])>0)
        a=view[idx[j]]
        good=a[2]==y[j+1,3]
        near=abs(complex(*a[:2])-q[j])<=5.
        stats.update(total=1,known=int(key in seen),both_outside=int(outer),
                     outside_joint_error=int(outer and not (good and near)),
                     outside_wrong_both=int(outer and not good and not near),
                     outside_wrong_level=int(outer and not good),
                     outside_not_seen=int(outer and key not in seen))
    return stats


def main():
    src=signature()
    sig=manifest()
    baseline=read('evaluation')
    origin=get((SITE,'train',0),sig)['origin']
    plan,cal=outline.plan(origin)
    marks=list(train_fixes(SITE))
    anchors=outline.landmarks(plan,marks,origin)
    seen={tuple(y[k,1:])+(y[k+1,3],) for y in marks for k in np.flatnonzero(np.diff(y[:,3]))}
    frozen=read('replay')
    if frozen['source']!=replay.signature():
        raise ValueError('Changed baseline')
    log=dict(source=src,calibration=cal,points=len(anchors[0]),checks=0,modes={})
    people=[]
    pressure=[]
    rows={m:[] for m in MODES}
    stats={m:{} for m in MODES}
    switches={m:{} for m in MODES}
    count={m:Counter() for m in MODES}
    masks=[]
    for job in pm.jobs():
        d=get(job,sig)
        active_site=job[0]==SITE
        if active_site:
            with np.load(pm.source(job),allow_pickle=False) as raw:
                gnss=raw['GNSS']
            np.testing.assert_array_equal(d['origin'],origin)
            gps=exterior.locate(d['t'],gnss,origin)
        frozen_job={}
        for m in MODES:
            f=verified(replay.path(job,m),frozen['files'])
            w=pm.load(pm.cache(job,'full' if m=='fast' else m))
            s=f['baseline']
            if active_site:
                v=w['active']
                views,on,loc=exterior.replays(plan,anchors,s,v,gps)
                views.update(guard.alternatives(plan,anchors,s,v,gps))
                if m=='fast':
                    n=len(s)//2
                    fixes=exterior.locate(d['t'][:n],gnss[gnss[:,0]<=d['t'][n-1]],origin)
                    early=exterior.replays(plan,anchors,s[:n],v[:n],fixes)[0]
                    early.update(guard.alternatives(plan,anchors,s[:n],v[:n],fixes))
                    for k in views:
                        np.testing.assert_array_equal(views[k][:n],early[k])
                    log['checks']+=1
                count[m].update(eligible=int(gps[1].sum()),trusted=int(loc.sum()),
                                active=int(on.sum()),gps_active=int((on&loc).sum()))
            else:
                views={k:s for k in ('baseline','joint','floor','position','without_gps','guarded','longer','propagated')}
            if m=='full':
                pressure.append(bool(f['pressure']) if active_site else None)
                common=dict(w,screen=s)
            evaluate.measure(dict(w,screen=s),views,stats[m],switches[m])
            frozen_job[m]=views
        with np.load(pm.source(job),allow_pickle=False) as raw:
            y=raw['POSI']
        people.append(evaluate.audit.details(job,d,common,y))
        idx,q=pm.clock(d,y)
        is_outer=plan.outside(q)>0 if active_site else np.zeros(len(idx),bool)
        masks.append(is_outer)
        if active_site:
            u=outline.xy(y[:1],origin)[0]
        for m,views in frozen_job.items():
            rows[m].append(ctl.score_walk(job,d,views))
            if active_site:
                count[m].update(coverage(y,q,idx,views['baseline'],complex(*u),seen,plan))
    for m in MODES:
        group=evaluate.summary(rows[m],people,pressure,stats[m],switches[m])
        if group['scores']['baseline']!=baseline['modes'][m]['scores']['baseline']:
            raise ValueError('Different previous score')
        main_rows=np.concatenate(masks)
        areas={}
        print(m,'5m,3m,floor,changes,10s, gain/loss, outside, remaining',flush=True)
        for k,r in group['scores'].items():
            a=np.vstack([table[k] for _,table in rows[m]])
            regions={}
            for name,flag in [('outside',main_rows),('rest',~main_rows)]:
                x=a[flag]
                regions[name]=dict(n=len(x),pass3=int(x[:,0].sum()),pass5=int(x[:,1].sum()),
                    floor=int(x[:,2].sum()),both_wrong=int(((x[:,2]==0)&(x[:,3]==0)).sum()))
            areas[k]=regions
            z=r['vs_baseline']['5m']
            c=group['switches'][k]
            print(k,r['pass5'],r['pass3'],r['floor_count'],c['changes'],c['10s'],
                  z['gain'],z['loss'],regions['outside']['pass5'],regions['rest']['pass5'])
        group.update(areas=areas,counters=count[m])
        log['modes'][m]=group
    print(cal,count['fast'],flush=True)
    if signature()!=src or log['checks']!=24:
        raise ValueError('Changed map')
    save('map',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
