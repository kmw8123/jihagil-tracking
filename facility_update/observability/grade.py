"""Retrospective observability audit. No inference, training, or candidate selection."""
from collections import Counter,defaultdict
import numpy as np
from unseen_site.metrics import score,stats
from .observe import p,check,HOME,H,TH,digest


def signal(z):
    if not np.isfinite(z):return 'missing'
    if z<=-TH:return 'opposite'
    if z<=.25*H:return 'weak_or_unclear'
    if z<=TH:return 'right_sign_below_threshold'
    return 'right_sign_over_threshold'


def pressure_class(d,i,j,old,goal):
    sense=np.sign(goal-old)
    if d['PRES'][j]>1.2 or not np.isfinite(d['pressure'][j]) or not d['raw'][j]>0:
        return 'stale_or_invalid'
    if i<0 or d['pred'][i,2]!=old:return 'previous_already_wrong'
    if not d['on_map'][j]:return 'outside_map'
    ref,z,level,pending=d['state'][j]
    if level==goal:return 'display_not_updated'
    if pending==sense:return 'second_tick_pending'
    if (goal-level)*sense<0:return 'overshoot'
    if abs(goal-old)>1 and (level-old)*sense>0:return 'partial_multifloor'
    if signal(sense*z)=='right_sign_below_threshold':
        if sense*(-8434.5*np.log(d['raw'][j]/ref))>TH:return 'raw_crossed_median_below'
    return signal(sense*z)


def radio_class(d,j,goal):
    if np.isinf(d['age'][j]):return 'no_registered_observation'
    if d['age'][j]>2.5:return 'stale'
    t=d['time']
    fresh=np.flatnonzero((t[:j+1]>=t[j]-2.5)&np.isfinite(d['fix'][:j+1]))
    if not len(fresh):return 'no_valid_fix'
    latest=fresh[-1]
    if d['fix'][latest]!=goal:return 'other_floor'
    return 'goal_'+d['reason'][latest]


def proxies(d,j):
    lo=max(0,j-15)
    q=slice(lo,j+1)
    th=d['heading'][q]
    yaw=th[np.isfinite(th)]
    turn=False
    if len(yaw)>=12:
        turn=bool(np.ptp(np.unwrap(yaw))>=np.pi*.5)
    return dict(points=1,accel=int((d['ACCE'][q]<=.16).mean()>=.75),
                gyro=int((d['GYRO'][q]<=.16).mean()>=.75),
                orientation=int(len(yaw)>=12),
                active=int(((d['energy'][q]>.12)&d['ok'][q]).mean()>=.5),
                turn90=int(turn),near5=int(d['stairs'][q].min()<=5),
                fix=int(np.isfinite(d['fix'][q]).any()),
                strong_fix=int((~np.isin(d['reason'][q],['wide','unmapped','no_fix','baro'])).any()),
                last_tick_fix=int(np.isfinite(d['fix'][j])))


def support():
    out={}
    for split,group in [('train',p.src.TRAIN),('validation',p.src.VAL)]:
        for site,f in p.src.files(group):
            count=out.setdefault(split+'_'+site,Counter())
            y=p.src.label(f)
            w=p.src.view(site,f)
            t=w['t']
            count['walks']+=1
            for a,b in zip(y,y[1:]):
                lo,hi=t.searchsorted([a[0],b[0]],side='right')
                if hi<=lo or b[0]-a[0]<=0:
                    count['insufficient_time']+=1
                    continue
                kind='same' if b[3]==a[3] else 'shift'
                count[kind]+=1
                if kind=='shift':
                    count['up' if b[3]>a[3] else 'down']+=1
                    count['multi']+=int(abs(b[3]-a[3])>1)
                good=w['valid'][lo:hi].mean()>=.9 and hi-lo>=1.8*(b[0]-a[0])
                count[kind+'_imu_valid']+=int(good)
                count[kind+'_no_pressure']+=int(good and not np.isfinite(w['p'][lo:hi+1]).any())
                count[kind+'_no_gyro']+=int(good and not w['hasgyro'])
                count[kind+'_both_missing']+=int(good and not w['hasgyro'] and not np.isfinite(w['p'][lo:hi+1]).any())
    return out


def grade(rows,seal):
    check(p.read(HOME/'seal.json')==seal and digest(rows)==seal['diagnostic'],'Unlocked observations')
    causes=defaultdict(Counter)
    signal_table=defaultdict(Counter)
    audit=defaultdict(Counter)
    allpts=[]
    for site,f,d in rows:
        t=d['time']
        pred=d['pred']
        y=p.src.label(f)
        e=score(t,pred,y)
        allpts.append(e)
        for k,(a,b) in enumerate(zip(y,y[1:])):
            i,j=t.searchsorted([a[0],b[0]],side='right')-1
            same=a[3]==b[3]
            old,goal=a[3],b[3]
            if j<0 or not np.isfinite(e[k,0]):
                if not same:causes['missing']['missing']+=1
                continue
            absent=np.isinf(d['PRES'][j])
            if absent:
                signal_table[site+('_same' if same else '_shift')].update(proxies(d,j))
            if same:continue
            correct=bool(e[k,1])
            arm='no_pressure' if absent else 'pressure'
            group=arm+('_correct' if correct else '_wrong')
            c=audit[group]
            c['points']+=1
            c['up' if goal>old else 'down']+=1
            c['single_floor']+=int(abs(goal-old)==1)
            c['previous_wrong']+=int(i>=0 and pred[i,2]!=old)
            c['prior_still_shown']+=int(pred[j,2]==old)
            c['fewer_than_two_ticks']+=int(j-i<2)
            c['target_seen_at_any_tick']+=int((pred[i+1:j+1,2]==goal).any())
            c['xy_5m']+=int(e[k,0]<=5)
            c['interval_max_5s']+=int(b[0]-a[0]<=5)
            c['interval_max_10s']+=int(b[0]-a[0]<=10)
            c['sensor_age_over_1_2s']+=int(d['PRES'][j]>1.2)
            c['valid_fixes']+=int(np.isfinite(d['fix'][i+1:j+1]).any())
            ids=np.flatnonzero(d['fix'][i+1:j+1]==goal)+i+1
            c['target_fixes']+=int(len(ids)>0)
            c['target_strong']+=int((~np.isin(d['reason'][ids],['wide','unmapped','baro'])).any())
            if absent:
                kind=radio_class(d,j,goal)
                c['fresh_scanner']+=int(d['scanner'][j]<=2.5)
                c['fresh_registered']+=int(d['age'][j]<=2.5)
                c['scanner_since_previous']+=int(d['scanner'][j]<t[j]-a[0])
                c['prev_match_since_previous']+=int((d['fix'][i+1:j+1]==old).any())
                c['goal_or_previous_never_observed']+=int(not len(ids) and not (d['fix'][i+1:j+1]==old).any())
                c['latest_only_matches_previous']+=int(d['fix'][j]==old)
                c['any_fix_outside_goal']+=int((np.isfinite(d['fix'][i+1:j+1])&(d['fix'][i+1:j+1]!=goal)).any())
                c['late_strong_goal']=int(c['late_strong_goal'])+int(any(d['reason'][u]=='first' and t[j]-t[u]<1 for u in ids))
                for why in ('first','too_soon','map_time','accepted','wide'):
                    c['goal_'+why]+=int((d['reason'][ids]==why).any())
            else:
                kind=pressure_class(d,i,j,old,goal)
                sign=np.sign(goal-old)
                ref,z,level,pending=d['state'][j]
                c['current_ref_'+signal(z*sign)]+=1
                c['raw_ref_'+signal(sign*-8434.5*np.log(d['raw'][j]/ref))]+=1
                c['independent_ticks']+=int(j>0 and d['PRES'][j]<.5)
                c['pending']=c['pending']+int(pending==sign)
                if i>=0 and np.isfinite(d['pressure'][i]):
                    dz=-8434.5*np.log(d['pressure'][j]/d['pressure'][i])*sign
                    c['mark_delta_'+signal(dz)]+=1
                    c['mark_magnitude_below_required']+=int(dz<=(abs(goal-old)-.35)*H)
                    c['raw_mark_delta_'+signal(-8434.5*np.log(d['raw'][j]/d['raw'][i])*sign)]+=1
                    c['prior_ref_opposes']+=int(sign*(-8434.5*np.log(d['pressure'][i]/ref))<-.25*H)
            causes[arm]['correct' if correct else kind]+=1
    total=stats(allpts)
    check(total==p.read(HOME.parent/'joint.json')['scores']['all']['joint'],'Wrong baseline')
    check(sum(sum(k.values()) for k in causes.values())==39 and
          sum(k.get('correct',0) for k in causes.values())==14,'Wrong coverage')
    return dict(development=True,field=False,training=False,seal=p.sha(HOME/'seal.json'),
                all=total,causes=dict(causes),by_evidence=dict(audit),pressureless_proxy=dict(signal_table),
                training_inventory=support())
