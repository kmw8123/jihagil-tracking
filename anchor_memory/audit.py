"""Retrospective displacement attribution. No labels are sent to a controller."""
from collections import Counter
from threadpoolctl import threadpool_limits
import numpy as np
from signal_match.score import seq,known,undirected
from . import base as b


def cause(observed,truth):
    # For non-degenerate chords, split squared error into radial and directional terms.
    if abs(truth)<1.:
        return 'return'
    if abs(observed)<.1:
        return 'length'
    length=(abs(observed)-abs(truth))**2
    angle=abs(observed-truth)**2-length
    return 'direction' if angle>length else 'length'


def analyze(job,w,v,s,y,bank):
    old=w['fast']
    a,q=b.p.pm.clock(w,y)
    raw=b.meters(y,w['origin'])
    gt=raw[:,0]+1j*raw[:,1]
    codes=seq(y)
    fixes,edges,_=known(job[0])
    tags=b.tags(old,s,v,q,a,y[1:,3])
    z=b.xy(s)
    u=v.cumsum()
    start=b.before(s[:,2])
    current=b.xy(old)
    for j,(t,k) in enumerate(zip(a,tags),1):
        m=bank.setdefault(k,dict(count=Counter(),years=Counter(),episodes=set(),groups=set(),places=set(),series=[]))
        m['years'][job[0]]+=1
        m['episodes'].add(job)
        m['places'].add((job[0],codes[j]))
        m['groups'].add((job[0],undirected(codes)))
        c=m['count']
        c.update(marks=1)
        flag=lambda name,x:c.update({name:int(x)})
        l=a[j-2] if j>1 else 0
        prev=gt[j-1]
        target=gt[j]
        actual=target-prev
        displayed=z[t]-z[l]
        inertial=u[t]-u[l]
        same=y[j-1,3]==y[j,3]
        flag('transition',not same)
        flag('known_place',codes[j] in fixes)
        flag('known_edge',undirected(codes[j-1:j+1]) in edges)
        flag('previous_close',abs(z[l]-prev)<=5. and s[l,2]==y[j-1,3])
        flag('previous_estimate_plus_motion',abs(z[l]+inertial-target)<=5.)
        flag('previous_estimate_motion_unbroken',l>=start[t] and abs(z[l]+inertial-target)<=5.)
        flag('previous_truth_plus_motion',abs(prev+inertial-target)<=5.)
        flag('previous_truth_plus_display',abs(prev+displayed-target)<=5.)
        flag('prior_miss',abs(displayed-actual)<=5. and abs(z[t]-target)>5.)
        flag('display_minus_motion_gt5',abs(displayed-inertial)>5.)
        flag('short_before',t<10)
        flag('short_after',t+10>=len(z))
        flag('complete',(t>=10 and t+10<len(z)))
        flag('both_displacements_small',abs(actual)<1. and abs(inertial)<1.)
        flag('too_far_for_clock',abs(z[t]-target)>5.+3.*(y[j,0]-w['t'][t]))
        if s[t,2]==y[j,3] and abs(z[t]-target)>5.:
            near=(abs(z-target)<=5.)&(s[:,2]==s[t,2])
            c['updated_'+b.window(near,t,10)]+=1
        for kind,d in [('screen',displayed),('inertial',inertial)]:
            c[kind+'_'+cause(d,actual)]+=1
        m['series'].append([abs(z[t]-target),abs(current[t]-target),abs(z[l]-prev),
                         abs(displayed-actual),abs(inertial-actual),abs(displayed-inertial),y[j,0]-w['t'][t]])
        for seconds in (4,10,20,40,60):
            left=max(start[t],t-2*seconds)
            errors=abs(z[left:t+1]+u[t]-u[left:t+1]-target)
            flag('lag_'+str(seconds),errors[0]<=5. and s[t,2]==y[j,3])
            flag('best_'+str(seconds),errors.min()<=5. and s[t,2]==y[j,3])


def main():
    src=b.version('audit')
    data=b.Archive()
    stats={}
    for job in b.p.pm.jobs():
        w=data.raw(job)
        s,v,r=data.screen(job,w,'fast')
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        analyze(job,w,v,s,y,stats)
    for k,m in stats.items():
        for group in ('episodes','groups','places'):
            m[group]=len(m[group])
        med=np.median(m.pop('series'),axis=0).round(4)
        m['median']=dict(zip(('error','old_error','previous_error','display_deviation',
                              'imu_deviation','correction','clock_seconds'),med.tolist(),strict=True))
    if sum(q['count']['marks'] for q in stats.values())!=691 or stats['hit']['count']['marks']!=650:
        raise ValueError('Marker mismatch')
    print(stats['neither'])
    print(stats['hit']['count'])
    b.dump('audit',dict(source=src,groups=stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
