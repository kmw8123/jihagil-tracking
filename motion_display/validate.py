"""Paired comparison on the 63 previously used development sequences."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from gap_control.ledger import returns
from route_lattice.validate import (load,trial,cache,output,jobs,MODES,score,package,paired,
                                     verify,checksum,ROOT)
from route_lattice.joint import mix,corrected
from route_vote.audit import source,clock
from .screen import replay,POLICIES

HERE=Path(__file__).resolve().parent


def reference_name(mode):
    return 'ramp_floor' if mode=='full' else 'ramp'


def diagnostic(d,z,views,y):
    i,truth=clock(d,y)
    prior=views['prior']
    floor=prior[i,2]==y[1:,3]
    raw=abs(z[i]-truth)<=5.
    close=floor&(abs(prior[i,0]+1j*prior[i,1]-truth)<=5.)
    lost=floor&raw&~close
    info={}
    for name,q in views.items():
        xy=q[:,0]+1j*q[:,1]
        hit=(q[i,2]==y[1:,3])&(abs(xy[i]-truth)<=5.)
        length=abs(np.diff(xy))
        slow=abs(d['active'][1:])<.2
        k=Counter(returns(q[:,2]))
        k.update(dict(ticks=len(q),slow=int(slow.sum()),slow_over_m=int((slow&(length>1.)).sum()),
                 over_cap=int((length>1.50001).sum()),late=int(lost.sum()),
                 fixed_late=int((lost&hit).sum()),new_late=int((close&raw&~hit).sum()),
                 old_screen_only_loss=int((close&~raw&~hit).sum()),
                 old_target_fail_fix=int((floor&~raw&~close&hit).sum()),
                 old_target_fail=int((floor&~raw&~close).sum()),
                 floor_gain=int((~floor&(q[i,2]==y[1:,3])).sum()),
                 floor_loss=int((floor&(q[i,2]!=y[1:,3])).sum())))
        if k['over_cap']:raise ValueError('Speed cap exceeded')
        info[name]=k
    return info


def one(job):
    if job not in jobs() or job[1]!='validation':raise ValueError('Development records only')
    predicted={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        z=mix(d,q)['ramp']
        views=replay(d,q,z)
        for v in views.values():np.testing.assert_array_equal(v[:,2],views['prior'][:,2])
        if mode=='full':
            views={k:corrected(job,d,v) for k,v in views.items()}
        old=load(trial(job,mode,'final'))[reference_name(mode)]
        np.testing.assert_allclose(views['prior'],old,atol=1.e-6,rtol=0.)
        predicted[mode]=d,z,views
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {m:(score(job,d,views),diagnostic(d,z,views,y)) for m,(d,z,views) in predicted.items()}


def route_cost(rows):
    # Group opposite directions together in each site. Persist aggregate costs only.
    groups={}
    for ref,travel,turns,_ in rows:
        group=groups.setdefault((ref[0],ref[1]),{})
        for k,stats in travel.items():
            q=group.setdefault(k,Counter())
            q.update(dict(distance=stats[1],imu=stats[2],pairs=turns[k+'_large_pairs'],
                          reversals=turns[k+'_reversals']))
    result={}
    for k in rows[0][1]:
        ratio=[];better=0;worse=0;fewer=0;more=0
        for g in groups.values():
            a,b=g['prior'],g[k]
            def r(q):return q['distance']/max(1.e-8,q['imu'])
            def t(q):return q['reversals']/max(1.,q['pairs'])
            ratio.append(r(b))
            better+=int(abs(r(a)-1.)>abs(r(b)-1.))
            worse+=int(abs(r(a)-1.)<abs(r(b)-1.))
            fewer+=int(t(a)>t(b))
            more+=int(t(a)<t(b))
        result[k]=dict(routes=len(groups),ratio_closer=better,ratio_further=worse,
            ratio_over_125=int((np.asarray(ratio)>1.25).sum()),p90_ratio=round(float(np.quantile(ratio,.9)),4),
            fewer_reversals=fewer,more_reversals=more)
    return result


def summarize(data):
    old=json.loads((ROOT/'route_lattice/joint.json').read_text('utf8'))
    results={}
    for mode in MODES:
        rows,flags=zip(*(r[mode] for r in data))
        result=package(list(rows))
        result['routes']=paired(list(rows))
        result['route_costs']=route_cost(rows)
        result['lag']={}
        for yr,table in result['scores'].items():
            earlier=old[mode]['scores'][yr][reference_name(mode)]
            for k in ('pass5','pass3','changes_joint','p90_m','floor_count','missing','median_m'):
                assert table['prior'][k]==earlier[k],(mode,yr,k)
        for k,s in result['scores']['all'].items():
            cost=Counter()
            for row in flags:cost.update(row[k])
            result['lag'][k]=dict(cost)
            print(mode,k,*[s[a] for a in ('pass5','pass3','changes_joint','gain','loss','p90_m')],
                  result['motion'][k]['ratio'],result['motion'][k]['reverse_pct'],
                  cost['fixed_late'],cost['new_late'],cost['slow_over_m'],flush=True)
        results[mode]=result
    return results


def signature():
    return {k:checksum(ROOT/k) for k in ('motion_display/screen.py','motion_display/validate.py',
        'route_lattice/joint.py','route_lattice/joint.json','route_lattice/joint_lock.json',
        'route_lattice/audit.json','route_lattice/bank.py','gap_control/adaptive.py',
        'corridor_bank/controller.py','walking_signal/screen.py','walking_signal/validate.py')}


def main():
    verify(HERE/'lock.json',signature())
    rows=[]
    for j,job in enumerate(jobs()):
        rows.append(one(job))
        if j%8==0:print('walk',j+1,flush=True)
    assert len(rows)==63
    verify(HERE/'validation.json',summarize(rows))


if __name__=='__main__':main()
