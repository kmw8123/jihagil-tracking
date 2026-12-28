"""Only called after the prediction hash and all prior comparisons match."""
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import numpy as np

from ..ipin.predict import check,read,sha
from ..ipin.score import paired
from unseen_site.metrics import score,stats

HOME=Path(__file__).resolve().parent


def causes(t,display,events,approvals,marks,values,arm):
    # First mark with a new surveyed floor. Prior survey times enter only here.
    stamps=marks[1:,0]
    latest=t.searchsorted(stamps,side='right')-1
    old=t[events]
    settled=t[approvals]
    grouped=Counter()
    for i in np.flatnonzero(values[:,2]):
        d,good=values[i,:2]
        if not np.isfinite(d):
            result='missing'
        elif not good:
            result='wrong_floor'
        elif d<=5:
            result='hit'
        else:
            result='wrong_horizontal'
        start,end=marks[i,0],stamps[i]
        def observed(q):
            return q.searchsorted(end,side='right')>q.searchsorted(start,side='right')
        phase='approval' if observed(settled) else 'immediate_only' if observed(old) else 'no_pressure_event'
        grouped[phase+'_'+result]+=1
    return grouped


def evaluate(runs,seal):
    check(read(HOME/'sealed.json')==seal,'Expected pre-scoring lock')
    for arm in ('joint','radio','delayed','settled','events','approvals'):
        h=sha256()
        for _,_,_,displays,events,approvals,_ in runs:
            q=events if arm=='events' else approvals if arm=='approvals' else displays[arm]
            h.update(q.tobytes())
        check(h.hexdigest()==seal['hashes'][arm],'Prediction changed before score')
    from unseen_site.source import label
    groups=defaultdict(lambda:defaultdict(list))
    diagnostics=defaultdict(Counter)
    for site,f,t,displays,events,approvals,pressure in runs:
        marks=label(f)
        for arm,x in displays.items():
            result=score(t,x,marks)
            diagnostics[arm].update(causes(t,x,events,approvals,marks,result,arm))
            roles=('all',site,site+('_pressure' if pressure else '_absent'),
                   'with_pressure' if pressure else 'no_pressure',
                   'has_approval' if approvals.any() else 'none_approved')
            for role in roles:
                groups[arm][role].append(result)
            for k,mask in [('first',result[:,2]>0),('ordinary',result[:,2]==0),
                           ('up',np.diff(marks[:,3])>0),('down',np.diff(marks[:,3])<0)]:
                if mask.any():
                    groups[arm][k].append(result[mask])
            for name,history in [('legacy',events),('delayed',approvals)]:
                updates=t[history]
                times=marks[1:,0]
                last=updates.searchsorted(times,side='right')-1
                phase=np.zeros(len(times),int)
                if len(updates):
                    phase=np.where(last<0,0,np.where(times-updates[last]<=10.,1,2))
                for k,code in enumerate(('before','first10s','later')):
                    if (phase==k).any():
                        groups[arm][name+'_'+code].append(result[phase==k])
    result={}
    for arm,sub in groups.items():
        result[arm]={}
        for k,items in sub.items():
            result[arm][k]=stats(items)|dict(vs_joint=paired(items,groups['joint'][k]),
                                              vs_radio=paired(items,groups['radio'][k]))
    prior=read(HOME.parent/'joint.json')['scores']
    radio=read(HOME.parent/'radio.json')['scores']['all']['recovery']
    check(all(stats(groups['joint'][k])==v['joint'] for k,v in prior.items()),'Joint counts changed')
    check(stats(groups['radio']['all'])==radio,'Radio counts changed')
    for arm,v in result.items():
        check(v['all']['points']==607 and v['first']['points']==39 and
              sum(diagnostics[arm].values())==39,'Lost references')
    return dict(locked_sha256=sha(HOME/'sealed.json'),development=True,independent=False,
                field_verified=False,facility_truth=False,first_mark_reasons=dict(diagnostics),
                scores=result)
