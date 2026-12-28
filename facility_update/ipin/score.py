"""Score all sealed forecasts only after completing the nine replays."""
from collections import defaultdict
import numpy as np

from .predict import HERE, ARMS, collect, read, check, src
from unseen_site.metrics import score, stats


def allocations(t,events,references):
    times=references[1:,0]
    updates=t[events]
    if not len(updates):
        return np.zeros(len(times),dtype=int)
    idx=updates.searchsorted(times,side='right')-1
    return np.where(idx<0,0,np.where(times-updates[idx]<=10,1,2))


def paired(new,old):
    def hits(v):
        return (v[:,0]<=5)&(v[:,1]==1)
    wins=losses=up=down=0
    for current,previous in zip(new,old,strict=True):
        a,b=hits(current),hits(previous)
        wins+=int(sum(a&~b))
        losses+=int(sum(~a&b))
        up+=int(a.sum()>b.sum())
        down+=int(a.sum()<b.sum())
    return dict(gain=wins,loss=losses,walks_up=up,walks_down=down)


def summarize():
    document=read(HERE/'locked.json')
    actual,data=collect(prefix=False)
    check(document==actual,'Unsealed forecast')
    # Ground truth is used only from this point, after all site forecasts are fixed.
    from unseen_site.source import label
    bins={a:defaultdict(list) for a in ARMS}
    for site,f,t,tracks,events,baro in data:
        marks=label(f)
        phase=allocations(t,events,marks)
        for arm in ARMS:
            q=score(t,tracks[arm],marks)
            groups=bins[arm]
            for key in (site,'all','has_baro' if baro else 'no_baro',
                        'walks_updated' if events.any() else 'walks_unaffected'):
                groups[key].append(q)
            for k,name in enumerate(('before_or_no_event','within_10s','after_10s')):
                if (phase==k).any():
                    groups[name].append(q[phase==k])
    previous=read(src.HERE/'report.json')['scores'][ARMS[0]]
    measures={k:stats(bins[ARMS[0]][k]) for k in [*src.EVAL,'all']}
    check(all(previous[k]==m for k,m in measures.items()),'Different baseline')
    check(measures['all']['hit5']==123 and measures['all']['points']==607,'Different denominator')
    out={}
    for arm,groups in bins.items():
        out[arm]={}
        for group,value in groups.items():
            out[arm][group]=stats(value)|paired(value,bins[ARMS[0]][group])
            check(out[arm][group]['floor']==out[ARMS[0]][group]['floor'],'Floor drift')
        for key in ('before_or_no_event','walks_unaffected'):
            check(out[arm][key]==out[ARMS[0]][key],'Unexpected unexposed change')
    return dict(development_reuse=True,independent_test=False,field_verified=False,
                event_type_known=False,baseline_reproduced=True,scores=out)


if __name__=='__main__':
    result=summarize()
    src.save_json(HERE/'summary.json',result)
    for arm,groups in result['scores'].items():
        print(arm,groups['all'])
