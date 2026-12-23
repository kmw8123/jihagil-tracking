"""Separate lack of barometer samples from incorrect floors, after replay only."""
from collections import Counter,defaultdict
import numpy as np
from . import switches as sw,check,read,save,stamp


def version():
    return sw.version()|stamp('switches.json pressure.py ../tracking/evaluate.py ../signal_match/train.py')


def categorize(t,path,y,origin):
    scores=sw.e.ev.evaluate(t,path,y,origin)
    if (not np.isfinite(scores).all() or np.any(np.diff(t)<=0)
            or not np.isfinite(path).all() or len(path)!=len(t)):
        raise ValueError('Incomplete positions')
    result=Counter(walks=1)
    ix=t.searchsorted(y[1:,0],'right')-1
    for j,(k,(d,matched,different)) in enumerate(zip(ix,scores,strict=True)):
        a,b=y[j,3],y[j+1,3]
        result['marks']+=1
        result['joint']+=int(matched and d<=5)
        result['right_floor']+=int(matched)
        result['changed']+=int(different)
        result['same_floor_xy_miss']+=int(matched and d>5)
        if matched:
            continue
        result['wrong_floor']+=1
        if not different:
            result['miss_unchanged']+=1
            continue
        key='old' if path[k,2]==a else 'other'
        result[key]+=1
        result[key+('_up' if a<b else '_down')]+=1
        result[key+'_xy_within5']+=int(d<=5)
        first=ix[j-1] if j else 0
        result[key+'_no_switch']+=int(np.all(path[first:k+1,2]==path[k,2]))
        # Sparse labels cannot establish actual recovery or transition timestamps.
        # Check only whether the display later shows the target at least once.
        stop=min(t[-1],y[j+2,0]) if j+2<len(y) else t[-1]
        end=y[j+1,0]+10.
        seen=(t>y[j+1,0])&(t<=min(stop,end))&(path[:,2]==b)
        if seen.any():
            follow='seen10'
        elif stop<end:
            follow='short'
        else:
            follow='absent10'
        result[key+'_'+follow]+=1
    return result


def validate(mode,rows):
    ref=read('switches')['results'][mode]
    expected=read('results-'+mode)['values']['prior']['scores']
    check(set(rows)=={'with','none','with2022','none2022'},'Pressure groups')
    for r in rows.values():
        check(r['marks']==r.get('wrong_floor',0)+r['right_floor']
              and r.get('wrong_floor',0)==sum(r.get(k,0) for k in ('miss_unchanged','old','other'))
              and r['joint']+r['same_floor_xy_miss']==r['right_floor']
              and 0<=r['changed']<=r['marks'],'Incomplete error partition')
        for k in ('old','other'):
            n=r.get(k,0)
            check(n==sum(r.get(k+'_'+a,0) for a in ('up','down'))
                  and n==sum(r.get(k+'_'+a,0) for a in ('seen10','short','absent10'))
                  and 0<=r.get(k+'_no_switch',0)<=n and 0<=r.get(k+'_xy_within5',0)<=n,
                  'Unaccounted new floor')
    total=Counter(rows['with'])+Counter(rows['none'])
    check(total['walks']==63 and total['marks']==691 and total['changed']==98
          and total['joint']==expected['pass5'] and total['right_floor']==expected['floor_count']
          and total['old']==ref['new_old'] and total['other']==ref['new_different']
          and rows['with2022']['marks']==rows['none2022']['marks']==144,'Pressure references')


def main():
    src=version()
    out={}
    for mode in sw.MODES:
        files=sw.e.p.ready(mode)
        rows=defaultdict(Counter)
        for site in sw.SITES:
            for i in range(sw.e.p.count(site)):
                record=sw.e.p.load(mode,site,i,files)
                with np.load(sw.e.ev.p.pm.source((site,'validation',i)),allow_pickle=False) as f:
                    baro=f['PRES']
                    check(baro.ndim==2 and baro.shape[1]==2,'Unexpected pressure array')
                    kind='with' if np.isfinite(baro).all(1).any() else 'none'
                    y=f['POSI']
                summary=categorize(record['t'],record['base'],y,record['origin'])
                rows[kind].update(summary)
                if site=='2022':
                    rows[kind+'2022'].update(summary)
        check(files==sw.e.p.ready(mode),'Stale predictions')
        validate(mode,rows)
        print(mode,dict(rows))
        out[mode]=rows
    check(src==version(),'Changed dependencies')
    report=dict(source=src,results=out)
    save('pressure',report)


if __name__=='__main__':
    main()
