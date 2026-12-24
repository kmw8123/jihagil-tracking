"""Compare frozen training outputs without refitting either model."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import HERE,SITES,check,digest
from . import cache as c
from .verify import verify


def version():
    return {k:digest(HERE/k) for k in ('compare.py verify.py cache.py __init__.py session.json '
                 'route.json ../matched_prior/session.py ../survey_mix/survey.json '
                 '../signal_match/score.py ../signal_match/gate.py').split()}


def grade(t,marks,z,route,session):
    np.testing.assert_array_equal(route[:,2],session[:,2])
    j=t.searchsorted(marks[1:,0],side='right')-1
    check((j>=0).all() and (np.diff(j)>0).all() and
          (marks[1:,0]-t[j]<=.501).all(),'Unaligned marker')
    fields=Counter(walks=1,marks=len(j))
    for threshold in (3,5):
        def within(base):
            q=base[j]
            gap=abs(q[:,0]+1j*q[:,1]-z[1:])
            return np.isfinite(q).all(1)&(gap<=threshold)&(q[:,2]==marks[1:,3])
        a,b=within(route),within(session)
        for name,bits in (('route',a),('session',b),('both',a&b),
                          ('only_session',b&~a),('only_route',a&~b),('neither',~(a|b))):
            fields[name+str(threshold)]=int(bits.sum())
    return fields


def cohort(markers,labels):
    keys=[c.undirected(c.seq(y)) for y in markers]
    result={}
    for ref,held in c.session.groups(labels):
        known={keys[i] for i in ref}
        for i in held:
            check(i not in result,'Repeated held query')
            result[i]='known' if keys[i] in known else 'new'
    check(len(result)==len(keys),'Missing assignment')
    return result


def main():
    src=version()
    reports={}
    for mode in ('session','route'):
        verify(mode)
        reports[mode]=json.loads((HERE/(mode+'.json')).read_text('utf8'))
    check(reports['session']['source']==reports['route']['source'] and
          reports['session']['settings']==reports['route']['settings'],'Mismatched recipe')
    index=c.p.ready()
    folds=c.session.survey.ready()
    groups={k:Counter() for k in ('known','new')}
    outputs=zip(c.walks('route'),c.walks('session'),strict=True)
    for site in SITES:
        vals=[c.session.load(site,i,index,folds) for i in range(c.fit.N[site])]
        cohorts=cohort([w['mark'] for w,_ in vals],[label for _,label in vals])
        for i,(w,_) in enumerate(vals):
            (s,k,a),(r,l,b)=next(outputs)
            check(s==r==site and k==l==i,'Mismatched walk')
            for output in (a,b):
                np.testing.assert_array_equal(output['t'],w['t'])
            groups[cohorts[i]].update(grade(w['t'],w['mark'],w['z'],a['base'],b['base']))
    check(next(outputs,None) is None and src==version(),'Changed scope')
    totals=Counter()
    for values in groups.values():
        totals.update(values)
    check((totals['walks'],totals['marks'])==(311,4032)
          and groups['known']['walks']==reports['session']['total']['repeated']
          and reports['route']['total'].get('repeated',0)==0,'Incomplete pair coverage')
    for k in ('3','5'):
        for mode in reports:
            check(totals[mode+k]==reports[mode]['total']['base_pass'+k],'Changed counts')
        for group in groups.values():
            check(sum(group[n+k] for n in ('only_session','only_route','neither','both'))
                  ==group['marks'],'Missing comparison')
    c.publish(HERE/'comparison.json',dict(source=src,groups=groups,total=totals))
    print(dict(groups),dict(totals),flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
