"""Check sources, training partitions, published numerical model, and paired results offline."""
from collections import Counter
from field16.verify import sources
from magnetic_fix.verify import validate
from corridor_posterior.verify import verify_scores
from . import HERE,read,check

ARMS=('previous','generic','local','blend','reactive')


def get(name,required):
    d=read(name)
    check(set(required.split())<=set(d['source']),'Missing files')
    sources(d,HERE)
    return d


def verify():
    bank=get('bank','PLAN.md bank.py ../route_transfer/field.py')
    a=bank['total']
    check(a==sum(map(Counter,bank['sites'].values()),Counter()) and
          (a['folds'],a['walks'],a['cuts'],a['marks'],a['ticks'])==(8,25,25,1551,33771),'Training')
    fit=get('weights','bank.json fit.py')
    validate(fit['model'],'gain',56,84)
    check(fit['spec']['max_iter']==84 and 0<fit['samples']<=1551*8*4 and
          fit['total']==sum(map(Counter,fit['folds'].values()),Counter()) and
          set(fit['folds'])==set(bank['sites']),'Fold totals')
    for s,r in fit['folds'].items():
        check(r['marks']==bank['sites'][s]['marks'] and 0<=r['available']<=r['marks'],'Support')
        for k in ('generic','local','blend','possible'):
            check(0<=r[k+'3']<=r[k+'5']<=r['possible5']<=r['available'] and
                  r[k+'3']<=r['possible3'],'Impossible score')
    seal=get('freeze','replay.py DISPLAY.md weights.json')
    check(seal['walks']==seal['cuts']==9,'Replays')
    obj=get('scores','evaluate.py freeze.json ../temporal_vote/landing.json')
    r=obj['result']
    verify_scores(r,607,9,14739,ARMS,('other','reversed'))
    allrows=r['groups']['all']
    prior=allrows['previous']
    check((prior['pass5'],prior['pass3'],prior['floor'],prior['missing'])==(477,353,583,2),'Control')
    for k in ARMS:
        x=allrows[k]
        y=obj['paired'][k]
        check(x['pass3']==prior['pass3']+y['gained3']-y['lost3'] and
              x['change5']==prior['change5']+y['gained_change']-y['lost_change'] and
              y['changed']==x['gained']+x['lost'] and
              y['short']==x['pass5']-x['pass3'],'Paired tally')
    motion=get('motion','MOTION.md motion.py scores.json ../local_radio17/aggregate.json')
    arms=('previous','fused','heading','coast','momentum')
    m=motion['result']
    verify_scores(m,607,9,14739,arms,('other','reversed'))
    check(m['groups']['all']['previous']==prior,'Reference')
    old=read('../local_radio17/aggregate')
    for key,control in [('previous','protected'),('fused','fused')]:
        a=m['groups']['all'][key]
        b=old['groups']['all'][control]
        check(all(a[t]==b[t] for t in ('pass3','pass5','missing')) and a['change5']==b['changes_joint']
              and m['display'][key]['direct']==old['activity'][control]['direct'],'Kernel mismatch')
    for k in arms:
        v=motion['travel'][k]
        check((v['idle'],v['bounded'])==(1750,14620) and 0<=v['quiet_metres']<=v['metres']<=1.5*v['bounded'],
              'Distance coverage')
    return {k:(x['pass3'],x['pass5']) for k,x in (allrows|m['groups']['all']).items()}


if __name__=='__main__':
    print(verify())
