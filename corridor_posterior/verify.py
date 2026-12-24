"""Audit the model, source dependencies, coverage decomposition and paired scores offline."""
from collections import Counter
from field16.verify import sources
from magnetic_fix.verify import validate
from . import read,check,HERE,ALL,SITES

ARMS=('previous','direct','gentle','persistent')


def checked(k,required):
    d=read(k)
    check(set(required.split())<=set(d['source']),'Missing files '+k)
    sources(d,HERE)
    return d


def partition(q,n):
    a=Counter(q)
    check(sum(a[k] for k in ('best','other','recent','older','unavailable'))==n and
          a['top_now']==a['best'] and a['latest']==a['best']+a['other'] and
          a['eight']==a['latest']+a['recent'] and a['twenty']==a['eight']+a['older']
          and 0<=a['persistent']<=a['eight'] and a['no_input']<=a['unavailable']
          and a['top_now']<=a['top8']<=a['top20']<=a['twenty'],'History coverage')


def verify_scores(result,points,walks,ticks,arms,parts):
    allrows=result['groups']['all']
    check(set(allrows)==set(result['display'])==set(result['paired'])==set(arms),'Lost model')
    for key,group in result['groups'].items():
        previous=group['previous']
        check(set(group)==set(arms),'Group arms')
        for k,v in group.items():
            n=v['points']
            check((n,v['floor'],v['missing'])==(previous['points'],previous['floor'],previous['missing'])
                  and 0<=v['pass3']<=v['pass5']<=v['floor']<=n-v['missing']
                  and v['wrong_xy']+v['pass5']==v['floor']
                  and v['pass5']+v['wrong_floor']==v['horizontal5']
                  and v['floor']+v['wrong_floor']+v['both']==n
                  and v['pass5']==previous['pass5']+v['gained']-v['lost']
                  and 0<=v['gained']<=n-previous['pass5'] and 0<=v['lost']<=previous['pass5']
                  and 0<=v['change5']<=v['change']<=n
                  and 0<=v['mean']<=v['rmse']+.0001 and 0<=v['median']<=v['p90'],'Paired metrics')
    for k,a in allrows.items():
        stat=result['display'][k]
        r=result['paired'][k]
        check(a['points']==points and a['walks']==walks and stat['ticks']==ticks
              and 0<=stat['direct']<=stat['within_two']<ticks and stat['gaps']==result['display']['previous']['gaps']
              and 0<=stat['changed']<=ticks and (k!='previous' or not stat['changed'])
              and r['recovered']==a['gained']-a['lost'] and r['lo']<=r['hi']
              and r['better']+r['worse']<=r['routes']==(25 if walks==63 else 5),'Overall')
        for keys in (parts,('single','multi')):
            for tag in ('walks','points','pass3','pass5','floor','change5','wrong_xy','wrong_floor',
                        'gained','lost','missing','both'):
                check(sum(result['groups'][g][k][tag] for g in keys)==a[tag],'Subgroup totals')


def verify():
    data=checked('inputs','inputs.py PLAN.md ../yaw_anchor/motion.json ../moving_grid/recover.py')
    audit=checked('audit','audit.py inputs.json ../history_rank/diagnose.py')
    model=checked('weights','fit.py field.py MODEL.md ../history_rank/survey.py ../survey_mix/survey.json')
    validate(model['model'],'gain',54,88)
    check(0<=model['max_diff']<1.e-10 and set(model['sites'])==set(SITES),'Fitting')
    for k,v in model['total'].items():
        check(Counter(v)==sum((Counter(a[k]) for a in model['sites'].values()),Counter())
              and (v['walks'],v['marks'],v['eligible'])==(311,4032,3958) and
              max(v['chosen'],v['current'])<=v['reachable']<=v['eligible']
              and v['eligible']<=v['pairs']<=10*v['eligible'],'Examples')
    fr=checked('frozen','infer.py POLICY.md inputs.json weights.json')
    results=checked('scores','evaluate.py audit.json frozen.json')['scores']
    check(set(results)==set(data['stats'])==set(audit['groups'])==set(fr['total'])==set(ALL),'Input modes')
    for mode,result in results.items():
        extra=mode=='external'
        n,walks,ticks=(607,9,14739) if extra else (691,63,56533)
        check(fr['total'][mode]==dict(walks=walks,ticks=ticks,cuts=walks)
              and data['stats'][mode]['ticks']==ticks,'Replays')
        verify_scores(result,n,walks,ticks,ARMS,('other','reversed') if extra else SITES)
        for group,stats in audit['groups'][mode].items():
            ref=result['groups'][group]['previous']
            check(all(ref[k]==a for k,a in stats['summary'].items()),'Prior')
            partition(stats['misses'],ref['wrong_xy'])
            partition(stats['correct'],ref['pass5'])
            a=Counter(stats['motion'])
            check(a['misses']==ref['wrong_xy']==sum(a[k] for k in
                  ('unknown','lag','lead','still','curve','turn','side')),'Motion categories')
    check([results[m]['groups']['all']['previous']['pass5'] for m in ALL]==[661,592,605,658,349],'Controls')
    x=audit['groups']['research']['all']['misses']
    check([x[k] for k in ('best','other','recent','older','unavailable')]==[13,5,3,2,2],'Five-way split')
    return True


if __name__=='__main__':
    verify()
    print('Verified grid recovery, neighborhood model and all paired views')
