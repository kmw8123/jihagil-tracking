"""Inspect hashes, paired validation totals, and the shared numerical trees offline."""
from collections import Counter
from field16.verify import sources
from magnetic_fix.verify import validate
from corridor_posterior.verify import verify_scores
from . import HERE,SITES,read,check


def checked(key,files):
    doc=read(key)
    check(set(files.split())<=set(doc['source']),'Missing dependency '+key)
    sources(doc,HERE)
    return doc


def verify():
    d=checked('train','PLAN.md train.py ../survey_reverse/train.py ../survey_mix/survey.json')
    check(set(d['sites'])==set(SITES) and sum(map(Counter,d['sites'].values()),Counter())==d['total'],
          'Training splits')
    for q in d['sites'].values():
        check(q['walks']==q['reference'] and q['nets']==q['cuts']==2
              and .45<q['flipped']/(q['samples']*24)<.55,'Training imbalance')
    r=d['total']
    check((r['walks'],r['marks'],r['ticks'],r['samples'])==(311,4032,139021,80896),'Training set')
    model=checked('weights','train.json POLICY.md features.py fit.py policy.py')
    validate(model['model'],'gain',119,76)
    fit=checked('fit','train.json weights.json POLICY.md features.py fit.py policy.py')
    check(set(fit['cv'])=={'base','route','phone'} and fit['sites']==5
         and fit['rows']==sum(a['n'] for a in fit['cv'].values()),'CV totals')
    for v in fit['cv'].values():
        check(0<=v['before']<=v['n']<=4032 and v['choice']==v['before']+v['gained']-v['lost']
          and 0<=v['choice']<=v['n'] and 0<=v['always']<=v['n']
          and 0<=v['gained']+v['lost']<=v['enabled']<=v['n'],'CV outcomes')
    f=checked('freeze','fit.json weights.json replay.py')
    results=checked('scores','evaluate.py freeze.json ../survey_reverse/cross-external.json '
         '../survey_reverse/cross-research.json')['scores']
    check(set(f['meta'])==set(results)=={'external','research'},'Study arms')
    for mode,group in results.items():
        extra=mode=='external'
        n,walks,ticks=(607,9,14739) if extra else (691,63,56533)
        check(f['meta'][mode]==dict(walks=walks,ticks=ticks,cuts=walks,gaps=13 if extra else 0),
              'Replay counts')
        verify_scores(group,n,walks,ticks,('previous','always','soft','stable'),
                      ('other','reversed') if extra else SITES)
        ref=read('../survey_reverse/cross-'+mode)['groups']['altitude' if extra else 'original']
        for name,sub in group['groups'].items():
            base=ref['groups'][name]
            check(sub['previous']==base['previous'] and sub['always']==base['damp'],'Controls')


if __name__=='__main__':
    verify()
    print('Trust gate checks passed')
