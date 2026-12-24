"""Check ensemble shape, training diagnostics and the paired metrics with the standard library."""
from collections import Counter
from math import isfinite
from field16.verify import sources
from corridor_posterior.verify import verify_scores
from . import SITES,ALL,HERE,check,read


def checked(k,names):
    d=read(k)
    check(set(names.split())<=set(d['source']),'Missing dependencies '+k)
    sources(d,HERE)
    return d


def layers(kind,weights):
    shape={'now':((28,32),(32,24),(24,3)),
           'time':((56,16),(32,16),(32,16),(32,24),(24,3))}[kind]
    for (w,b),(i,j) in zip(weights,shape,strict=True):
        check(len(w)==i and all(len(a)==j and all(type(x) is float and isfinite(x) for x in a)
             for a in [*w,b]),'Model shape')


def verify():
    keys=('session','route','phone')
    d=checked('data','PLAN.md prepare.py frames.py ../survey_mix/survey.json')
    check(set(d['sites'])==set(SITES) and len(d['hashes'])==15,'Training scope')
    for k in keys:
        q=d['total'][k]
        check(sum((Counter(a[k]) for a in d['sites'].values()),Counter())==q and
              (q['walks'],q['marks'],q['used'])==(311,4032,3958) and
              0<q['pairs']<=13*q['used'],'Training totals')
    fit=checked('fit','data.json network.py now.json time.json fit.py')
    check(set(fit['results'])=={'now','time'} and
          sum(d['total'][k]['pairs'] for k in keys)==fit['pairs']==126547,'Supervision')
    for name,r in fit['results'].items():
        model=checked(name,'network.py fit.py PLAN.md data.json')
        check(model['kind']==name and set(r['sites'])==set(SITES),'Architecture')
        layers(name,model['model'])
        for k in keys:
            q=r['total'][k]
            check(sum((Counter(a[k]) for a in r['sites'].values()),Counter())==q
                  and q['used']==d['total'][k]['used'] and q['before']==d['total'][k]['hit']
                  and 0<=q['three']<=q['after']<=q['used'] and q['gain']+q['loss']<=q['applied']<=q['used']
                  and q['after']==q['before']+q['gain']-q['loss'],'Training diagnostic')
    f=checked('freeze','fit.json DISPLAY.md controller.py replay.py ../level_trace/aggregate.json')
    scores=checked('scores','freeze.json evaluate.py ../corridor_posterior/scores.json')['scores']
    prior=read('../corridor_posterior/scores')['scores']
    check(set(f['totals'])==set(scores)==set(ALL),'Coverage')
    for mode,r in scores.items():
        extra=mode=='external'
        n,walks,ticks=(607,9,14739) if extra else (691,63,56533)
        a=f['totals'][mode]
        check(a['walks']==a['prefix']==walks and a['ticks']==ticks and
              (13 if extra else 0)==a['missing']<=a['invalid']<ticks,'Causal counts')
        verify_scores(r,n,walks,ticks,('previous','now','time','cautious'),
                      ('other','reversed') if extra else SITES)
        if extra:
            g=r['groups']['all']['previous']
            check((g['floor'],g['pass3'],g['pass5'],g['missing'])==(571,331,451,2),'IPIN17 controls')
        else:
            for k,g in r['groups'].items():
                check(g['previous']==prior[mode]['groups'][k]['previous'],'Previous controls')


def integrated():
    locked=checked('joint-freeze','COMBINE.md combine.py ../level_online/aggregate.json ../floor_reflow/replay.py')
    doc=checked('combined','compare.py joint-freeze.json COMBINE.md')
    counts=locked['totals']
    check(counts['walks']==counts['prefix']==9 and counts['ticks']==14739 and
          0<counts['revised']<14739 and counts['missing']==13,'Joint coverage')
    names=('previous','graph','features','time','combined')
    verify_scores(doc['result'],607,9,14739,names,('other','reversed'))
    prev=doc['result']['groups']['all']['previous']
    check((prev['floor'],prev['pass3'],prev['pass5'])==(583,339,461),'Online control')
    for k in names:
        c=doc['transitions'][k]
        v=doc['result']['groups']['all'][k]
        check(c['count']==39 and c['floor']==28 and c['hit']==v['change5']<=28 and
              21+c['gain']-c['loss']==c['hit'] and c['gain']<=v['gained'] and c['loss']<=v['lost'],
              'Transition accounting')


def handover():
    lock=checked('landing-freeze','LANDING.md landing.py joint-freeze.json combined.json')
    check(lock['walks']==9,'Landing coverage')
    d=checked('landing','landing-freeze.json LANDING.md landing.py')
    names=('previous','features','combined','smooth','protected','cautious','guarded')
    r=d['result']
    verify_scores(r,607,9,14739,names,('other','reversed'))
    old=read('combined')['result']
    for k in names[:3]:
        for g,q in r['groups'].items():
            check(q[k]==old['groups'][g][k],'Landing controls')
    check(all(0<=x['change5']<=28 for x in r['groups']['all'].values()),'Transition upper bound')


def attribution():
    d=checked('audit','audit.py scores.json combined.json landing.json')
    for mode,n,hit,changes,changehit in [('research',691,663,98,94),('external',607,477,39,21)]:
        g=d['groups'][mode]
        check(Counter(g['all'])==Counter(g['change'])+Counter(g['same']),'Attribution split')
        check(g['all']['points']==n and g['all']['hit']==hit and g['change']['points']==changes
              and g['change']['hit']==changehit,'Attribution controls')
        for r in g.values():
            check(sum(r.values())==2*r['points'] and all(type(v) is int and v>=0 for v in r.values()),
                  'Error counts')


if __name__=='__main__':
    attribution()
    integrated()
    handover()
    verify()
    print('Verified two networks, training folds and every paired receiver setting')
