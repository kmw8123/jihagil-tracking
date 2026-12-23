"""Check aggregates and weight structure without sensor files or numerical libraries."""
from collections import Counter
from segment_motion.verify import score,pair
from field16.verify import sources
from future_risk.trees import finite
from . import read,HERE,check,SITES,MODES,digest


def report(key,required):
    doc=read(key)
    check(set(required.split())<=set(doc['source']),'Missing sources '+key)
    sources(doc,HERE)
    return doc


def validate(m,key):
    check(set(m)=={'variant','bias','format','width','trees'} and m['variant']==key
          and m['format']==1 and m['width']==137 and len(m['trees'])==96 and finite(m['bias']),
          'Bad tree bank')
    for tree in m['trees']:
        check(1<=len(tree)<=21,'Tree limit')
        seen={0}
        for i,v in enumerate(tree):
            check(i in seen,'Unreachable branch')
            if finite(v):
                continue
            check(type(v) is list and len(v)==4 and type(v[0]) is int and 0<=v[0]<137
                  and finite(v[1]),'Malformed decision')
            for j in v[2:]:
                check(type(j) is int and i<j<len(tree) and j not in seen,'Broken tree')
                seen.add(j)


def training(mode):
    doc=report('fit-'+mode,'fit.py PLAN.md trace.py features.py ../future_risk/held.json')
    t=doc['total']
    check(doc['mode']==mode and set(doc['sites'])==set(SITES) and
          sum(map(Counter,doc['sites'].values()),Counter())==t and
          t['walks']==311 and t['folds']==20 and t['marks']==4032 and
          t['arc']==t['plain']+t['new'] and 0<t['new']<=4*t['times'] and
          t['times']<=4*t['eligible'] and t['plain']<=12*t['times'],'Sampling')
    name='weights-'+mode
    check(doc['weights']==digest(HERE/(name+'.json')),'Weights changed')
    bank=read(name)
    check(set(bank)=={'plain','arc'},'Missing control')
    for key,m in bank.items():
        validate(m,key)
        check(0.<=doc['max_abs'][key]<1.e-12,'Weight export mismatch')


def counts(r,base,names):
    check(set(r['scores'])=={'previous'}|set(names) and r['scores']['previous']==base,
          'Model or baseline changed')
    for name in names:
        s=r['scores'][name]
        score(s,base['references'])
        check(s['floor_count']==base['floor_count'] and s['missing']==base['missing'],'Changed floor')
        pair(r['delta'][name],base,s)


def result(mode):
    doc=report('result-'+mode,'evaluate.py online.py diagnose.py ../future_risk/result-'+mode+'.json')
    check(doc['primary']=='arc' and doc['mode']==mode,'Unknown arm')
    ext=mode=='external'
    c=doc['counts']
    check(c['walks']==(9 if ext else 63) and c['cuts']==2*c['walks'] and
          c['ticks']==(14739 if ext else 56533) and 0<c['directed']<=c['ticks']
          and sum(x['train'] for x in doc['sizes'].values())==(25 if ext else 311),'Coverage')
    prior=read('../future_risk/result-'+mode)
    for name,r in doc['groups'].items():
        base=prior['groups'][name]['scores']['previous'] if name in prior['groups'] else r['scores']['previous']
        score(base,base['references'])
        counts(r,base,('plain','masked','arc','only'))
        for k in ('plain','masked'):
            pair(r['ablate'][k],r['scores'][k],r['scores']['arc'])
    for key,r in doc['groups']['all']['scores'].items():
        for split in (('single','multi'),('adjacent','other')):
            for col in ('pass3','pass5','references','floor_count','missing'):
                check(r[col]==sum(doc['groups'][p]['scores'][key][col] for p in split if p in doc['groups']),
                      'Split counts')
        check(doc['motion'][key]['ticks']==c['ticks'],'Motion length')
    for tag,w in doc['opportunity'].items():
        ref=doc['groups'][tag]
        for sec,item in w.items():
            a=Counter(item)
            check(a['n']==ref['scores']['previous']['wrong_xy_only'] and
                  a['rescued']==ref['delta']['arc']['5']['gain'] and a['eligible']<=a['n']
                  and a['near_count']==a['paired_count']<=a['extra_count']<=4*a['eligible'],
                  'Invalid matched group')
            for k in ('near','extra','paired'):
                check(a[k+'_added']<=a[k]<=a[k+'_any']<=a['eligible'] and
                      a[k+'_added']+a['original']<=a['eligible'],'Opportunity')
                if sec=='0':
                    check(a[k+'_added_direct']<=a[k+'_direct']<=a[k+'_any'],'Direct option')
    steady=report('steady-'+mode,'STABILITY.md steady.py result-'+mode+'.json')
    d=steady['counts']
    check(steady['primary']=='steady' and d['two']==doc['requests']['arc']['active']
          and d['four']<=d['two'] and all(d[k]==c[k] for k in ('ticks','cuts','walks')),
          'Wrong smoothing base')
    for key,g in steady['groups'].items():
        counts(g,doc['groups'][key]['scores']['previous'],('arc','confirm','limit','steady'))
        check(g['scores']['arc']==doc['groups'][key]['scores']['arc'],'Mismatched candidate replay')
    check(steady['motion']['arc']==doc['motion']['arc'],'Different motion')


def transfer():
    a=report('transfer','transfer.py TRANSFER.md ../station_candidates/aggregate.json')
    ref=read('../station_candidates/aggregate')
    check(0<a['walks']<=311 and a['walks']<=a['unique']<=a['pool'],'Invalid donors')
    for k,r in a['sites'].items():
        n=r['all']['n']
        check(n+r['counts']['short']==ref['sites'][k]['tests']['directions'] and
              sum(r['terminal'].values())==n==r['repeat']+r['donors'] and
              r['complete']['n']==r['terminal']['complete'] and
              0<r['walks']<=r['donors']<=a['unique'],'Transfer sample')
        for g in (r['all'],r['complete']):
            for name in ('3','5'):
                q=g[name]
                check(0<=q['loss']<=q['raw']<=g['n']-q['gain'] and
                      q['raw']+q['gain']-q['loss']==q['mapped'],'Transfer comparison')


def main():
    for mode in ('research','phone'):
        training(mode)
    for mode in MODES:
        result(mode)
    transfer()
    print('Validated directed maps, four estimators, paired alternatives, motion and two station replays')


if __name__=='__main__':
    main()
