"""Offline audit of split counts, portable weights and matched development scores."""
from collections import Counter
import math
from field16.verify import sources
from segment_motion.verify import score,pair
from . import HERE,SITES,read,check,digest,portable

NAMES=portable.VARIANTS
MODES=('research','phone','external')


def report(key,expected):
    a=read(key)
    check(set(expected.split())<=set(a['source']),'Missing dependency '+key)
    sources(a,HERE)
    return a


def training():
    banks=report('banks','banks.py ../history_rank/survey.json')
    survey=report('survey','survey.py banks.json ../slot_signal/train.py')
    fit=report('fit','fit.py portable.py survey.json ../history_rank/fit.json')
    old=read('../history_rank/fit')
    check(set(banks['marks'])==set(banks['hashes'])==set(fit['sites'])==set(survey['sites'])==set(SITES),
          'Sites')
    n=survey['total']
    check(sum((Counter(x) for x in survey['sites'].values()),Counter())==n
          and n['walks']==311 and n['ticks']==139021 and n['marks']==4032 and n['cuts']==20,
          'Training coverage')
    for s,z in survey['sites'].items():
        check(0<=z['repeated']<=z['walks'] and 0<=z['known']<=z['marks']==banks['marks'][s]
              and z['cuts']==4,'Fold accounting')
    coverage=report('support','support.py fit.json survey.json ../screen_shift/audit.py')
    z=coverage['total']
    check(set(coverage['sites'])==set(SITES) and
          sum((Counter(x) for x in coverage['sites'].values()),Counter())==Counter(z) and
          0<=z['repeated_hit']<=z['repeated']<=z['adjacent']<=z['known']==n['known'] and
          z['grid5']<=z['marks']==n['marks'] and
          z['view5']==fit['total']['session']['pass5'],'Reference coverage')
    rows={}
    for label in ('route','phone','session'):
        tally=fit['total'][label]
        check(tally==sum((Counter(x[label]) for x in fit['sites'].values()),Counter()) and
              0<tally['pass5']<=tally['eligible']<=tally['marks']==4032 and
              tally['pairs']>=tally['gain']+tally['loss']>=0 and
              0<tally['exact']<=tally['pairs'],'Training cases')
        rows[label]=tally['pairs']
    check(old['total']['research']==fit['total']['route'] and old['total']['phone']==fit['total']['phone'],
          'Changed controls')
    check(set(fit['models'])==set(NAMES),'Variants')
    for key,model in fit['models'].items():
        w=report('weights-'+key,'fit.py portable.py survey.json')
        portable.validate(w)
        expected=rows['phone']+(rows[key] if key!='mixed' else rows['route']+rows['session'])
        check(w['variant']==key and w['source']==fit['source'] and expected==model['rows']
              and 2000<=model['checks']<=expected and model['portable']==digest(HERE/('weights-'+key+'.json')),
              'Model or export mismatch')


def result(mode):
    z=report('result-'+mode,'evaluate.py fit.json weights-route.json weights-mixed.json weights-session.json')
    labels=set(NAMES)|{'base'}
    counts=z['counts']
    n,ticks,m=(9,14739,607) if mode=='external' else (63,56533,691)
    check(z['mode']==mode and counts['walks']==n and counts['ticks']==ticks and counts['cuts']==n*2
          and counts['portable']>0 and set(z['motion'])==labels,'Replay counts')
    groups=z['groups']
    total=groups['all']['scores']
    ctrl=read('../history_rank/metrics')['modes'][mode]
    check(total['route']==ctrl['scores'][ctrl['primary']] and total['base']==ctrl['scores']['baseline']
          and total['route']['references']==m,'Benchmark')
    for key,v in z['motion'].items():
        check(v['ticks']==ticks and v['missing']==z['motion']['base']['missing']
              and 0<=counts.get(key,0)<=ticks,'Motion coverage')
    for name,g in groups.items():
        a=g['scores']
        d=a['base']['references']
        check(0<d<=m and 1<=g['routes']<=n and set(a)==labels and set(g['pairs'])=={'session','mixed'},
              'Scores incomplete')
        for k,c in a.items():
            score(c,d)
            check(c['floor_count']==a['base']['floor_count'] and c['missing']==a['base']['missing'],
                  'Changed availability')
        for k,h in g['pairs'].items():
            pair(h,a['route'],a[k])
    for first,second in [('single','multi'),('adjacent','novel')]:
        for arm in labels:
            for metric in ('references','floor_count','pass3','pass5','missing','changes_joint'):
                check(sum(groups[p]['scores'][arm][metric] for p in (first,second) if p in groups)
                      ==total[arm][metric],'Group totals')
    if mode=='research':
        old=read('../reception_path/floors')['groups']
        for subset in ('multi','single','all'):
            a=old[subset]['scores']['research']
            b=groups[subset]['scores']['route']
            check((a['n'],a['p5'],a['p3'],a['floor'])==
                  (b['references'],b['pass5'],b['pass3'],b['floor_count']),'Different baseline')
    return z


def parity(mode,z):
    p=report('parity-'+mode,'result-'+mode+'.json stream.mjs parity.mjs parity.py')
    counts=z['counts']
    check(p['mode']==mode and p['ticks']==counts['ticks'] and p['walks']==counts['walks']
          and len(p['stats'])==len(NAMES),'JS coverage')
    for arm,row in zip(NAMES,p['stats'],strict=True):
        check(row['active']==counts.get(arm,0) and row['missing']==z['motion'][arm]['missing']
              and 0<=row['peak']<=1.e-6 and not row['wrongFloor'] and not row['wrong'] and not row['absent'],
              'JS mismatch')
    t=p['microseconds']
    check(len(t)==3 and all(math.isfinite(x) and x>=0 for x in t) and sorted(t)==t,'Timing')


def diagnostic():
    r=report('reach','reach.py ../reception_path/floors.json ../history_rank/metrics.json')['groups']
    lead=report('lead','reach.py reach.json lead.py')['groups']
    old=read('../reception_path/floors')['groups']
    check(set(lead)==set(map(str,(1,2,4,8,16,24,40))),'Lead controls')
    for key in ('all','single','multi'):
        a=r[key]
        check(a['n']==old[key]['scores']['research']['xy'] and
              0<=a['immediate']<=a['consistent']<=a['option']<=a['n'] and
              0<=a['base']<=a['n'],'Candidate accounting')
    for first,second in [('single','multi'),('change','same')]:
        check(Counter(r[first])+Counter(r[second])==Counter(r['all']),'Overlapping errors')
    for h,z in lead.items():
        check(z['n']==r['multi']['n']==r['multi']['enough_'+h] and
              0<=z['restored']<=z['acted']<=z['n'] and
              z['restored']<=z['possible']==r['multi']['within_'+h]<=z['n'],'Distance bound')


def verify():
    training()
    diagnostic()
    for mode in MODES:
        parity(mode,result(mode))


if __name__=='__main__':
    verify()
    print('Verified split counts, weights, development results and streaming comparison.')
