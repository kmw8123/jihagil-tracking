"""Repository-only checks for aggregated evidence, local raw sensors not required."""
import math
from collections import Counter
from field16.verify import sources
from . import read,HERE,check,SITES

MODES=('research','phone','policy','external')


def report(name,needs):
    r=read(name)
    check(set(needs.split())<=set(r['source']),'Missing dependencies '+name)
    sources(r,HERE)
    return r


def score(a,n):
    f=a['floor_count']
    count=a['pass5']
    check(a['references']==n and 0<=a['pass3']<=count==a['joint']<=f<=n and
          a['no_fix']==a['missing'] and count+a['wrong_xy_only']==f
          and a['xy_count']==count+a['wrong_floor_only']
          and a['wrong_floor_only']+a['wrong_both']+f+a['missing']==n
          and 0<=a['changes_joint']<=min(count,a['level_changes'])
          and a['median_m']<=a['p90_m'],'Inconsistent errors')
    for k,v in [('joint',count),('joint_3m',a['pass3']),('floor',f),('horizontal_5m',a['xy_count'])]:
        check(abs(a[k+'_pct']-100.*v/n)<=.0050001,'Inconsistent rate')


def pair(d,b,c):
    n=b['references']
    for key in ('3','5'):
        a=d[key]
        metric='pass'+key
        diff=c[metric]-b[metric]
        check(0<=a['loss']<=b[metric]<=n-a['gain']<=n and
              diff==a['gain']-a['loss'] and abs(a['delta_pp']-100.*diff/n)<=.000051 and
              -100.<=a['resample_pp'][0]<=a['resample_pp'][1]<=100.,'Invalid paired change')


def verify_fit():
    m=report('model','fit.py MODEL.md features.py network.py ../history_rank/survey.json')
    fit=report('training','model.json fit.py features.py MODEL.md')
    check(m['format']==1 and m['strength']==fit['strength'] and fit['dimensions']==82,'Model format')
    shapes={'mean':(1,82),'scale':(1,82),'w0':(82,40),'b0':(1,40),
            'w1':(40,20),'b1':(1,20),'w2':(20,2),'b2':(1,2)}
    check(set(m['params'])==set(shapes) and min(m['params']['scale'])>0,'Parameters')
    for name,(n,d) in shapes.items():
        rows=m['params'][name]
        if n==1:
            rows=[rows]
        check(len(rows)==n and all(len(row)==d and all(math.isfinite(a) for a in row) for row in rows),'Shape')
    check(fit['weights']==sum(n*d for n,d in shapes.values()) and len(fit['loss'])==32 and
          all(0<=v<1.e4 for v in fit['loss']),'Training history')
    total=fit['total']
    check(sum((Counter(x) for x in fit['sites'].values()),Counter())==total and
          total['walks']==311 and total['marks']==4032 and set(fit['sites'])==set(SITES),'Training totals')
    for k in ('phone','research'):
        vals=fit['pooled'][k]
        for ix,x in enumerate(vals):
            counts=Counter()
            for s in SITES:
                c=fit['folds'][s][k][ix]
                check(0<=c['p3']<=c['p5']<=c['floor']<=c['n']==fit['sites'][s]['marks']
                      and 0<=fit['sites'][s][k]<=c['floor'],'Validation fold')
                counts.update(c)
            check(x==counts and x['n']==4032,'Fold total')
        check(fit['scale']==[0.,.25,.5,1.] and len(vals)==4 and fit['strength'][k]==fit['scale'][
              max(range(4),key=lambda j:20*vals[j]['p5']+7*vals[j]['p3'])],'Selection changed')


def verify():
    verify_fit()
    r=report('streams','prepare.py PLAN.md ../pressure_pair/change.json ../history_rank/metrics.json')
    check((r['walks'],r['ticks'],r['pressure'],r['cuts'])==(63,56533,51,126),'Alignment')
    comparison=report('comparison','streams.json compare.py PLAN.md')['groups']
    for name,n in [('all',691),('same',593),('change',98),('policy_xy_change',23),('policy_xy_same',69),
                   ('baro_change',66),('missing_change',32),('hand_baro',260),('other',431)]:
        row=comparison[name]
        for d in row['delta'].values():
            check(d['n']==n==d['short']+d['angle']+d['length'] and 0<=d['within5']<=n and
                  abs(d['bias_m'])<=d['length_mae_m']+.00011<=d['error_m']+.00022,'Displacement')
        for s in row['positions'].values():
            score(s,n)
        for key,d in row['pairs'].items():
            a,b=key.split('_')
            for k,j in (('three','pass3'),('five','pass5')):
                check(row['positions'][a][j]+d[k+'_gain']-d[k+'_loss']==row['positions'][b][j],'Stage gains')
    guard=report('guard','guard.py GUARD.md model.json ../history_rank/direction.py')['results']
    check(set(guard)==set(MODES),'Missing modes')
    for mode in MODES:
        n,ticks,walks=(607,14739,9) if mode=='external' else (691,56533,63)
        if mode!='research':
            a=report('input-'+mode,'cache.py evaluation.py streams.json')
            check((a['walks'],a['ticks'],a['mode'])==(walks,ticks,mode),'Supplementary inputs')
        r=report('results-'+mode,'training.json model.json evaluation.py')
        check(r['mode']==mode and r['strength']==read('training')['strength'] and
              (r['counts']['ticks'],r['counts']['walks'],r['counts']['cuts'])==(ticks,walks,walks*2),'Validation')
        if mode=='policy':
            ref=read('../pressure_pair/policy')['groups']['all']['scores']['policy']
        else:
            a=read('../history_rank/metrics')['modes'][mode]
            ref=a['scores'][a['primary']]
        prev=r['scores']['previous']
        check(all(v==ref[k] for k,v in prev.items()) and guard[mode]['scores']['previous']==prev,'Control changed')
        for z in (r,guard[mode]):
            for k,m in z['scores'].items():
                score(m,n)
                check(z['motion'][k]['ticks']==ticks and m['floor_count']==prev['floor_count']
                      and m['missing']==prev['missing'],'Floor change or coverage')
        for k,vals in r['paired'].items():
            for tag,d in vals.items():
                pair(d,r['scores'][k],r['scores'][tag])
        for k,d in guard[mode]['paired'].items():
            a,b=k.split('_')
            pair(d,guard[mode]['scores'][a],guard[mode]['scores'][b])
        for label,d in r['subsets'].items():
            for k,m in d.items():
                score(m,m['references'])
                if label=='changed':
                    check(m['pass5']==r['scores'][k]['changes_joint'],'Floor subset')
        for k,m in r['scores'].items():
            for name in ('pass3','pass5','floor_count','references'):
                for a,b in (('same','changed'),('single','multi')):
                    check(sum(r['subsets'][j][k][name] for j in (a,b) if j in r['subsets'])==m[name],
                          'Subset mismatch')
        a=report('mobile-'+mode,'results-'+mode+'.json network.mjs stream.mjs mobile_check.mjs portable.py')
        check(a['mode']==mode and a['counts']['ticks']==ticks and a['counts']['walks']==walks and
              0<a['peak']<=33 and 0<=a['xy_abs']<=1.e-6 and 0<=a['network_abs']<=1.e-8 and
              a['pass3']==r['scores']['selected']['pass3'] and a['pass5']==r['scores']['selected']['pass5'],
              'Mobile check')
    crossover=report('crossover','CROSSOVER.md crossover.py input-policy.json ../history_rank/fit.json')
    check(crossover['counts']['cuts']==10 and crossover['counts']['ticks']==56533
          and crossover['counts']['walks']==63,'Replayed inputs')
    for k,n in [('all',691),('present',547),('absent',144)]:
        row=crossover['results'][k]
        control=row['scores']
        for z in control.values():
            score(z,n)
        for name in ('late','early'):
            for suffix in ('_grid','_ranked'):
                check(all(control[name][q]==control[name+suffix][q] for q in ('floor_count','change_floor')),
                      'Final stages changed floor')
        for name,z in row['paired'].items():
            a,b=name.split('-to-') if '-to-' in name else ('masked',name)
            pair(z,control[a],control[b])
        if k=='all':
            for a,b in [('masked','policy'),('late','prior'),('early','early'),('original','ranked')]:
                check(control[a]==comparison['all']['positions'][b],'Crossed reference')
            for name,z in control.items():
                for q in ('pass3','pass5','floor_count','changes_joint'):
                    check(z[q]==sum(crossover['results'][i]['scores'][name][q] for i in ('present','absent')),
                          'Partition error')
    print('Verified training, 63 + 9 development walks, displacement, 4 paired evaluations and JS replay.')


if __name__=='__main__':
    verify()
