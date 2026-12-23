"""Read only checked-in totals, source files and portable coefficients."""
from collections import Counter
import math
from field16.verify import sources
from segment_motion.verify import score,pair
from . import read,check,HERE,SITES,MODES


def report(key,needs):
    r=read(key)
    check(set(needs.split())<=set(r['source']),'Missing dependency '+key)
    sources(r,HERE)
    return r


def equal_parts(parts,base):
    for name,x in base.items():
        check(sum((Counter(d[name]) for d in parts),Counter())==x,'Bad partition '+name)


def verify():
    raw=report('screens','replay.py PLAN.md ../cross_support/metrics.json')
    n=raw['total']
    check(sum((Counter(v) for v in raw['sites'].values()),Counter())==n and set(raw['sites'])==set(SITES)
          and (n['walks'],n['ticks'])==(63,56533) and 15<=n['cuts']<=n['rank']<=9*63
          and 0<n['sparse_rx']<=n['full_rx']<=n['ticks'] and not n.get('none_rx',0),'Schedule counts')
    r=report('scores','score.py screens.json ../route_transfer/evaluate.py')
    diag=report('misses','scores.json misses.py ../route_transfer/online.py')['groups']
    names={a+'_'+b for a in MODES for b in MODES}
    all_names=names|set(MODES)
    check(set(r['scores'])==set(r['motion'])==all_names and set(diag)==names==set(r['proximity'])
          and r['routes']==25 and r['counts']==dict(walks=63,ticks=56533),'Incomplete grid')
    ref=read('../cross_support/metrics')['modes']
    for k,m in r['scores'].items():
        score(m,691)
        check(m['level_changes']==98 and r['motion'][k]['ticks']==56533 and m['missing']==0,'Coverage')
        base=k.split('_')[0]
        check(m['floor_count']==ref[base]['scores']['guard']['floor_count'],'Floor changed')
        if k in MODES:
            check(all(m[a]==ref[k]['scores']['guard'][a] for a in
                      ('pass3','pass5','changes_joint','wrong_xy_only')),'Baseline changed')
            continue
        p=r['proximity'][k]
        d=Counter(diag[k])
        check(d['level']==691-m['floor_count'] and d['hit_n']==m['pass5'] and d['miss_n']==m['wrong_xy_only']
              and d['hit_first']+d['miss_first']==p['top1']<=p['top8']<=p['available']<=m['floor_count']
              and p['top8']==p['top1']+d['hit_other']+d['miss_other'] and 0<=p['accepted']<=p['n']==691,
              'Candidates')
        for g in ('miss_','hit_'):
            bucket=['new_floor','no_consensus']+[x+'_'+q for x in ('accepted','far','low') for q in ('good','bad')]
            check(d[g+'n']==sum(d[g+x] for x in ('new_floor','first','other','outside'))
                  ==sum(d[g+x] for x in bucket),'Decision counts')
    g=r['groups']
    for k,d in g.items():
        check(set(d)==all_names and len({v['n'] for v in d.values()})==1,'Mismatched condition')
        for name,v in d.items():
            m=r['scores'][name]
            check(0<=v['pass3']<=v['pass5']<=v['floor']<=v['n']<=691,'Group count')
            if k=='change':
                check((v['n'],v['pass5'],v['pass3'],v['floor'])==(98,m['changes_joint'],m['change_pass3'],
                      m['change_floor']),'Different level change')
            if k=='all':
                check(v==dict(n=691,pass3=m['pass3'],pass5=m['pass5'],floor=m['floor_count']),'Total')
    for parts,base in [('change same','all'),('recent older silent','all'),
                       ('thin_recent thin_older thin_silent','all'),('wifi beacon mixed','recent')]:
        equal_parts([g[k] for k in parts.split()],g[base])
    check(len(r['pairs'])==15,'Missing pair')
    for k,d in r['pairs'].items():
        a,b=k.split('-to-')
        pair(d,r['scores'][a],r['scores'][b])
    fit=report('mixture','fit.py coast.py COAST.md ../history_rank/survey.json')
    check(set(fit['folds'])==set(fit['sites'])==set(SITES) and
          sum((Counter(x) for x in fit['sites'].values()),Counter())==fit['total'] and
          fit['total']['walks']==311 and fit['total']['marks']==4032 and 0<fit['total']['used']<=4032
          and len(fit['beta'])==34 and all(len(b)==3 and all(math.isfinite(w) for w in b)
                                          for b in fit['beta']),'Fit counts')
    for s,x in fit['folds'].items():
        for k in ('before','after'):
            z=x[k]
            check(0<=z['p3']<=z['p5']<=z['n']==fit['sites'][s]['used']<=fit['sites'][s]['marks'],'Training set')
    coast=report('effects','scores.json mixture.json compare.py coast.py')['groups']
    join=report('rejoin','scores.json consensus.py rejoin.py CONSENSUS.md misses.json')['groups']
    check(set(coast)==set(MODES) and set(join)=={'research','full_full','none_none','sparse_sparse','none_full'},
          'Missing modes')
    research=read('../history_rank/metrics')['modes']['research']
    for tag,records in (('coast',coast),('rejoin',join)):
        for k,row in records.items():
            if k=='research':
                prior=research['scores'][research['primary']]
            else:
                prior=r['scores'][k+'_'+k if k in MODES else k]
            a,b=row['scores']['original'],row['scores'][tag]
            for m in (a,b):
                score(m,691)
            pair(row['paired'],a,b)
            motion=row['motion']
            check(all(a[z]==prior[z] for z in ('pass3','pass5','changes_joint','floor_count')) and
                  b['floor_count']==a['floor_count'] and b['change_floor']==a['change_floor']
                  and row['walks']==motion['cuts']==63 and row['routes']==25
                  and 0<=motion['moved']<=motion['ticks']==56533 and not motion['missing'],'Follow-up')
            if tag=='rejoin':
                check(0<=motion['requests']<=motion['groups']<=56533,'Requests')


    floors=report('floors','scores.json floors.py ../segment_motion/streams.json')['groups']
    check(set(floors)=={'single','multi','all',*SITES},'Walk groups')
    for g in floors.values():
        c=g['cells']
        a=g['scores']
        check(set(a)=={'none_full','none_none','sparse_sparse','full_full','research'}
              and 0<g['routes']<=g['walks']<=63,'Bad group')
        n=a['full_full']['n']
        for k,m in a.items():
            check(0<=m['p3']<=m['p5']<=m['floor']==m['p5']+m['xy']<=m['n']==n and
                  m['miss']==0 and 0<=m['route_pct']<=100,'Walk counts')
        sides=('both','recovered','lost','neither')
        check(sum(c[q] for q in sides)==n and c['both']+c['lost']==a['none_full']['floor'] and
              c['both']+c['recovered']==a['full_full']['floor'] and all(
                  0<=c[q+'_gain']+c[q+'_loss']<=c[q] for q in sides) and
              not (c['lost_gain']+c['recovered_loss']+c['neither_gain']+c['neither_loss'])
              and all(sum(c[q+'_'+t] for q in sides)==g['paired']['5'][t] for t in ('gain','loss')),
              'Floor comparison')
        pair(g['paired'],*(dict(references=n,pass3=a[k]['p3'],pass5=a[k]['p5'])
                          for k in ('none_full','full_full')))
    total=floors['all']
    check(total['walks']==63 and total['routes']==25 and total['paired']==r['pairs']['none_full-to-full_full'],
          'Group denominators')
    for name,z in total['scores'].items():
        rec=r['scores'][name] if name!='research' else research['scores'][research['primary']]
        check((z['p3'],z['p5'],z['floor'])==(rec['pass3'],rec['pass5'],rec['floor_count']),'Different total')
    for parts in (SITES,('single','multi')):
        check(sum((Counter(floors[x]['cells']) for x in parts),Counter())==Counter(total['cells']) and all(
              sum(floors[x][l] for x in parts)==total[l] for l in ('routes','walks')),'Group split')
        for name,z in total['scores'].items():
            check(all(sum(floors[x]['scores'][name][k] for x in parts)==z[k] for k in z if k!='route_pct'),
                  'Walk totals')
            check(abs(sum(floors[x]['scores'][name]['route_pct']*floors[x]['routes'] for x in parts)
                      /total['routes']-z['route_pct'])<.00011,'Route-weighted total')


if __name__=='__main__':
    verify()
    print('reception_path: schedules, paired changes, candidate counts, learned weights and recovery verified')
