"""Repository-only sanity checks. No model or sensor requirements."""
from collections import Counter
from . import check, SITES, MODES, source, read, HERE, digest


def counts(t):
    n=t['n']
    check(all(type(x) is int and 0<=x<=n for x in t.values()),'Invalid count')
    check(t['forward']+t['reverse_only']+t['endpoints_only']+t['unseen_endpoint']==n,
          'Direction split')
    check(t['grid5']<=t['other_walk_grid5'] and t['view3']<=t['view5']<=t['floor']
          and t['eligible']<=t['floor'] and t['floor']+t['missing']<=n, 'Geometry')
    for a,b in [('base','proxy'),('proxy','screen'),('screen','view')]:
        name=a+'_to_'+b
        check(t[b+'5']-t[a+'5']==t[name+'_gain']-t[name+'_loss'] and
              t[name+'_loss']<=t[a+'5']<=n-t[name+'_gain'], 'Paired change')
    check(t['rescue']+t['no_option']<=n-t['view5'], 'Candidate counts')


def alternative(report,extra):
    check(extra['source']==source()|{'alternative.py':digest(HERE/'alternative.py')},'Alternative sources')
    for mode in MODES:
        q=extra['training'][mode]
        a=report['sets']['train']['modes'][mode]['all']
        for k,v in [('marks','n'),('eligible','eligible'),('supported','rescue'),
                    ('unreachable','no_option'),('unchanged','view5')]:
            check(q[k]==a[v],'Different candidate set')
        check(q['eligible']==q['unchanged']+q['supported']+q['unreachable'] and
              0<=q['new_options']<=q['unreachable'] and
              q['new_options']<=q['extra_correct']<=q['new_options']+q['supported']
              and 0<=q['would_lose']<=q['unchanged'],'Infeasible candidate count')


def verify(report=None):
    if report is None:
        report=read('report')
    check(report['source']==source(),'Source mismatch')
    totals=read('../history_rank/fit')['total']
    scores=read('../history_rank/metrics')['modes']
    for split,walks,n in [('train',311,4032),('validation',63,691)]:
        d=report['sets'][split]
        check(d['walks']==walks and d['marks']==n and d['ticks']>n and
              0<=d['median_lag_s']<=d['max_lag_s']<=.501 and d['max_origin_error_m']<=1.e-6,
              'Coverage or clock')
        for mode in MODES:
            table=d['modes'][mode]
            total=table['all']
            check(total['n']==n,'Wrong denominator')
            for row in table.values():
                counts(row)
            parts=[SITES,('forward','reverse_only','endpoints_only','unseen_endpoint')]
            parts.extend((k,'not_'+k) for k in ('change','grid5','proxy_grid5','target_seen'))
            for labels in parts:
                check(sum((Counter(table[k]) for k in labels),Counter())==Counter(total),'Split mismatch')
            if split=='train':
                check(total['eligible']==totals[mode]['eligible'] and total['view5']==totals[mode]['pass5']
                      and not total['route_seen'] and total['screen5']==total['proxy5'],'Survey mismatch')
            else:
                ctrl=scores[mode]['scores']['baseline']
                check(total['grid5']==total['other_walk_grid5'] and d['ticks']==56533 and
                      all(total[a]==ctrl[b] for a,b in (('view5','pass5'),('view3','pass3'),
                          ('floor','floor_count'),('change','level_changes'))),'Development mismatch')
        for k in ('n','grid5','other_walk_grid5','target_seen','change','base5','forward','reverse_only'):
            check(d['modes']['phone']['all'][k]==d['modes']['research']['all'][k],'Different query set')
    alternative(report,read('alternative'))


if __name__=='__main__':
    verify()
    print('Verified training and development screen audit.')
