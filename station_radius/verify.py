"""Validate the complete score tables using only code and aggregates."""
from field16.verify import sources,check
from . import HERE, read, SITES, PROTOCOLS, STEPS


def validate_choice(desc,ref):
    names=[v+str(k) for v in ('plain','noise') for k in STEPS]
    table=desc['validation']
    check(set(names)==set(table),'Changed candidates')
    groups=desc['split']
    for key in ('train','val','test'):
        check(groups[key]==ref['split'][key]['scans'],'Changed partition '+key)
    check(0<groups['used']<=groups['train']-groups['drop_train']<=groups['train']
          and 0<groups['basis']<=groups['points']<=groups['used'] and
          0<groups['slots']<=384 and 0<=groups['drop_val']<groups['val'],'Training coverage')
    for s in table.values():
        check(s['n']==groups['val']-groups['drop_val'] and
              0<=s['3m']<=s['5m']<=s['zone']<=s['n']-s['missing']<=s['n'],'Validation count')
    best=max(names,key=lambda k:tuple(table[k][m] for m in ('5m','3m','zone')))
    check(best==desc['choice'],'Selection')


def validate_table(t,ref):
    total=t['all']
    check(total['n']==ref['n'] and total['before']==dict(missing=ref['missing'],
          wrong_zone=ref['n']-ref['zone']-ref['missing'],far=ref['zone']-ref['5m'],
          hit=ref['5m'],near=ref['3m']),'Prior changed')
    for key,group in t.items():
        if key=='region_candidates':
            continue
        n=group['n']
        for mode in ('before','after'):
            v=group[mode]
            check(min(v.values())>=0 and v['near']<=v['hit'] and
                  sum(v[k] for k in ('missing','wrong_zone','far','hit'))==n,'Categories '+key)
        old=group['before']['hit']
        check(0<=group['gained']<=n-old and 0<=group['lost']<=old and
              group['after']['hit']==old+group['gained']-group['lost'],'Paired '+key)
    for parts in [('too_few','few','some','many'),('high','rest','too_few'),('seen','unseen')]:
        for k in ('n','gained','lost'):
            check(total[k]==sum(t[v][k] for v in parts),'Group totals')
        for mode in ('before','after'):
            for k,n in total[mode].items():
                check(n==sum(t[v][mode][k] for v in parts),'Group results '+k)
    check(total['after']['missing']==t['too_few']['n']==t['too_few']['after']['missing']
          and t['unseen']['after']['hit']==t['unseen']['after']['far']==0,'Signal support')
    ranks=t['region_candidates']
    check(0<=ranks['1']<=ranks['2']<=ranks['3']<=t['seen']['n']-t['seen']['after']['missing'],
          'Candidate sets')


def verify():
    history=read('../aihub71420/station_metrics')['stations']
    for site in SITES:
        report=read(site+'-comparison')
        sources(report,HERE)
        check(set(report['studies'])==set(PROTOCOLS),'Missing protocol')
        for key,v in report['studies'].items():
            name=site+'-'+key
            desc=read(name)
            sources(desc,HERE)
            check(name+'.json' in report['source'] and 'network.py' in desc['source'] and
                  'assess.py' in report['source'] and v['checks']==96 and v['p95_ms']>=0,
                  'Missing provenance or scalar checks')
            ref=history[site]['studies'][key]['region_experiment']
            validate_choice(desc,ref)
            validate_table(v['table'],ref['test'])
    print('Verified 2 sites, 3 protocols, 36 validation results, 576 scalar comparisons and all paired totals.')


if __name__=='__main__':
    verify()
