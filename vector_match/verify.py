"""Check all counts, paired deltas, versions and held-path rules with standard Python."""
import math
from field16.verify import verify_table, sources, check
from . import policy, HERE
from .policy import read


def verify():
    causes,other,fit,dev,choice,reg,audit=[read(k) for k in
            ('causes','other','fit','development','choice','regression','audit')]
    for doc in (causes,other,fit,dev,choice,reg,audit):
        sources(doc,HERE)
    rows=other['years']
    check(set(rows)=={'2018','2019','2020','2022','2025'},'Training years')
    check(all(0<v['used']<=v['logs'] and 0<v['close']<=v['rows'] for v in rows.values()),'Year totals')
    totals={k:sum(v[k] for v in rows.values()) for k in ('logs','used','rows','close')}
    check(list(totals.values())==[311,231,153558,8208],'Comparison bank')
    check(set(fit['folds'])=={'1','2','4','None'},'Training partitions')
    for omit,r in fit['folds'].items():
        keep=[i for i in (1,2,4) if str(i)!=omit]
        check(r['routes']==keep,'Held route included')
        sources_used=[fit['surveys'][str(i)+'_'+str(j)] for i in keep for j in keep]
        for col,key in (('rows','local'),('close','local_close')):
            count=sum(v[col] for v in sources_used)
            check(count==r[key] and totals[col]+count==r[col],'Disjoint training counts')
        check(r['source_rows']==totals['rows'] and len(r['sha'])==64,'Weights')
    check(dev['selected'] is None and policy.proposal()==choice and
          reg['selected']==policy.selected(),'Unfrozen selection')
    previous=read('../map_motion/returning')['modes']
    for group,doc,n,ticks,logs in [('development',dev,314,11023,6),('regression',reg,210,9438,4)]:
        check(doc['logs']==doc['prefix_checks']==logs and set(doc['modes'])==set(previous)
              and len(previous)==6,'Coverage')
        for mode,table in doc['modes'].items():
            control=previous[mode] if group=='regression' else table
            key='smooth' if group=='regression' else 'prior'
            ref={k:control[k][key] for k in ('scores','screens')}
            verify_table(table,ref,n,ticks,policy.METHODS[1:])
        cases=doc['candidates_without_wifi']
        check(set(cases)=={'hit','empty','available'} and sum(r['n'] for r in cases.values())==n,
              'Partition of no-radio cases')
        for key,r in cases.items():
            check(r['n']==causes[group][key]['n'],'Changed earlier failures')
            check(all(0<=v<=r['n'] for v in r.values()),'Bad subset')
            for method in ('scalar','vector','learned','rotate'):
                check(r[method+'_near']<=r[method+'_active'],'No support')
        for m in policy.METHODS:
            check(sum(r[m] for r in cases.values())==doc['modes']['none']['scores'][m]['pass5'],
                  'Mismatch between diagnostic and screen')
    for prefix,names in [('stronger-',('direct','guarded','tempered','limited')),
                         ('motion-',('inertia','model','adaptive','combined')),
                         ('bounded-',('tight','medium','loose','gated'))]:
        left=read(prefix+'development')
        right=read(prefix+'regression')
        for doc,base,n,ticks in [(left,dev,314,11023),(right,reg,210,9438)]:
            sources(doc,HERE)
            check(set(doc['modes'])==set(previous),'Incomplete secondary schedules')
            for mode,row in doc['modes'].items():
                ref={k:base['modes'][mode][k]['prior'] for k in ('scores','screens')}
                verify_table(row,ref,n,ticks,(('direct',)+names) if prefix=='bounded-' else names)
                if prefix=='bounded-':
                    ref=read('stronger-'+('development' if doc is left else 'regression'))['modes'][mode]
                    check(doc['ticks']==ticks and all(row[k]['direct']==ref[k]['direct']
                           for k in ('screens','scores','paired')),'Online scores')
        rules={}
        for method in ('prior',*names):
            total=[0,0,0]
            for mode in policy.PRIMARY:
                row=left['modes'][mode]
                a,b=row['scores']['prior'],row['scores'][method]
                count=row['screens'][method]['reverse_4']
                if (a['pass5']>b['pass5'] or b['p90_m']>1.+1.1*a['p90_m'] or
                        prefix in ('motion-','bounded-') and count>row['screens']['prior']['reverse_4']):
                    break
                total=[total[0]+b['pass5'],total[1]+b['pass3'],total[2]-count]
            else:
                rules[method]=total
        check(left['choice']==right['choice']==dict(options=rules,selected=max(rules,key=rules.get)),
              'Changed secondary selection')
    check(set(audit['none'])=={'rotate',reg['selected']}-{'prior'},'Streaming coverage')
    for row in audit['none'].values():
        check(row['ticks']==9438 and row['max_abs']<=1.e-7 and
              0<=row['median_ms']<=row['p95_ms']<=row['peak_ms']<math.inf,'Streaming parity')
    print('Verified 311 training logs, 4 disjoint fits, 6 schedules and single-frame replay.')


if __name__=='__main__':
    verify()
