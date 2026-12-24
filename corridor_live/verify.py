"""Aggregate-only integrity check. No NumPy or sensor caches required."""
from . import ARMS,MODES,ATOL,check,hashes,read

COUNTERS={'ticks','gaps','changed','direct','within_two','long'}


def verify(doc=None):
    d=read('parity') if doc is None else doc
    check(set(d)=={'source','groups','tolerance_m'} and d['source']==hashes(),'Source mismatch')
    check(d['tolerance_m']==ATOL and set(d['groups'])==set(MODES),'Replay configuration')
    for mode,group in d['groups'].items():
        prior=read('../survey_reverse/cross-'+mode)['groups']['original']['display']
        schedule=read('../survey_reverse/freeze-'+mode)['counts']
        ctrl=group['controls']
        check(set(group)=={'controls','arms'} and set(group['arms'])==set(ARMS),'Missing arm')
        check(ctrl==dict(walks=schedule['walks'],ticks=schedule['ticks'],gaps=schedule['missing']),
              'Unmatched frame count')
        check((ctrl['walks'],ctrl['ticks'],ctrl['gaps'])==
              ((63,56533,0) if mode=='research' else (9,14739,13)),'Unexpected development size')
        for arm,results in group['arms'].items():
            check(set(results)=={'follow','damp'},'Missing stage')
            for k,v in results.items():
                extra={'held'} if k=='damp' else set()
                check(set(v)==COUNTERS|extra|{'max_abs_m'} and 0<=v['max_abs_m']<=ATOL,
                      'Fields or precision')
                check(all(type(v[j]) is int and 0<=v[j]<=ctrl['ticks'] for j in COUNTERS|extra),
                      'Invalid counter')
                check(v['ticks']==ctrl['ticks'] and v['gaps']==ctrl['gaps']
                      and v['direct']<=v['within_two'],'Totals')
                if k=='follow' or arm=='augmented':
                    ref=prior[arm if k=='follow' else 'damp']
                    check({j:v[j] for j in COUNTERS}==ref,'Existing display counts changed')
    return True


if __name__=='__main__':
    verify()
    print('Verified two development groups, three corridor inputs, two stages and source hashes')
