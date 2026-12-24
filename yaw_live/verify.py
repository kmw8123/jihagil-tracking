"""Verify report integrity against public dependencies. No sensor cache or NumPy."""
from . import ARMS,ATOL,MODES,check,hashes,read

COUNTS={'ticks','changes','brakes','direct','within_two'}


def verify(report=None):
    d=read('parity') if report is None else report
    check(set(d)=={'source','controls','groups','tolerance_m'} and d['source']==hashes(),
          'Source differs from the replay')
    check(d['tolerance_m']==ATOL,'Position tolerance changed')
    controls=read('../yaw_anchor/switch')['controls']
    check(d['controls']==dict(walks=63,ticks=56533,active=875,affected=1)
          and all(controls[k]==n for k,n in d['controls'].items()),'Unexpected coverage')
    ref=read('../yaw_anchor/motion')['groups']
    check(set(d['groups'])==set(MODES),'Missing group')
    for group,modes in MODES.items():
        check(set(d['groups'][group])==set(modes),'Missing schedule')
        for mode in modes:
            cards=d['groups'][group][mode]
            check(set(cards)==set(ARMS),'Missing controller')
            for arm,c in cards.items():
                r=ref[group][mode][arm]
                check(set(c)==COUNTS|{'max_abs_m'} and 0<=c['max_abs_m']<=ATOL,'Tolerance')
                check(all(type(c[k]) is int and c[k]>=0 and c[k]==r[k] for k in COUNTS),
                      'Different display counts')
                check(c['ticks']==controls['ticks'] and
                      c['changes']==controls['active' if group=='missing' else 'ticks']
                      and c['direct']<=c['within_two']<c['ticks']
                      and c['brakes']<=c['changes'] and (arm=='brake' or c['brakes']==0),
                      'Inconsistent counters')
    return True


if __name__=='__main__':
    verify()
    print('Verified two groups, eight schedules, three display modes and source hashes')
