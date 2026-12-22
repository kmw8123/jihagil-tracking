"""Check committed aggregates without models, radio identifiers or local recordings."""
from pathlib import Path
import hashlib
import json
import math
import re

HERE=Path(__file__).resolve().parent


def check(ok,why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def clean(x):
    if isinstance(x,dict):
        for v in x.values():
            clean(v)
    elif isinstance(x,list):
        check(len(x)==2,'Unexpected sequence')
        for v in x:
            clean(v)
    elif isinstance(x,str):
        check(re.fullmatch('[0-9a-f]{64}',x),'Unexpected text')
    else:
        check(isinstance(x,(int,float)) and math.isfinite(x),'Invalid value')


def main():
    result=json.loads((HERE/'metrics.json').read_text('utf8'))
    audit=json.loads((HERE/'prefix.json').read_text('utf8'))
    clean(result)
    clean(audit)
    prior=json.loads((HERE.parent/'sequence_match/metrics.json').read_text('utf8'))
    ref=json.loads((HERE.parent/'signal_sequence/metrics.json').read_text('utf8'))
    check(result['weights']==dict(landmark=ref['training']['weights'],
        alignment=prior['training']['weights']),'Weight mismatch')
    for k,v in result['source'].items():
        check(digest((HERE.parent if '/' in k else HERE)/k)==v,'Changed source '+k)
    check(result['prefix_checks']==252 and result['peak']<=1.50001,'Speed or replay')
    check(audit['source']==digest(HERE/'prefix.py') and audit['metrics']==digest(HERE/'metrics.json'),
          'Changed marker prefix inputs')
    expected=dict(full=(597,651,92,1),fast=(595,651,92,1),sparse=(553,600,79,1),none=(543,584,77,0))
    check(audit['checks']=={m:691 for m in expected} and audit['ticks']>0,'Marker coverage')
    for m,nums in expected.items():
        info=result['modes'][m]
        scores=info['scores']
        old=prior['modes'][m]['scores']['strict']
        check(all(scores['baseline'][k]==v for k,v in old.items() if k!='vs_baseline'),'Prior mismatch')
        new=scores['guard']
        check((new['pass3'],new['pass5'],new['changes_joint'],new['vs_baseline']['5m']['gain'])==nums,
              'Guard changed')
        check(set(scores)==set('baseline guard now history repeat veto no_history short short_guard'.split()),
              'Missing variant')
        check(info['errors']['cases']==old['wrong_xy_only'],'Bad failure audit')
        cohort=info['original_neither']
        check(cohort['original']==21 and cohort['truncated']==4,'Group changed')
        if m in ('fast','full'):
            check(cohort['cases']==21 and cohort['prior']==16 and cohort['guard_hits']==0,'Mismatch')
        for key,r in scores.items():
            check(r['references']==691 and not r['missing'] and r['changes']==98,'Coverage')
            check(r['pass3']<=r['pass5']<=r['floor_count']==old['floor_count'],'Level')
            check(r['pass5']+r['wrong_both']+r['wrong_xy_only']+r['wrong_floor_only']==691,'Errors')
            check(info['motion'][key]['ticks']==56533 and not info['switches'][key]['changed_ticks'],'Clock')
            for name,distance in [('pass3','3m'),('pass5','5m')]:
                a=r['vs_baseline'][distance]
                check(r[name]-old[name]==a['gain']-a['loss'],'Delta mismatch')
                check(a['routes_better']+a['routes_worse']+a['routes_equal']==25,'Routes')
    print('Verified 4 modes, 9 displays, 252 half-walk and 2764 marker prefix checks.')


if __name__=='__main__':
    main()
