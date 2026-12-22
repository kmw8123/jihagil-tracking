"""Offline aggregate checks. No raw records or environment variables required."""
from pathlib import Path
import hashlib
import json

HERE=Path(__file__).resolve().parent


def check(condition,name):
    if not condition:
        raise ValueError(name)


def compare(rows,n):
    base=rows['baseline']
    for r in rows.values():
        check(r['references']==n and r['pass3']<=r['pass5']<=r['floor']<=n,'Denominator')
        check(r['first_5m']<=r['first_floor']<=r['changes']==base['changes'],'Transition')
        for key,delta in [('pass3','3m'),('pass5','5m'),('floor','level')]:
            check(r[key]-base[key]==r[delta]['gain']-r[delta]['loss'],'Unpaired result')


def main():
    d=json.loads((HERE/'metrics.json').read_text('utf8'))
    ref=HERE.parent/'wall_field'/'metrics.json'
    prior=json.loads(ref.read_text('utf8'))['modes']
    for k,v in d['source'].items():
        path={'encoder':HERE.parent/'signal_sequence'/'history.py','control':ref}.get(k,HERE/k)
        check(hashlib.sha256(path.read_bytes()).hexdigest()==v,'Changed '+k)
    check(d['prefix_checks']==252,'Missing replay')
    train=d['training']
    check(train['walks']==42 and train['missing_marks']==0 and train['folds']==4,'Training')
    compare(train['scores'],584)
    for m in ('fast','full','sparse','none'):
        item=d['modes'][m]
        compare(item['paired'],691)
        compare(item['absent'],144)
        check(item['absent_walks']==12,'Pressure')
        base=prior[m]['scores']['baseline']
        check(all(base[k]==item['scores']['baseline'][k] for k in base if k!='vs_baseline'),'Baseline')
        for k,a in item['paired'].items():
            b=item['scores'][k]
            check(a['changes']==98 and a['first_5m']==b['changes_joint'],'Changes')
            check(a['floor']==b['floor_count'] and b['missing']==0,'Floor')
            for t,distance in [('pass3','3m'),('pass5','5m')]:
                check(a[t]==b[t],'Score')
                check(all(b['vs_baseline'][distance][q]==v for q,v in a[distance].items()),'Gain/loss')
            flips=item['switches'][k]
            check(flips['5s']<=flips['10s']<=flips['30s']<=flips['changes'],'Flips')
            if k!='baseline':
                check(flips['changed_ticks']==item['usage'][k]['active'],'Display')
            if m in ('sparse','none'):
                check(flips['changed_ticks']==0 and a==item['paired']['baseline'],'Receiver mask')
    print('Verified training proxy, all four development conditions and 252 prefix checks.')


if __name__=='__main__':
    main()
