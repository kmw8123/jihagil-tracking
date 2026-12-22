"""Validate aggregate reports and their versioned source files without local sensor data."""
from pathlib import Path
import hashlib
import json
import re


HERE=Path(__file__).resolve().parent


def digest(name):
    return hashlib.sha256((HERE/name).read_bytes()).hexdigest()


def read(name):
    obj=json.loads((HERE/name).read_text('utf8'))
    def audit(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if k.endswith('.py') and isinstance(v,str):
                    path=HERE.parent/k if '/' in k else HERE/k
                    check(digest(path)==v,'Changed '+k)
                audit(v)
        elif isinstance(x,list):
            for v in x:
                audit(v)
        elif isinstance(x,str):
            check(re.fullmatch('[0-9a-f]{64}',x),'Unexpected string value')
    audit(obj)
    return obj


def check(b,err):
    if not b:
        raise ValueError(err)


def compare(group):
    ref=group['scores']['baseline']
    for key,s in group['scores'].items():
        n=s['references']
        check(n==691 and not s['missing'] and s['changes']==98,'Bad reference count')
        check(s['floor_count']==ref['floor_count'] and s['changes_joint']<=98,'Different floors')
        check(s['pass3']<=s['pass5']<=s['floor_count'],'Inconsistent tolerances')
        check(s['pass5']+s['wrong_floor_only']+s['wrong_xy_only']+s['wrong_both']==n,'Unassigned error')
        check(group['motion'][key]['ticks']==56533,'Stream length changed')
        for d in (3,5):
            q=s['vs_baseline'][str(d)+'m']
            check(q['gain']-q['loss']==s['pass'+str(d)]-ref['pass'+str(d)],'Changed pair count')
            check(q['routes_better']+q['routes_worse']+q['routes_equal']==25,'Route group count')


def main():
    a=read('metrics.json')
    d=read('diagnosis.json')
    u=read('heading.json')
    p=read('particles.json')
    g=read('dropout.json')
    rev=read('reversal.json')
    check(rev['checks']==252 and rev['source']==digest('reversal.py'),'Reversal replay')
    for m,group in rev['modes'].items():
        compare(group)
        check(group['scores']['baseline']==a['modes'][m]['scores']['baseline'],'Reversal control drift')
    v=read('velocity.json')
    check(v['checks']==252,'Velocity checks missing')
    for m,group in v['modes'].items():
        compare(group)
        check(group['scores']['baseline']==a['modes'][m]['scores']['baseline'],'Velocity control mismatch')
        check(('bank' in group['scores'])==(m in ('fast','full')),'Radio conditions mixed')
    for file,obj in [('diagnose',d),('score',a),('dropout',g)]:
        check(obj['source']==digest(file+'.py'),'Changed diagnostic')
    for part,key in ((u,'bearing'),(p,'particles'),(p,'filter_eval'),(v,'velocity')):
        check(part['source'][key]==digest(key+'.py'),'Changed heading or velocity code')
    check(u['source']['heading']==digest('heading_eval.py'),'Changed direction code')
    for key in ('train','evidence'):
        check(a['training']['source'][key]==digest(key+'.py'),'Changed model')
    check(a['predictions']['source']['predict']==digest('predict.py'),'Changed replay')
    check(a['predictions']['weights']==a['training']['weights'],'Changed weights')
    check((a['predictions']['checks'],u['checks'],p['checks'])==(63,63,126),'Prefix tests')
    prior=json.loads((HERE.parent/'turn_arrival'/'metrics.json').read_text('utf8'))
    for m in ('fast','full','sparse','none'):
        f=a['modes'][m]
        compare(f)
        r=f['scores']['baseline']
        for key,v in prior['exterior']['modes'][m]['scores']['propagated'].items():
            if key!='vs_baseline':
                check(r[key]==v,'Baseline changed')
        info=d['modes'][m]['all']
        check(info['total']==r['wrong_xy_only']==info['covered']+info.get('no_drawing',0),'Map coverage')
        for k in f['scores']:
            p5=f['scores'][k]['vs_baseline']['5m']
            for move in ('gain','loss'):
                check(sum(v[k+'_'+('gains' if move=='gain' else 'losses')] for v in f['coverage'].values())==p5[move],
                      'Different paired scores')
    for k in ('forced','natural'):
        for report in (u,p):
            compare(report[k])
            check(report[k]['scores']['baseline']==u[k]['scores']['baseline'],'Baseline discrepancy')
        if k=='natural':
            check(u[k]['scores']['baseline']==a['modes']['fast']['scores']['baseline'],'Different comparison')
    count=g['counts']
    check(sum(count[k] for k in ('no_pair_support','inconsistent_bearing','held_radio'))==count['interrupted']
          ==u['counts']['interrupted'],'Different gap attribution')
    print('Four modes and two heading conditions, display counts, paired outcomes and gap causes verified')


if __name__=='__main__':
    main()
