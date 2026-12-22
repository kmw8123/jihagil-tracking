"""Offline checks for aggregate releases. Does not require access to any recordings."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
from wall_field.verify import compare,check


HERE=Path(__file__).resolve().parent


def digest(key):
    return hashlib.sha256((HERE/(key+'.py')).read_bytes()).hexdigest()


def load(name):
    a=json.loads((HERE/name).read_text('utf8'))
    def inspect(q):
        if isinstance(q,dict):
            for k,v in q.items():
                if k.endswith('.py') and isinstance(v,str):
                    path=HERE.parent/k if '/' in k else HERE/k
                    check(hashlib.sha256(path.read_bytes()).hexdigest()==v,'Changed dependency '+k)
                inspect(v)
        elif isinstance(q,list):
            for v in q:
                inspect(v)
        elif isinstance(q,str):
            check(re.fullmatch('[0-9a-f]{64}',q),'Non-aggregate string in report')
    inspect(a)
    return a


def code(src,keys):
    for key in keys.split():
        check(src[key]==digest(key),'Source mismatch '+key)


def runs(d,ref):
    check(d['checks']==252 and set(d['modes'])=={'full','sparse','fast','none'},'Incomplete replay')
    for m,row in d['modes'].items():
        compare(row)
        check(row['scores']['baseline']==ref[m]['scores']['baseline'],'Changed baseline')
        check(sum(t['marks'] for t in row['cases'].values())==691,'Marker classes')
        for k,s in row['scores'].items():
            check(row['strata'][k]['places']['hits']==s['pass5'],'Different place scores')
            check(not row['changes'][k]['changed_ticks'],'Floor changed')
            for flag in ('gain','loss'):
                check(sum(q[k+'_'+flag] for q in row['cases'].values())==s['vs_baseline']['5m'][flag],
                    'Case counts disagree')


def main():
    a=load('metrics.json')
    b=load('ahead.json')
    c=load('forecast_accuracy.json')
    wall=json.loads((HERE.parent/'wall_field'/'metrics.json').read_text('utf8'))
    lag=load('lag.json')
    check(lag['source']==digest('lag') and lag['base']==a['source'],'Lag experiment')
    fast=a['modes']['fast']
    for key,row in lag['groups'].items():
        check(row['marks']==fast['cases'][key]['marks'],'Lag categories')
        check(row['blend']-row['lost_to_cap']+row['helped_by_cap']==row['display'],'Speed constraint count')
    check(sum(v['display'] for v in lag['groups'].values())==fast['scores']['consensus']['pass5'],'Rendered consensus')
    runs(a,wall['modes'])
    runs(b,a['modes'])
    arr=load('arrival.json')
    code(arr['source'],'arrival')
    check(arr['source']['previous']==b['source'],'Different follow scores')
    runs(arr,a['modes'])
    for k in ('paired','carry'):
        check(arr['modes']['none']['scores'][k]==arr['modes']['none']['scores']['baseline'],'No RF fallback')
    control=a['source']
    code(control,'control evaluate')
    code(control['prediction'],'predict')
    train=control['prediction']['training']
    code(train,'train history pair')
    code(train['input'],'prepare')
    check(train==a['training']['source'] and a['prediction']['source']==control['prediction'],'Old training')
    check(a['prediction']['weights']==a['training']['weights'] and a['prediction']['checks']==189,'Current model')
    for k in ('route','session'):
        counts=sum((Counter(v[k]) for v in a['training']['training'].values()),Counter())
        check(counts['measurements']==4032 and counts['walks']==311,'Training measurements')
    src=b['source']
    check(src['base']==control and b['predictions']['source']==src['ahead'],'Forecast version')
    code(src,'fusion early_eval')
    code(src['ahead'],'forecast update')
    code(src['ahead']['training'],'early')
    updated=b['training']['source']
    check(src['ahead']['training']==updated and updated['base']==train and
          updated['predict']==control['prediction'],'Wrong lead model')
    check(b['predictions']['weights']==b['training']['weights'] and b['predictions']['checks']==126,'Lead model')
    for m,t in b['events'].items():
        check(t['ticks']==56533 and t['any']<=t['wifi']+t['ble'],'Event counts')
        for key in ('trust','present','alone'):
            check(t[key]==t[key+'_lt_two_5s']+t[key+'_at_least_two_5s'],'Counting overlapping intervals')
    check(b['events']['none']['any']==b['events']['none']['trust']==b['events']['sparse']['ble']==0,'RF mask')
    check(all(s==b['modes']['none']['scores']['baseline'] for s in b['modes']['none']['scores'].values()),
          'Disabled lead module altered results')
    check(c['source']==digest('diagnose') and c['prediction']==src['ahead'],'Forecast diagnostics')
    for m,d in c['modes'].items():
        check(d['all']['marks']==691 and Counter(d['all'])==sum(
            (Counter(d[k]) for k in ('stable','changed','short')),Counter()),'Forecast strata')
        for row in d.values():
            check(row['best3']<=row['best5']<=row['pool5']<=row['available']<=row['marks'],'Forecast outcomes')
    print('Source hashes, training, replay, event masks, 3 & 5 m, route groups and forecast checks passed')


if __name__=='__main__':
    main()
