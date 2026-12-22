"""Offline checks of paired aggregates and source digests without private data or models."""
from pathlib import Path
import hashlib
import json
import math
import re

HERE=Path(__file__).resolve().parent
YEARS=('2018','2019','2020','2022','2025')


def check(ok,issue):
    if not ok:
        raise ValueError(issue)


def simple(x):
    if isinstance(x,dict):
        for v in x.values():
            simple(v)
    elif isinstance(x,list):
        check(0<len(x)<=7,'unexpected array')
        for v in x:
            simple(v)
    elif isinstance(x,str):
        check(re.fullmatch('[0-9a-f]{64}',x),'unexpected text')
    else:
        check(isinstance(x,(int,float)) and math.isfinite(x),'not finite')


def read(name):
    data=json.loads((HERE/(name+'.json')).read_text('utf8'))
    simple(data)
    check(len(data['source'])>=5,'missing sources')
    for file,value in data['source'].items():
        p=(HERE/file).resolve()
        check(p.is_relative_to(HERE.parent) and p.suffix in ('.py','.json','.md'),'bad dependency')
        check(hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==value,file+' changed')
    return data


def balanced(s,correct_floor):
    check(s['references']==691 and not s['missing'],'changed denominator')
    check(s['pass3']<=s['pass5']<=s['floor_count']==correct_floor,'changed floor')
    check(s['pass5']+s['wrong_xy_only']==correct_floor,'bad 5m count')
    check(s['wrong_both']+s['wrong_floor_only']==691-correct_floor,'missing errors')
    check(s['changes_joint']<=98,'changed transition count')


def conditions(a):
    check(a['walks']==63 and a['cuts']==691 and a['peak_step']<=1.50001,'clock')
    schema=('baseline tracks motion points permissive strict instant distance',
            'baseline tracks age signal combined veto speed loose smooth',
            'baseline veto joint selective lead residual gentle adapt')
    check(any(set(a['scores'])==set(keys.split()) for keys in schema),'missing display')
    for key,s in a['scores'].items():
        balanced(s,684)
        check(not a['changes'][key]['changed_ticks'] and a['motion'][key]['ticks']==56533,'screen')
        sub=a['subsets'][key]['subsets']
        for group in (YEARS,('repeated','new_pair'),('repeated','known_ends','new_end')):
            check(sum(sub[k]['count'] for k in group)==691 and
                  sum(sub[k]['pass5'] for k in group)==s['pass5'],'missing subgroup')
        check(sub['changed']['count']==98 and sub['changed']['pass5']==s['changes_joint'],'transition')
        for r in ('3','5'):
            d=s['vs_baseline'][r+'m']
            check(s['pass'+r]-a['scores']['baseline']['pass'+r]==d['gain']-d['loss'],'unpaired')
            check(d['routes_better']+d['routes_worse']+d['routes_equal']==25,'routes')
    return a['scores']


def mobile_report():
    d=read('mobile')
    check(d['checks']==63 and d['peak_step']<=1.50001 and len(d['scores'])==10,'phone coverage')
    prior=json.loads((HERE.parent/'magnetic_visits/motion.json').read_text('utf8'))['modes']
    for k,tag in [('gps','both'),('off','rotation')]:
        check(d['scores'][k]==prior[tag]['scores']['corrected'],'unpaired phone control')
    groups=d['groups']
    for key,s in d['scores'].items():
        balanced(s,669)
        check(groups['change']['pass5'][key]==s['changes_joint'] and
              sum(groups[y]['pass5'][key] for y in YEARS)==s['pass5'],'mobile subgroups')
        check(d['motion'][key]['ticks']==56533,'phone ticks')
        for ref in ('gps','off'):
            for r in ('3','5'):
                delta=d['paired'][ref][key][r]
                check(delta['gain']-delta['loss']==s['pass'+r]-d['scores'][ref]['pass'+r],'phone change')
    check([groups[k]['total'] for k in ('change','below_zero','gap30','hand_protocol')]==[98,20,231,260],
          'phone groups')
    check(d['scores']['conservative_turn']['pass5']==500,'mobile estimate')
    live=read('live')
    check(live['ticks']==56533 and live['walks']==63 and live['position_difference_m']<=1.e-6
          and live['weight_difference']<=1.e-7 and live['scores']==d['scores']['conservative_turn'],
          'streaming GPS selection')


def main():
    tr=read('training')
    check(len(tr['counts'])==4 and all(x['markers']==4032 and x['walks']==311
           for x in tr['counts'].values()),'training examples')
    check(sum(x['rows'] for x in tr['counts'].values())==tr['models']['tracks']['pairs']==580839,'pairs')
    diag=read('audit')
    check(diag['groups']['all']==dict(n=691,pass5=651,xy_only=33) and diag['routes']['total']==25,'cohort')
    check(diag['errors']['direction']+diag['errors']['length']==diag['errors']['resolved']==28,'error geometry')
    lag=read('lag')['counts']
    check(sum(q['n'] for k,q in lag.items() if k!='all')==lag['all']['n']==33,'lag analysis')
    raw,guard,final=(read(k) for k in ('metrics','guard','display'))
    a,c,z=map(conditions,(raw,guard,final))
    check(a['tracks']==c['tracks'] and c['veto']==z['veto'],'different control')
    check(a['baseline']==c['baseline']==z['baseline'],'control changed')
    ref=json.loads((HERE.parent/'cross_support/metrics.json').read_text('utf8'))['modes']['full']
    check(all(a['baseline'][k]==v for k,v in ref['scores']['guard'].items() if k!='vs_baseline'),'baseline drift')
    check((a['tracks']['pass5'],c['age']['pass5'],z['gentle']['pass5'])==(648,651,652),'changed proposal')
    for k,t in final['timing'].items():
        check(t['total']==z[k]['wrong_xy_only']==sum(t.get(i,0) for i in
            ('earlier','later','both','neither')),'timing mismatch')
    mobile_report()
    print('Verified 311 training walks, 63 paired development walks, 25 route groups, 691 references and 10 mobile displays.')


if __name__=='__main__':
    main()
