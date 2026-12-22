"""Offline integrity and numerical consistency checks for the research release."""
from pathlib import Path
import hashlib,json,math,re
from wall_field.verify import compare,check
from cross_support.verify import main as cross_check

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
VISIT=ROOT/'visit_signal'


def digest(path):
    data=path.read_bytes()
    if path.suffix in ('.py','.md','.json'):
        data=data.replace(b'\r\n',b'\n')
    return hashlib.sha256(data).hexdigest()


def load(path):
    data=json.loads(path.read_text('utf8'))
    def inspect(x):
        if isinstance(x,dict):
            for k,v in x.items():
                if v is None and k in ('median_m','p90_m') and x.get('no_fix',-1)==x.get('references'):
                    continue
                inspect(v)
        elif isinstance(x,list):
            check(len(x)<=12,'Unexpected array')
            for v in x:
                inspect(v)
        elif isinstance(x,str):
            check(re.fullmatch('[0-9a-f]{64}',x),'Unexpected text')
        else:
            check(isinstance(x,(int,float)) and math.isfinite(x),'Invalid number')
    inspect(data)
    return data


def provenance(root,src):
    for k,v in src.items():
        if k.endswith(('.json','.py','.npz','.md')):
            check(digest(root/k)==v,'Changed '+k)


def visits():
    fit=load(VISIT/'training.json')
    data=load(VISIT/'metrics.json')
    prior=load(ROOT/'cross_support'/'metrics.json')
    check(fit['source']==data['source']['input']['training'],'Model source')
    check(data['weights']==fit['weights'],'Weights')
    provenance(VISIT,fit['source'])
    provenance(VISIT,data['source']['files'])
    provenance(ROOT,data['source']['external'])
    check(digest(VISIT/'predict.py')==data['source']['input']['predict'],'Ranker source')
    for k in ('session','route'):
        check(sum(a[k]['marks'] for a in fit['counts'].values())==4032,'Marker count')
        check(sum(a[k]['walks'] for a in fit['counts'].values())==311,'Walk count')
    check(sum(a[k]['pairs'] for a in fit['counts'].values() for k in a)==fit['models']['joint']['rows'],'Training count')
    check(data['checks']==252 and data['predictions']==189,'Prediction or display coverage')
    check(set(data['modes'])==set(prior['modes']),'Missing mode')
    for m,v in data['modes'].items():
        compare(v)
        for tag,k in [('legacy','guard'),('baseline','baseline'),('legacy_now','now'),('legacy_history','history')]:
            check(v['scores'][tag]==prior['modes'][m]['scores'][k],'Reference screen')
        for key in v['scores']:
            check(v['hands'][key]['references']==260 and v['no_pressure'][key]['references']==144,'Subset sizes')
            check(v['movement'][key]['changed_ticks']==0,'Changed floor')
        for name,t in v['point'].items():
            check(sum(a['total'] for a in t.values())==691,'Point audit')
            check(sum(a['final'] for a in t.values())==v['scores'][name]['pass5'],'Display count')
            for a in t.values():
                check(a['strong']<=a['top']<=a['covered']<=a['total'],'Candidate audit')
    return fit,prior


def check_counts(score,reference,pairs):
    check(score['references']==691 and score['level_changes']==98 and score['no_fix']==0,'Denominator')
    check(score['pass3']<=score['pass5']<=score['floor_count']==reference['floor_count'],'Distances')
    check(score['pass5']+score['wrong_xy_only']+score['wrong_floor_only']+score['wrong_both']==691,'Errors')
    for radius,q in pairs.items():
        check(q['gain']-q['loss']==score['pass'+radius]-reference['pass'+radius],'Pairs')
        check(q['better_routes']+q['worse_routes']<=25,'Routes')


def main():
    cross_check()
    fit,radio=visits()
    old=load(ROOT/'recorder_channels'/'metrics.json')
    provenance(ROOT,old['code'])
    check(old['score']==digest(ROOT/'recorder_channels'/'evaluate.py'),'Sensor scoring')
    run=load(HERE/'metrics.json')
    check(run['weights']==fit['weights'] and run['source']['model']==fit['source'],'Mobile model')
    check(run['source']['previous']==old['code'],'Sensor inputs')
    provenance(ROOT,run['source']['source'])
    check(run['counts']['checks']==126 and run['counts']['ticks']==56533,'Replays')
    for mode in ('rotation','both'):
        g=run['modes'][mode]
        for k,table in g['groups'].items():
            check(table['baseline']==old['groups'][k][mode],'Mismatched channel baseline')
        scores=g['groups']['all']
        for name,s in scores.items():
            check_counts(s,scores['baseline'],g['paired'][name])
            check(g['motion'][name]['ticks']==56533,'Half seconds')
    stable=load(HERE/'stability.json')
    provenance(HERE,stable['source'])
    check(stable['source']['prior']==run['source'] and stable['source']['frozen']==digest(HERE/'metrics.json'),'Magnetic input')
    smooth=load(HERE/'motion.json')
    src=smooth['source']
    for k,v in [('motion','motion.py'),('plan','MOTION.md'),('prior','stability.json'),
        ('radio','../cross_support/metrics.json'),('controller','../cross_support/control.py')]:
        check(src[k]==digest(HERE/v),'Interpolation '+k)
    check(src['mobile']==stable['source'],'Inertial filter version')
    for a,modes in [(stable,('both','rotation')),(smooth,('both','rotation','full','fast'))]:
        check(a['checks']==len(modes)*63,'Display coverage')
        for m in modes:
            d=a['modes'][m]
            prev=run['modes'][m]['groups']['all'] if m in run['modes'] else radio['modes'][m]['scores']
            check(d['scores']['baseline']['pass5']==prev['baseline']['pass5'],'Comparison changes')
            for tag,refs in d['paired'].items():
                for name,s in d['scores'].items():
                    check_counts(s,d['scores'][tag],refs[name])
                    check(d['motion'][name]['ticks']==56533,'Speed metrics')
            if a is stable:
                check(d['scores']['short']==prev['short'],'Short controller changed')
            else:
                ref=stable['modes'][m]['scores']['brake'] if m in stable['modes'] else prev['guard']
                check(all(d['scores']['corrected'][k]==ref[k] for k in ('pass3','pass5','floor_count','changes_joint')),'Motion input')
    bins=load(HERE/'strata.json')
    for k,v in [('code','strata.py'),('plan','STRATA.md'),('motion','motion.json')]:
        check(bins['source'][k]==digest(HERE/v),'Group version '+k)
    check(bins['source']['source']==smooth['source'],'Group scoring input')
    groups=bins['groups']
    for k,n in [('all',691),('hand_protocol',260),('no_pressure',144),('below_zero',20),('new_place',6),('transition',98)]:
        check(groups[k]['total']==n,'Cohort '+k)
    check(groups['gap30']['total']<=groups['gap5']['total'],'Reception intervals')
    check(groups['below_gap30']['total']<=min(groups['gap30']['total'],20),'Low levels')
    for name,m,kind in [('both','both','baseline'),('rotation','rotation','baseline'),
            ('both_mag','both','corrected'),('rotation_mag','rotation','corrected'),('radio','full','corrected')]:
        check(groups['all']['scores'][name]==smooth['modes'][m]['scores'][kind],'Whole study')
        for k,l in [('below_zero','other_levels'),('gnss5','gap5')]:
            for val in ('references','pass5','floor_count','pass3','changes_joint'):
                check(groups[k]['scores'][name][val]+groups[l]['scores'][name][val]==groups['all']['scores'][name][val],'Partition '+val)
    print('Verified 311 training walks, pooled scores, sensor and display comparisons, and strata.')


if __name__=='__main__':
    main()
