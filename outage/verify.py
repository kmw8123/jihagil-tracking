"""Offline integrity and denominator checks. Uses only the standard library."""
import json
from pathlib import Path
from uah_trial.verify import digest,check,verify_freeze

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def sources(doc,base=HERE):
    for k,sha in doc['source'].items():
        path = (base/k).resolve()
        check(path.is_relative_to(ROOT) and path.is_file() and digest(path)==sha,k)


def verify_set(modes,group,methods,expected):
    n,levels,ticks = (314,314,11023) if group=='development' else (210,209,9438)
    check(set(modes)==set(expected),'Receiver schedules')
    for tag,row in modes.items():
        scores = row['scores']
        check(set(scores)==set(row['screens'])==set(methods)|{'baseline'},'Scores')
        check(set(row['paired'])==set(methods),'Paired comparisons missing')
        for name,stats in scores.items():
            profile = row['screens'][name]
            check(profile['ticks']==ticks and profile['missing']==0,'Clock')
            check(stats['references']==n and stats['floor_count']==levels,'Floor or label count')
            check(stats['pass5']==stats['joint'] and stats['joint_pct']==round(stats['pass5']*100/n,2),
                  'Joint total')
            check(0<=stats['pass3']<=stats['pass5']<=levels and
                  stats['wrong_xy_only']+stats['pass5']==levels,'Horizontal performance')
            check(stats['wrong_both']+stats['wrong_floor_only']+stats['missing']==n-levels,'Floor errors')
            if name=='baseline':
                continue
            pairs = row['paired'][name]
            all_rows = pairs['all']
            check(all_rows['n']==n and all_rows['before']==scores['baseline']['pass5'] and
                  all_rows['after']==stats['pass5'],'Mismatched reference')
            for v in pairs.values():
                check(0<=v['loss']<=v['before']<=v['n'] and 0<=v['gain']<=v['n']-v['before']
                      and v['before']+v['gain']-v['loss']==v['after'],'Paired gains/losses')
            for subset in ('phone_','route_','age'):
                keys = [k for k in pairs if (k.startswith(subset) or
                        (subset=='age' and k in ('recent','between','stale')))]
                for col,v in all_rows.items():
                    check(sum(pairs[k][col] for k in keys)==v,'Nonexhaustive '+subset)


def verify():
    verify_freeze()
    fit = read('fit')
    sources(fit)
    check(fit['dev_chords']['before']['n']==fit['dev_chords']['after']['n']==238,'Survey')
    for fold,item in fit['folds'].items():
        check(item['train']==[k for k in [1,2,4] if str(k)!=fold] and len(item['coeff'])==9,
              'Route leakage or weights')
    burst = read('interruption')
    sources(burst)
    transition = read('transition')
    sources(transition)
    conditions = ['full','sparse','none']
    for group in ['development','regression']:
        doc = read(group)
        sources(doc)
        check(doc['scoring']==digest(HERE/'evaluate.py'),'Scorer')
        screen = read('display_'+group)
        sources(screen)
        verify_set(doc['modes'],group,['learned','recover'],conditions)
        verify_set(screen['modes'],group,['damped','coast'],conditions)
        verify_set(burst[group],group,['coast','guard'],conditions+['0','40','80'])
        if set(transition[group])!=set(burst[group]):
            raise ValueError('Missing transition schedule')
        merged = {}
        for mode,row in transition[group].items():
            merged[mode] = {k:dict(burst[group][mode][k],continuous=record)
                            for k,record in row.items()}
        verify_set(merged,group,['coast','guard','continuous'],conditions+['0','40','80'])
        check(merged['none']['scores']['continuous']==merged['none']['scores']['baseline'],
              'No radio transition')
        for mode in conditions:
            baseline = doc['modes'][mode]['scores']['baseline']
            check(baseline==screen['modes'][mode]['scores']['baseline']==
                  burst[group][mode]['scores']['baseline'],'Control')
            check(screen['modes'][mode]['scores']['coast']==burst[group][mode]['scores']['coast'],
                  'Changed displayed locations')
            if group=='regression':
                check(baseline==read('../uah_trial/sensitivity')['scores'][mode],'Trial mismatch')
            if mode=='none':
                check(baseline==burst[group][mode]['scores']['guard'],'Missing radio fallback')
    diagnostics = read('diagnostics')
    sources(diagnostics,ROOT)
    check(diagnostics['endpoint']['all']['joint5']==112 and
          diagnostics['commitment']==read('../uah_trial/result')['commitment'],'Wrong endpoints')
    for section in ('adjacent','three_intervals'):
        for entry in diagnostics[section].values():
            for policy in ('imu','fused'):
                x = entry[policy]
                check(abs(sum(x['contribution_m'].values())-x['endpoint_mae_m'])<.001,
                      'Attribution mismatch')
    run = read('carry')
    sources(run,ROOT)
    sessions = list(run['sessions'].values())
    check(sum(x['pairs'] for x in sessions)==194 and sum(x['excluded'] for x in sessions)==38,
          'Running coverage')
    check(sum(x['scores']['calibrated']['within_15'] for x in sessions)==170,'Running turns')
    check(sum(x['nonzero_bias'] for x in sessions)==0,'Unexpected bias')
    print('Verified 314 development and 210 replay marks, 6 reception schedules and 194 running turns.')


if __name__=='__main__':
    verify()
