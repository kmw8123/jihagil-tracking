"""Offline consistency tests of published method choices, clocks and measurements."""
from math import isfinite
from field16.verify import verify_table
from uah_trial.verify import check
from . import HERE, MODES, stamps
from .policy import read, proposal

NAMES = {'grid','blend','near','limit','trust','outage','support','nearby'}


def artifact(key):
    doc = read(key)
    source = doc['source']
    check(source and all((HERE/k).resolve().is_relative_to(HERE.parent) for k in source), 'Source scope')
    check(source == stamps(' '.join(source)), 'Source change in '+key)
    return doc


def control(row, ref, names, n, ticks):
    counts = dict(scores=ref['scores']['deferred'],screens=ref['screens']['deferred'])
    verify_table(row, counts, n, ticks, names)


def candidates(row, previous, score, pair):
    for parent, a, b in (('all','old_hit','old_miss'),('old_miss','old_empty','old_available'),
                         ('new_miss','new_empty','new_available')):
        check(all(row[parent][k] == row[a][k]+row[b][k] for k in row[parent]), 'Candidate split')
    for r in row.values():
        check(0 <= r['grid_top'] <= r['grid_candidates'] <= r['either'] <= r['n']
              and r['old_candidates'] <= r['either'] <= r['grid_candidates']+r['old_candidates']
              and 0 <= r['old'] <= r['n'] and 0 <= r['after'] <= r['n'], 'Peak counts')
    check(row['all']['n'] == pair['n'] and row['all']['old'] == pair['before'] and
          row['all']['after'] == pair['after'] == score['pass5'] and
          row['gain']['n'] == row['old_miss']['after'] == pair['gain'] and
          row['loss']['n'] == row['new_miss']['old'] == pair['loss'], 'Recovery')
    check(row['new_miss']['after'] == 0 and row['new_miss']['n'] == pair['n']-pair['after']
          and row['old_empty']['old_candidates'] == row['new_empty']['grid_candidates'] == 0,
          'Failure sets')
    if previous:
        check(row['old_available']['n'] == previous['failed']['any'], 'Old candidate count')


def models():
    folds = artifact('stride')['folds']
    check(set(folds)=={'1','2','4','None'} and folds['None']['pairs']==237, 'Fold set')
    for omit, row in folds.items():
        check(row['routes']==[n for n in (1,2,4) if str(n)!=omit], 'Train routes')
        check(len(row['coef'])==5 and all(map(isfinite,row['coef'])), 'Motion fit')
    spans = artifact('displacement')['spans']
    for k,n in (('1',242),('3',254),('6',210)):
        check(spans[k]['count']==n, 'Diagnostic size')
        for key in ('old','axis','fit','blended'):
            m=spans[k][key]
            check(0<=m['pass3']<=m['pass5']<=n and 0<=m['median_m']<=m['p90_m'], 'Motion score')


def verify():
    models()
    choice = artifact('choice')
    check(choice == proposal(), 'Policy change')
    kind, view = choice['kind'], choice['view']
    old = read('../trail_vote/breakdown')['regression']
    for g,n,ticks in [('development',314,11023),('regression',210,9438)]:
        doc = artifact(g)
        check(('choice.json' in doc['source']) == (g=='regression'), 'Choice linkage')
        prev = read('../trail_vote/'+g)['modes']
        methods = {'soft','blended'} if g=='development' else {kind}
        check(set(doc['tables']) == methods, 'Grid comparison')
        for info in doc['tables'].values():
            check(set(info['modes'])==set(MODES), 'Schedules')
            for mode,r in info['modes'].items():
                control(r,prev[mode],NAMES,n,ticks)
                if g=='regression':
                    candidates(info['candidates'][mode],old.get(mode),r['scores'][view],r['paired'][view]['all'])
    abl = artifact('ablation')['modes']
    check(set(abl)=={'full','none'},'Pilot schedules')
    dev_control = read('../trail_vote/development')['modes']
    for m, row in abl.items():
        control(row,dev_control[m],{'axis','stride','original_step','open'},314,11023)
    live=artifact('online')
    check(live['kind']==kind and live['view']==view and set(live['modes'])=={'full','none'},'Live model')
    for mode, entry in live['modes'].items():
        ref=doc['tables'][kind]['modes'][mode]
        check(all(entry[k]==ref[k][view] for k in ('screens','scores')) and
              0<=entry['max_m']<=.001 and entry['over_mm']==0 and
              (entry['fixes']>0)==(mode=='full'), 'Replay mismatch')
    t = live['timing']
    check(t['ticks']==18876 and 0<t['median_ms']<=t['p95_ms']<=t['max_ms'], 'Timing')
    model=artifact('preference')
    check(len(model['coefficients'])==17 and all(map(isfinite,model['coefficients'])), 'Fallback fit')
    check(model['train']==list(MODES[:3]) and model['markers']==314, 'Training set')
    totals={'previous':0,'grid':0}
    for mode in MODES[:3]:
        d=read('development')['tables'][kind]['modes'][mode]['paired']['grid']['all']
        totals['previous']+=d['loss']
        totals['grid']+=d['gain']
    check(all(model[k]==count for k,count in totals.items()) and
          sum(totals.values())+model['neutral']==3*314, 'Preference totals')
    follow=artifact('fallback')
    check(follow['primary']=='gated' and set(follow['modes'])==set(MODES), 'Fallback scope')
    for m,r in follow['modes'].items():
        control(r,prev[m],{'delay','learned','gated'},210,9438)
    returning, audit = artifact('returning'), artifact('audit')
    check(set(returning['modes']) == set(audit['modes']) == set(MODES), 'All return tests')
    check(returning['ticks'] == 9438*6 and 0 <= returning['max_abs_m'] <= 1.e-9, 'Returned playback')
    for m, entry in audit['modes'].items():
        cases = returning['modes'][m]
        control(cases,prev[m],{'gated','smooth'},210,9438)
        check(all(entry[k] == cases[k]['smooth'] and cases[k]['gated'] == follow['modes'][m][k]['gated']
                  for k in ('screens','scores')), 'Same live outcomes')
        candidates(entry['candidates'],old.get(m),entry['scores'],cases['paired']['smooth']['all'])
        t = entry['timing']
        check(t['ticks']==9438 and 0<t['median_ms']<=t['p95_ms']<=t['max_ms'], 'Live clock')
        for r in entry['movement'].values():
            check(0 <= r['max_m'] <= 1.50001 and 0 <= r['excess_m'] <= 2*r['length_m']
                  and 0 <= r['delta_p95_m'] <= 3.00001, 'Output speed')
    print('Verified two grid families, six schedules, candidate recovery and 56,628 live ticks.')


if __name__ == '__main__':
    verify()
