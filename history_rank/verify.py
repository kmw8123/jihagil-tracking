"""Standard-library audit of public aggregates. Needs neither data nor model."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    f = HERE/(name+'.json')
    obj = json.loads(f.read_text('utf-8'))
    for path, expected in obj['source'].items():
        local = (ROOT/path).resolve()
        require(local.is_relative_to(ROOT) and local.is_file(), 'Unknown source path')
        digest = hashlib.sha256(local.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        require(digest == expected, 'Outdated '+name+' for '+path)
    return obj


def check(survey, fit, diagnose, report, baseline):
    totals = survey['sites']
    require(set(totals) == {'2018','2019','2020','2022','2025'}, 'Training sites')
    for name, n in (('frames', 139021), ('fixes', 4032), ('walks', 311)):
        require(sum(r[name] for r in totals.values()) == n, 'Missing training data')
    require(set(fit['sites']) == set(totals), 'Training map changed')
    require(fit['rows'] == sum(t['pairs'] for t in fit['total'].values()), 'Training pairs')
    for name in ('research','phone'):
        for k, n in fit['total'][name].items():
            require(sum(r[name].get(k, 0) for r in fit['sites'].values()) == n, 'Supervision')
        require(fit['total'][name]['marks'] == 4032, 'Wrong label count')
    require(set(report['modes']) == {'research','phone','external'}, 'Unknown evaluation')
    for mode, run in report['modes'].items():
        ctrl = baseline['modes'][mode]
        orig = ctrl['scores']
        require(run['scores']['baseline'] == diagnose['modes'][mode]['scores'] == orig, 'Control')
        require(run['primary'] == ('strict' if mode == 'research' else 'regular'), 'Threshold')
        require(run['walks'] == ctrl['counts']['walks'] and run['cuts'] == 2*run['walks'], 'Prefixes')
        require(run['routes'] == ctrl['counts']['routes'], 'Route grouping')
        require(set(run['scores']) == {'baseline','strict','regular','low','immediate'}, 'Ablations')
        for policy, result in run['scores'].items():
            for same in ('references','missing','level_changes','floor_count','floor_pct'):
                require(result[same] == orig[same], 'Changed '+same)
            n = sum(result[k] for k in ('pass5','wrong_xy_only','wrong_floor_only','wrong_both','missing'))
            require(n == orig['references'], 'Miss counts')
            require(result['pass5']+result['wrong_xy_only'] == orig['floor_count'], 'Levels')
            motion = run['motion'][policy]
            require(motion['ticks'] == ctrl['counts']['ticks'], 'Clocks')
            require(motion['missing'] == run['motion']['baseline']['missing'], 'Missing fixes')
            by = run['groups']
            require(sum(by[k]['pass5'][policy] for k in ('single_level','multi_level')) == result['pass5'],
                    'Level strata')
            require(by['change']['pass5'][policy] == result['changes_joint'], 'Transitions')
            for q in ('3','5'):
                delta = run['paired'][policy][q]
                diff = result['pass'+q]-orig['pass'+q]
                require(delta['gain']-delta['loss'] == diff and
                        abs(delta['delta_pp']-100.*diff/n) < .000051, 'Paired gains')
            require(result['pass3'] <= result['pass5'] <= result['floor_count'], 'Radius order')


def check_online(report, live, filtered):
    require(report['modes'].keys() == live['modes'].keys() == filtered['modes'].keys(), 'Modes')
    for mode, run in report['modes'].items():
        online = live['modes'][mode]
        other = filtered['modes'][mode]
        name = run['primary']
        require(online['motion'] == run['motion'][name], 'Different online requests')
        require(online['walks'] == other['walks'] == run['walks'] and
                other['routes'] == run['routes'] and 0 <= online['peak_m'] <= .00001, 'Online check')
        require(other['primary'] == name+'_filtered', 'Wrong display')
        for key in ('baseline', name, 'low'):
            require(other['scores'][key] == run['scores'][key], 'Filter input')
            for tag in (key, key+'_filtered'):
                counts = other['scores'][tag]
                for k in ('references', 'level_changes', 'floor_count', 'missing'):
                    require(counts[k] == run['scores']['baseline'][k], 'Filter changed denominator')
                for k in ('ticks', 'missing'):
                    require(other['motion'][tag][k] == run['motion'][key][k], 'Outage')
                for q in ('3','5'):
                    delta = other['paired'][tag][q]
                    require(counts['pass'+q]-other['scores']['baseline']['pass'+q] ==
                            delta['gain']-delta['loss'], 'Stability change')
        for q in ('3','5'):
            delta = other['ranking_after_filter'][q]
            require(delta['gain']-delta['loss'] == other['scores'][other['primary']]['pass'+q]
                    -other['scores']['baseline_filtered']['pass'+q], 'Ranking contribution')


def main():
    baseline = json.loads((ROOT/'route_transfer/combined.json').read_text('utf-8'))
    check(*(read(k) for k in ('survey','fit','diagnose','metrics')), baseline)
    for variant in ('stability', 'direction'):
        check_online(read('metrics'), read('live'), read(variant))
    print('Verified training, paired counts, clocks, floors, motion and source hashes.')


if __name__ == '__main__':
    main()
