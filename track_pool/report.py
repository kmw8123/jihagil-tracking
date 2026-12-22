"""Check the paired counts and persist only sources, model fingerprints and aggregates."""
import json
from field_timing.report import check
from . import score,train,evaluate,extra,stream_test,release,strata,gap_test,confirm
from .crossfit import read,hashfile,HERE,OUT


def verify_counts(m):
    check(m['scores'],691)
    check(m['hands'],260)
    for k,r in m['scores'].items():
        if r['changes']!=98 or m['motion'][k]['ticks']!=56533:
            raise ValueError('Wrong population')
        for distance in ('3m','5m'):
            d=r['vs_baseline'][distance]
            if sum(d['routes_'+k] for k in ('better','worse','equal'))!=25:
                raise ValueError('Route count')


def validated():
    primary=read('evaluation')
    aux=read('extra')
    timing=read('release')
    adaptive=read('gaps')
    if adaptive['source']!=gap_test.signature():
        raise ValueError('Gap source changed')
    filtered=read('confirm')
    if filtered['source']!=confirm.signature():
        raise ValueError('Changed display filter')
    breakdown=read('strata')
    if breakdown['source']!=strata.signature():
        raise ValueError('Different strata')
    if timing['source']!=release.signature():
        raise ValueError('Changed release rules')
    live=read('online')
    config,_=train.trained()
    if primary['training']!=config or config['weights']!=aux['weights'] or live['model']!=config['weights']:
        raise ValueError('Different training run')
    if primary['source']!=evaluate.signature() or aux['source']!=extra.signature() or (
            live['source']!=stream_test.signature()):
        raise ValueError('Source changed')
    if (live['ticks']!=5040 or not live['changed'] or live['maximum_difference_m']>1.e-5
            or live['mode']!='full'):
        raise ValueError('Live result')
    if len(score.predictions())!=504 or hashfile(OUT/'passages-local.json')!=aux['inputs']:
        raise ValueError('Incomplete inputs')
    for m in score.MODES:
        first=primary['modes'][m]
        second=aux['modes'][m]
        third=timing['modes'][m]
        sub=breakdown['modes'][m]['subsets']
        if (sub['all']['n'],sub['unseen_location']['n'],sub['unseen_pair']['n'],
            sub['shared_failures']['n'],sub['floor_change']['n'])!=(691,6,419,32,98):
            raise ValueError('Different reference groups')
        for name in ('baseline','pool','single','pool_expire','single_expire'):
            if (sub['all'][name]!=third['scores'][name]['pass5'] or
                    sub['seen_pair'][name]+sub['unseen_pair'][name]!=sub['all'][name]):
                raise ValueError('Strata scores changed')
        auto=adaptive['modes'][m]
        if auto['scores']['baseline']!=first['scores']['baseline']:
            raise ValueError('Switch baseline')
        if auto['events']['gap']>56533 or auto['events']['markers_in_gap']>691:
            raise ValueError('Invalid exposure')
        screen=filtered['modes'][m]
        for group in ('scores','motion','hands'):
            for method,src in [('single',first),('switch',auto),('baseline',first)]:
                if screen[group][method]!=src[group][method]:
                    raise ValueError('Filter control mismatch')
        for view in (first,second,third,auto,screen):
            verify_counts(view)
        for name in ('pool','single'):
            for key in ('scores','hands','motion'):
                if first[key][name]!=third[key][name]:
                    raise ValueError('Release control mismatch')
            delta=third['scores'][name]['vs_baseline']['5m']
            if any(third['breakdown'][name][k]!=delta[k] for k in ('gain','loss')):
                raise ValueError('Release attribution mismatch')
        for name in ('baseline','pool'):
            for key in ('scores','hands','motion'):
                if first[key][name]!=second[key][name]:
                    raise ValueError('Mismatched stream')
        diag=first['diagnosis']
        if (diag['miss_total']!=first['scores']['baseline']['wrong_xy_only'] or
            diag['miss_final']!=first['scores']['pool']['vs_baseline']['5m']['gain'] or
            diag['hit_total']-diag['hit_final']!=first['scores']['pool']['vs_baseline']['5m']['loss'] or
            diag['hard_final']!=second['hard']['pool'] or diag['new_edge']!=419):
            raise ValueError('Wrong diagnosis')
        for group in ('hard','miss','hit'):
            for a,b in [('first_only','in_pool'),('raw_motion','in_pool'),('in_pool','total'),
                        ('leader','in_pool'),('accepted_leader','leader'),
                        ('earlier_accepted','earlier_leader'),('earlier_leader','at_4_to_12')]:
                if diag[group+'_'+a]>diag[group+'_'+b]:
                    raise ValueError('Inconsistent case count')
    if primary['modes']['fast']['diagnosis']['hard_total']!=32:
        raise ValueError('Changed prior hard cases')
    # Internal "accepted" flags denote score qualification before the handoff.
    for v in primary['modes'].values():
        for e in v['events'].values():
            e.pop('corrected_motion')
        v['diagnosis']={key.replace('first_only','first_available').replace('accepted','qualified'):value
                        for key,value in v['diagnosis'].items()}
    return dict(primary=primary,passages=aux,release=timing,live=live,strata=breakdown,adaptive=adaptive,
                confirmation=filtered,report=hashfile(HERE/'report.py'))


def main():
    result=validated()
    dest=HERE/'metrics.json'
    dest.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf8',newline='\n')
    print(dest.name,hashfile(dest))


if __name__=='__main__':
    main()
