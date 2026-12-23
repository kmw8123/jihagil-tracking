"""Offline consistency checks with hashes for source code and model predecessors."""
from . import MODES, SITES, source, stamp, read, check


def fit(data):
    check(data['source']==source() and data['features']==64 and len(data['local_model'])==64,
          'Training inputs changed')
    old=read('../history_rank/fit')
    rows=0
    for mode in MODES:
        a=data['total'][mode]
        b=old['total'][mode]
        check(a['marks']==4032 and all(a[k]==b[k] for k in ('marks','eligible','pass5')),
              'Different train denominator')
        check(a['pairs']==b['pairs']+a['extra'] and a['exact']==b['exact']+a['prior_ticks']
              and 0<a['prior_ticks']<=a['extra'] and a['prior_ticks']<=a['eligible']
              and 0<=a['gain']-b['gain']<=a['extra'] and 0<=a['loss']-b['loss']<=a['extra'],
              'Training candidate counts')
        rows+=a['pairs']
    check(rows==data['rows'],'Training rows')


def verify(report=None):
    fit(read('training'))
    if report is None:
        report=read('metrics')
    check(report['source']==source() | stamp("""evaluate.py training.json ../history_rank/metrics.json
        ../history_rank/evaluate.py ../segment_motion/cache.py ../segment_motion/input-phone.json
        ../segment_motion/evaluation.py ../segment_motion/streams.json ../pressure_pair/evaluate.py
        ../route_transfer/evaluate.py ../signal_match/baseline.py ../recorder_channels/evaluate.py"""),
          'Forecast inputs changed')
    ref=read('../history_rank/metrics')['modes']
    cases={'control','offer','refit','both'}
    check(set(report['modes'])==set(MODES),'Mode set')
    for mode,d in report['modes'].items():
        check(d['walks']==63 and d['cuts']==126 and d['routes']==25 and
              d['threshold']==(.22 if mode=='research' else .12),'Coverage or threshold')
        check(set(d['scores'])==set(d['motion'])==cases and set(d['paired'])==cases-{'control'},
              'Missing control')
        check(set(d['sites'])==set(SITES) and sum(v['marks'] for v in d['sites'].values())==691
              and sum(v['walks'] for v in d['sites'].values())==63,'Unmatched buildings')
        base=d['scores']['control']
        old=ref[mode]['scores']['strict' if mode=='research' else 'regular']
        check(all(base[k]==v for k,v in old.items()),'Different control')
        for name,a in d['scores'].items():
            m=d['motion'][name]
            check(m['ticks']==56533 and m['missing']==0 and
                  0<=m['requests']<=m['ticks'] and 0<=m['prior_above']<=m['ticks']
                  and (name in ('offer','both') or m['prior_above']==0),'Motion checks')
            check(0<=a['pass3']<=a['pass5']==a['joint']<=a['floor_count']==base['floor_count']
                  and a['references']==691 and a['level_changes']==98 and a['missing']==0 and
                  0<=a['change_pass3']<=a['changes_joint']<=a['change_floor']==base['change_floor']
                  and a['pass5']+a['wrong_xy_only']==a['floor_count'] and
                  a['wrong_floor_only']+a['wrong_both']+a['floor_count']==691,'Bad score')
            check(sum(v[name] for v in d['sites'].values())==a['pass5'],'Building totals')
            if name=='control':
                continue
            for k in ('3','5'):
                p=d['paired'][name][k]
                n=base['pass'+k]
                shift=a['pass'+k]-n
                lo,hi=p['resample_pp']
                check(0<=p['loss']<=n and 0<=p['gain']<=691-n and p['gain']-p['loss']==shift
                      and abs(p['delta_pp']-100.*shift/691)<=.000051 and -100<=lo<=hi<=100 and
                      p['better_routes']+p['worse_routes']<=25,'Paired outcome')


if __name__=='__main__':
    verify()
    print('Verified candidate, training and development totals.')
